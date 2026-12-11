"""Temporal Workflow and Activities for Durable, Long-Running Agent Tasks."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from src.agentic.a2a.client import get_a2a_client


@activity.defn
async def execute_plan_step(
    target_agent: str,
    step_id: str,
    instruction: str,
    metadata: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> str:
    """Temporal activity executing an individual plan step via A2A client."""
    client = get_a2a_client()
    resp = await client.call_agent(
        target_agent=target_agent,
        step_id=step_id,
        instruction=instruction,
        context=context,
        metadata=metadata,
        timeout=120.0,
    )
    if resp.status == "completed":
        return resp.output
    if resp.error:
        try:
            err_payload = json.loads(resp.error)
            if (
                isinstance(err_payload, dict)
                and err_payload.get("type") == "tool_call_approval_required"
            ):
                raise ApplicationError(
                    resp.error,
                    type="ToolCallApprovalRequired",
                    non_retryable=True,
                )
        except ApplicationError:
            raise
        except (TypeError, ValueError):
            pass
    raise RuntimeError(f"Step {step_id} failed: {resp.error}")


@workflow.defn
class AgentExecutionWorkflow:
    """Durable Temporal workflow executing multi-agent pipeline with signals and queries."""

    def __init__(self) -> None:
        self._status: str = "pending"
        self._steps: list[dict[str, Any]] = []
        self._current_step_index: int = 0
        self._current_step_id: str | None = None
        self._total_steps: int = 0
        self._completed_steps: list[str] = []
        self._results: list[str] = []
        self._paused: bool = False
        self._cancel_requested: bool = False
        self._cancel_reason: str | None = None
        self._last_error: str | None = None

    @workflow.signal
    async def pause(self) -> None:
        """Pause workflow progression before the next pending step executes."""
        self._paused = True
        if self._status == "running":
            self._status = "paused"

    @workflow.signal
    async def resume(self) -> None:
        """Resume a paused workflow."""
        self._paused = False
        if self._status == "paused":
            self._status = "running"

    @workflow.signal
    async def cancel_execution(self, reason: str = "Cancelled by caller") -> None:
        """Request cooperative cancellation between workflow steps or approval waits."""
        self._cancel_requested = True
        self._cancel_reason = str(reason or "Cancelled by caller")
        self._paused = False

    @workflow.update
    async def append_step(self, step_data: dict[str, Any]) -> dict[str, Any]:
        """Dynamically append a validated follow-up step to an active execution plan."""
        normalized = dict(step_data)
        self._steps.append(normalized)
        self._total_steps = len(self._steps)
        return {
            "accepted": True,
            "step_id": str(normalized["id"]),
            "total_steps": self._total_steps,
        }

    @append_step.validator
    def validate_append_step(self, step_data: dict[str, Any]) -> None:
        """Ensure dynamically appended steps carry required routing fields and valid state."""
        if self._status in {"completed", "failed", "cancelled", "rejected"}:
            raise ValueError(f"Cannot append steps to terminal workflow (status={self._status!r}).")
        if not isinstance(step_data, dict):
            raise ValueError("Step payload must be a JSON object.")
        for field in ("id", "agent", "instruction"):
            if not str(step_data.get(field) or "").strip():
                raise ValueError(f"Appended step is missing required field '{field}'.")

    @workflow.query
    def get_status(self) -> dict[str, Any]:
        """Return deterministic workflow execution progress."""
        return {
            "status": self._status,
            "current_step_index": self._current_step_index,
            "current_step_id": self._current_step_id,
            "total_steps": self._total_steps,
            "completed_steps": list(self._completed_steps),
            "paused": self._paused,
            "cancel_requested": self._cancel_requested,
            "cancel_reason": self._cancel_reason,
            "last_error": self._last_error,
        }

    @workflow.query
    def get_results(self) -> list[str]:
        """Return outputs collected for all completed steps so far."""
        return list(self._results)

    async def _await_pause_and_cancel_gates(self) -> None:
        if self._paused and workflow.in_workflow():
            self._status = "paused"
            await workflow.wait_condition(lambda: not self._paused or self._cancel_requested)
        if self._cancel_requested:
            self._status = "cancelled"
            raise ApplicationError(
                self._cancel_reason or "Workflow cancelled by signal",
                type="WorkflowCancelled",
                non_retryable=True,
            )
        self._status = "running"

    @workflow.run
    async def run(self, steps_payload: list[dict[str, Any]]) -> list[str]:
        self._steps = [dict(s) for s in steps_payload]
        self._total_steps = len(self._steps)
        self._status = "running"
        self._results = []
        self._completed_steps = []
        self._last_error = None

        idx = 0
        while idx < len(self._steps):
            step_data = self._steps[idx]
            await self._await_pause_and_cancel_gates()
            agent = str(step_data["agent"])
            step_id = str(step_data["id"])
            instruction = str(step_data["instruction"])
            metadata = (
                dict(step_data["metadata"])
                if isinstance(step_data.get("metadata"), dict)
                else step_data.get("metadata")
            )
            context = (
                dict(step_data["context"])
                if isinstance(step_data.get("context"), dict)
                else None
            )
            self._current_step_index = idx
            self._current_step_id = step_id

            try:
                step_output = await workflow.execute_activity(
                    execute_plan_step,
                    args=[agent, step_id, instruction, metadata, context],
                    start_to_close_timeout=timedelta(seconds=180),
                    retry_policy=RetryPolicy(maximum_attempts=3),
                )
            except (ActivityError, ApplicationError) as exc:
                # HITL is owned by the LangGraph dispatcher: a tool-call
                # approval requirement surfaces as a non-retryable activity
                # error, the graph pauses, and the approved call is replayed
                # in a fresh workflow. The workflow itself must never wait for
                # a signal that has no producer.
                self._status = "failed"
                self._last_error = str(exc)
                raise
            except Exception as exc:
                self._status = "failed"
                self._last_error = str(exc)
                raise

            self._results.append(step_output)
            self._completed_steps.append(step_id)
            idx += 1

        self._current_step_index = len(self._steps)
        self._current_step_id = None
        self._status = "completed"
        return list(self._results)


# Export for convenience
ExecutePlanStepActivity = execute_plan_step
