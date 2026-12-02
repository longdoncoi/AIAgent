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
) -> str:
    """Temporal activity executing an individual plan step via A2A client."""
    client = get_a2a_client()
    resp = await client.call_agent(
        target_agent=target_agent,
        step_id=step_id,
        instruction=instruction,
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


def _extract_tool_approval_payload(exc: BaseException) -> dict[str, Any] | None:
    """Extract structured ToolCallApprovalRequired JSON from ActivityError/ApplicationError."""
    candidates: list[BaseException] = [exc]
    cause = getattr(exc, "cause", None) or getattr(exc, "__cause__", None)
    if isinstance(cause, BaseException):
        candidates.append(cause)
    for item in candidates:
        err_type = getattr(item, "type", None)
        raw_msg = getattr(item, "message", None) or str(item)
        if err_type == "ToolCallApprovalRequired" or "tool_call_approval_required" in raw_msg:
            try:
                parsed = json.loads(raw_msg)
                if isinstance(parsed, dict) and parsed.get("type") == "tool_call_approval_required":
                    return parsed
            except (TypeError, ValueError):
                pass
            if hasattr(item, "details") and item.details:
                first = item.details[0]
                if isinstance(first, dict):
                    return dict(first)
    return None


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
        self._pending_approval: dict[str, Any] | None = None
        self._approval_decision: dict[str, Any] | None = None
        self._last_error: str | None = None

    @workflow.signal
    async def submit_approval(self, decision: dict[str, Any]) -> None:
        """Deliver a step-bound HITL approval/rejection decision to the awaiting step.

        Signals cannot raise back to the sender, so a decision for any other step
        (or one arriving when no approval is pending) is dropped instead of being
        buffered for a future step. This prevents a late approval from the previous
        step authorizing the next one.
        """
        if not isinstance(decision, dict) or "approved" not in decision:
            return
        requested_step = str(decision.get("step_id") or "").strip()
        pending_step = (
            str(self._pending_approval.get("step_id") or "")
            if self._pending_approval
            else ""
        )
        if not requested_step or not pending_step or requested_step != pending_step:
            return
        self._approval_decision = dict(decision)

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
    async def approve_and_continue(self, decision: dict[str, Any]) -> dict[str, Any]:
        """Synchronously validate and record a step-bound HITL decision."""
        pending = self._pending_approval
        if pending is None:
            raise ValueError("Workflow is not awaiting approval.")
        self._approval_decision = dict(decision)
        step_id = str(pending.get("step_id") or "")
        return {
            "accepted": True,
            "step_id": step_id,
            "approved": bool(decision["approved"]),
        }

    @approve_and_continue.validator
    def validate_approve_and_continue(self, decision: dict[str, Any]) -> None:
        """Reject malformed or mismatched HITL decisions before persisting to workflow history."""
        if not isinstance(decision, dict) or "approved" not in decision:
            raise ValueError("Approval update payload must be a dict containing 'approved'.")
        if self._status != "waiting_approval" and self._pending_approval is None:
            raise ValueError(f"Workflow is not awaiting approval (status={self._status!r}).")
        requested_step = str(decision.get("step_id") or "").strip()
        pending_step = (
            str(self._pending_approval.get("step_id") or "")
            if self._pending_approval
            else ""
        )
        if not requested_step:
            raise ValueError(
                "Approval update payload must include the pending 'step_id'."
            )
        if not pending_step or requested_step != pending_step:
            raise ValueError(
                f"Approval step_id '{requested_step}' does not match pending step "
                f"'{pending_step}'."
            )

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
        """Return deterministic workflow execution progress and HITL wait state."""
        return {
            "status": self._status,
            "current_step_index": self._current_step_index,
            "current_step_id": self._current_step_id,
            "total_steps": self._total_steps,
            "completed_steps": list(self._completed_steps),
            "paused": self._paused,
            "cancel_requested": self._cancel_requested,
            "cancel_reason": self._cancel_reason,
            "pending_approval": dict(self._pending_approval) if self._pending_approval else None,
            "last_error": self._last_error,
        }

    @workflow.query
    def get_results(self) -> list[str]:
        """Return outputs collected for all completed steps so far."""
        return list(self._results)

    @workflow.query
    def get_pending_approval(self) -> dict[str, Any] | None:
        """Return details of the step/tool call currently awaiting human approval."""
        return dict(self._pending_approval) if self._pending_approval else None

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

    async def _await_approval(
        self,
        step_id: str,
        agent: str,
        instruction: str,
        metadata: dict[str, Any] | None,
        approval_info: dict[str, Any],
    ) -> tuple[str, dict[str, Any] | None]:
        self._pending_approval = {
            "step_id": step_id,
            "agent": agent,
            "instruction": instruction,
            **approval_info,
        }
        if self._approval_decision is None and workflow.in_workflow():
            self._status = "waiting_approval"
            await workflow.wait_condition(
                lambda: self._approval_decision is not None or self._cancel_requested
            )
        if self._cancel_requested:
            self._pending_approval = None
            self._status = "cancelled"
            raise ApplicationError(
                self._cancel_reason or "Workflow cancelled while awaiting approval",
                type="WorkflowCancelled",
                non_retryable=True,
            )
        decision = self._approval_decision or {}
        self._approval_decision = None
        self._pending_approval = None
        if not decision or str(decision.get("step_id") or "").strip() != step_id:
            self._status = "failed"
            raise ApplicationError(
                f"No step-bound approval decision received for step '{step_id}'.",
                type="ApprovalStepMismatch",
                non_retryable=True,
            )
        if not bool(decision.get("approved", False)):
            reason = str(decision.get("reason") or f"Approval rejected for step '{step_id}'")
            self._status = "rejected"
            self._last_error = reason
            raise ApplicationError(reason, type="ApprovalRejected", non_retryable=True)

        next_instruction = instruction
        if decision.get("modified_input"):
            next_instruction = str(decision["modified_input"])
        next_metadata = dict(metadata) if metadata is not None else {}
        for key in ("approval_token", "approved_tool_call", "approved_args_digests"):
            if key in decision and decision[key] is not None:
                next_metadata[key] = decision[key]
        if isinstance(decision.get("metadata_updates"), dict):
            next_metadata.update(decision["metadata_updates"])
        self._status = "running"
        return next_instruction, next_metadata or metadata

    @workflow.run
    async def run(self, steps_payload: list[dict[str, Any]]) -> list[str]:
        self._steps = [dict(s) for s in steps_payload]
        self._total_steps = len(self._steps)
        self._status = "running"
        self._results = []
        self._completed_steps = []
        self._last_error = None
        self._pending_approval = None
        self._approval_decision = None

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
            wait_for_approval_signal = bool(step_data.get("wait_for_approval_signal", False))

            self._current_step_index = idx
            self._current_step_id = step_id

            if step_data.get("require_approval_signal"):
                instruction, metadata = await self._await_approval(
                    step_id=step_id,
                    agent=agent,
                    instruction=instruction,
                    metadata=metadata,
                    approval_info={"type": "step_approval_required"},
                )

            try:
                step_output = await workflow.execute_activity(
                    execute_plan_step,
                    args=[agent, step_id, instruction, metadata],
                    start_to_close_timeout=timedelta(seconds=180),
                    retry_policy=RetryPolicy(maximum_attempts=3),
                )
            except (ActivityError, ApplicationError) as exc:
                approval_payload = _extract_tool_approval_payload(exc)
                if approval_payload is not None and wait_for_approval_signal:
                    instruction, metadata = await self._await_approval(
                        step_id=step_id,
                        agent=agent,
                        instruction=instruction,
                        metadata=metadata,
                        approval_info=approval_payload,
                    )
                    step_output = await workflow.execute_activity(
                        execute_plan_step,
                        args=[agent, step_id, instruction, metadata],
                        start_to_close_timeout=timedelta(seconds=180),
                        retry_policy=RetryPolicy(maximum_attempts=3),
                    )
                else:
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
