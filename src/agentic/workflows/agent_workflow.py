"""Temporal Workflow and Activities for Durable, Long-Running Agent Tasks."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any, cast

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from src.agentic.a2a.client import get_a2a_client
    from src.agentic.core.tool_approval import extract_tool_approval_payload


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


def _tool_approval_matches(
    pending: dict[str, object] | None, decision: dict[str, object]
) -> bool:
    """Require a resumed tool approval to match the exact paused call."""
    if not pending or pending.get("type") != "tool_call_approval_required":
        return True
    expected_top_level_digest = str(pending.get("args_digest") or "")
    supplied_top_level_digest = str(decision.get("args_digest") or "")
    if (
        expected_top_level_digest
        and supplied_top_level_digest
        and supplied_top_level_digest != expected_top_level_digest
    ):
        return False
    approved_call = decision.get("approved_tool_call")
    if not isinstance(approved_call, dict):
        return False
    if str(approved_call.get("tool_name") or "") != str(pending.get("tool_name") or ""):
        return False
    supplied_digest = str(approved_call.get("args_digest") or "")
    expected_digest = str(pending.get("args_digest") or "")
    if expected_digest and supplied_digest and supplied_digest != expected_digest:
        return False
    return json.dumps(
        approved_call.get("arguments") or {}, sort_keys=True, separators=(",", ":")
    ) == json.dumps(pending.get("arguments") or {}, sort_keys=True, separators=(",", ":"))


def _bind_tool_approval_digest(
    pending: dict[str, object] | None, decision: dict[str, Any]
) -> dict[str, Any]:
    """Bind omitted legacy approval digests to the already-pending exact call."""
    if not pending or pending.get("type") != "tool_call_approval_required":
        return dict(decision)
    expected_digest = str(pending.get("args_digest") or "")
    approved_call = decision.get("approved_tool_call")
    if not expected_digest or not isinstance(approved_call, dict):
        return dict(decision)
    normalized = dict(decision)
    if not str(normalized.get("args_digest") or ""):
        normalized["args_digest"] = expected_digest
    normalized_call = dict(approved_call)
    if not str(normalized_call.get("args_digest") or ""):
        normalized_call["args_digest"] = expected_digest
    normalized["approved_tool_call"] = normalized_call
    return normalized


def _approval_binding_matches(
    pending: dict[str, Any] | None, decision: dict[str, Any]
) -> bool:
    """Require the signed step/turn bindings carried by a pending approval."""
    if not pending:
        return False
    for key in ("fingerprint", "turn_id"):
        expected = str(pending.get(key) or "")
        if expected and str(decision.get(key) or "") != expected:
            return False
    return True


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
        approver_id = str(decision.get("approver_id") or "").strip()
        requester_id = str(
            self._pending_approval.get("requester_id") or ""
        ).strip() if self._pending_approval else ""
        if approver_id and requester_id and approver_id == requester_id:
            return
        decision_tenant = str(decision.get("tenant_id") or "").strip().lower()
        pending_tenant = str(
            self._pending_approval.get("tenant_id") or ""
        ).strip().lower() if self._pending_approval else ""
        if decision_tenant and pending_tenant and decision_tenant != pending_tenant:
            return
        if not _approval_binding_matches(self._pending_approval, decision):
            return
        if not _tool_approval_matches(self._pending_approval, decision):
            return
        self._approval_decision = _bind_tool_approval_digest(
            self._pending_approval, decision
        )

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
        self._approval_decision = _bind_tool_approval_digest(
            self._pending_approval, decision
        )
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
        approver_id = str(decision.get("approver_id") or "").strip()
        requester_id = str(
            self._pending_approval.get("requester_id") or ""
        ).strip() if self._pending_approval else ""
        if approver_id and requester_id and approver_id == requester_id:
            raise ValueError("Four-eyes violation: requester cannot approve their own action.")
        decision_tenant = str(decision.get("tenant_id") or "").strip().lower()
        pending_tenant = str(
            self._pending_approval.get("tenant_id") or ""
        ).strip().lower() if self._pending_approval else ""
        if decision_tenant and pending_tenant and decision_tenant != pending_tenant:
            raise ValueError("Approval tenant does not match the workflow tenant.")
        if not _approval_binding_matches(self._pending_approval, decision):
            raise ValueError("Approval fingerprint or turn does not match the pending step.")
        if not _tool_approval_matches(self._pending_approval, decision):
            raise ValueError("Approved tool call does not match the pending call.")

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
        meta = metadata or {}
        bound_approval_info = dict(approval_info)
        if meta.get("step_fingerprint"):
            bound_approval_info.setdefault("fingerprint", str(meta["step_fingerprint"]))
        if meta.get("turn_id"):
            bound_approval_info.setdefault("turn_id", str(meta["turn_id"]))
        self._pending_approval = {
            "step_id": step_id,
            "agent": agent,
            "instruction": instruction,
            # Immutable requester/tenant binding used by the admin API to
            # enforce four-eyes separation and tenant scoping.
            "requester_id": str(meta.get("owner_id") or ""),
            "tenant_id": str(meta.get("tenant_id") or ""),
            **bound_approval_info,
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
        decision = _bind_tool_approval_digest(
            self._pending_approval, self._approval_decision or {}
        )
        pending_approval = dict(self._pending_approval or {})
        self._approval_decision = None
        self._pending_approval = None
        if not decision or str(decision.get("step_id") or "").strip() != step_id:
            self._status = "failed"
            raise ApplicationError(
                f"No step-bound approval decision received for step '{step_id}'.",
                type="ApprovalStepMismatch",
                non_retryable=True,
            )
        if not _approval_binding_matches(pending_approval, decision):
            self._status = "failed"
            raise ApplicationError(
                f"Approval fingerprint or turn does not match step '{step_id}'.",
                type="ApprovalBindingMismatch",
                non_retryable=True,
            )
        if not _tool_approval_matches(pending_approval, decision):
            self._status = "failed"
            raise ApplicationError(
                f"Approved tool call does not match step '{step_id}'.",
                type="ApprovalCallMismatch",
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
            context = (
                dict(step_data["context"])
                if isinstance(step_data.get("context"), dict)
                else None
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
                    args=[agent, step_id, instruction, metadata, context],
                    start_to_close_timeout=timedelta(seconds=180),
                    retry_policy=RetryPolicy(maximum_attempts=3),
                )
            except (ActivityError, ApplicationError) as exc:
                approval_payload = extract_tool_approval_payload(exc)
                if approval_payload is not None and wait_for_approval_signal:
                    instruction, metadata = await self._await_approval(
                        step_id=step_id,
                        agent=agent,
                        instruction=instruction,
                        metadata=metadata,
                        approval_info=cast(dict[str, Any], approval_payload),
                    )
                    step_output = await workflow.execute_activity(
                        execute_plan_step,
                        args=[agent, step_id, instruction, metadata, context],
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
