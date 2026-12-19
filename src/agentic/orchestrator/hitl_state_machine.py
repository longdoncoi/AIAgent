"""Explicit finite-state machine for Human-in-the-Loop (HITL) approvals."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.agentic.orchestrator.state import AgentState, Plan, Step


class HITLPhase(StrEnum):
    """Explicit lifecycle phases for a high-risk step's HITL approval."""

    IDLE = "idle"
    AWAITING_STEP_APPROVAL = "awaiting_step_approval"
    STEP_APPROVED = "step_approved"
    AWAITING_TOOL_APPROVAL = "awaiting_tool_approval"
    TOOL_APPROVED = "tool_approved"
    REJECTED = "rejected"


class HITLTransitionError(ValueError):
    """Raised when an invalid HITL state transition is attempted."""


class HITLStepState(BaseModel):
    """Per-step HITL state with validated transitions and invariants."""

    step_id: str
    phase: HITLPhase = HITLPhase.IDLE
    step_fingerprint: str = ""
    pending_tool: dict[str, object] | None = None
    approved_tool_call_digests: list[str] = Field(default_factory=list)
    approved_tool_call: dict[str, object] | None = None
    approved_tool_results: dict[str, object] | None = None

    def request_step_approval(self, step_fingerprint: str) -> None:
        if self.phase == HITLPhase.REJECTED:
            raise HITLTransitionError(
                f"Rejected step '{self.step_id}' cannot re-enter approval."
            )
        self.phase = HITLPhase.AWAITING_STEP_APPROVAL
        self.step_fingerprint = step_fingerprint
        self.pending_tool = None

    def request_tool_approval(
        self,
        pending_tool: dict[str, object],
        step_fingerprint: str,
    ) -> None:
        if self.phase == HITLPhase.REJECTED:
            raise HITLTransitionError(
                f"Rejected step '{self.step_id}' cannot request tool approval."
            )
        self.phase = HITLPhase.AWAITING_TOOL_APPROVAL
        self.step_fingerprint = step_fingerprint
        self.pending_tool = dict(pending_tool)

    def approve(
        self,
        step_fingerprint: str,
        *,
        input_modified: bool = False,
    ) -> None:
        if self.phase == HITLPhase.REJECTED:
            raise HITLTransitionError(
                f"Rejected step '{self.step_id}' cannot be approved."
            )
        if self.phase not in (
            HITLPhase.AWAITING_STEP_APPROVAL,
            HITLPhase.AWAITING_TOOL_APPROVAL,
            HITLPhase.STEP_APPROVED,
            HITLPhase.TOOL_APPROVED,
        ):
            raise HITLTransitionError(
                f"Cannot approve step '{self.step_id}' from phase '{self.phase.value}'."
            )

        self.step_fingerprint = step_fingerprint
        pending = self.pending_tool
        if pending is not None and pending.get("args_digest"):
            if input_modified:
                # Modified step input invalidates prior exact-call approvals.
                self.approved_tool_call_digests = []
                self.approved_tool_call = None
                self.approved_tool_results = None
                self.phase = HITLPhase.STEP_APPROVED
            else:
                digest = str(pending["args_digest"])
                if digest not in self.approved_tool_call_digests:
                    self.approved_tool_call_digests.append(digest)
                raw_arguments = pending.get("arguments")
                self.approved_tool_call = {
                    "tool_name": str(pending.get("tool_name") or ""),
                    "arguments": dict(raw_arguments) if isinstance(raw_arguments, dict) else {},
                    "args_digest": digest,
                    "step_fingerprint": step_fingerprint,
                }
                completed_calls = pending.get("completed_tool_calls")
                if isinstance(completed_calls, list) and completed_calls:
                    self.approved_tool_results = {
                        "step_fingerprint": step_fingerprint,
                        "results": [
                            dict(item)
                            for item in completed_calls
                            if isinstance(item, dict) and item.get("tool_name")
                        ],
                    }
                self.phase = HITLPhase.TOOL_APPROVED
        else:
            if input_modified:
                self.approved_tool_call_digests = []
                self.approved_tool_call = None
                self.approved_tool_results = None
            self.phase = HITLPhase.STEP_APPROVED
        self.pending_tool = None

    def reject(self) -> None:
        if self.phase == HITLPhase.IDLE:
            raise HITLTransitionError(
                f"Cannot reject step '{self.step_id}' before approval is requested."
            )
        self.phase = HITLPhase.REJECTED
        self.pending_tool = None

    def can_dispatch(self, step_fingerprint: str) -> bool:
        if self.phase not in (HITLPhase.STEP_APPROVED, HITLPhase.TOOL_APPROVED):
            return False
        if self.pending_tool is not None:
            return False
        return bool(self.step_fingerprint and self.step_fingerprint == step_fingerprint)


class HITLStateMachine(BaseModel):
    """Aggregate HITL state machine synchronized with ``AgentState`` fields."""

    steps: dict[str, HITLStepState] = Field(default_factory=dict)

    def get_or_create(self, step_id: str) -> HITLStepState:
        existing = self.steps.get(step_id)
        if existing is None:
            existing = HITLStepState(step_id=step_id)
            self.steps[step_id] = existing
        return existing

    @classmethod
    def from_agent_state(cls, state: AgentState) -> HITLStateMachine:
        """Reconstruct per-step HITL state from ``AgentState``."""
        machine = cls()
        for rejected_id in state.rejected_step_ids:
            machine.steps[rejected_id] = HITLStepState(
                step_id=rejected_id,
                phase=HITLPhase.REJECTED,
            )
        approved_results_map = getattr(state, "approved_tool_results", {}) or {}
        seen_step_ids: list[str] = []
        for candidate in (
            *state.approved_step_ids,
            *state.approved_tool_call_digests.keys(),
            *state.approved_tool_calls.keys(),
            *approved_results_map.keys(),
        ):
            if candidate not in seen_step_ids:
                seen_step_ids.append(candidate)
        approved_step_set = set(state.approved_step_ids)
        for step_id in seen_step_ids:
            if step_id in machine.steps:
                continue
            digests = list(state.approved_tool_call_digests.get(step_id, []))
            tool_call = state.approved_tool_calls.get(step_id)
            tool_results = approved_results_map.get(step_id)
            if tool_call:
                phase = HITLPhase.TOOL_APPROVED
            elif step_id in approved_step_set:
                phase = HITLPhase.STEP_APPROVED
            else:
                phase = HITLPhase.IDLE
            machine.steps[step_id] = HITLStepState(
                step_id=step_id,
                phase=phase,
                step_fingerprint=state.approved_step_fingerprints.get(step_id, ""),
                approved_tool_call_digests=digests,
                approved_tool_call=dict(tool_call) if isinstance(tool_call, dict) else None,
                approved_tool_results=(
                    dict(tool_results) if isinstance(tool_results, dict) else None
                ),
            )
        pending_items: list[dict[str, object]] = [
            item
            for item in getattr(state, "pending_tool_approvals", [])
            if isinstance(item, dict)
        ]
        if isinstance(state.pending_tool_approval, dict):
            pending_items.append(state.pending_tool_approval)
        for item in pending_items:
            sid = str(item.get("step_id") or "")
            if not sid:
                continue
            step_state = machine.get_or_create(sid)
            if step_state.phase != HITLPhase.REJECTED:
                step_state.phase = HITLPhase.AWAITING_TOOL_APPROVAL
                step_state.pending_tool = dict(item)
        return machine

    def apply_decision(
        self,
        state: AgentState,
        *,
        step: Step,
        step_fp: str,
        pending_tool: dict[str, object] | None,
        approved: bool,
        input_modified: bool,
        updated_plan: Plan,
    ) -> dict[str, object]:
        """Execute a validated HITL transition and emit the ``AgentState`` delta."""
        step_state = self.get_or_create(step.id)
        if pending_tool is not None:
            step_state.request_tool_approval(pending_tool, step_fp)
        else:
            step_state.request_step_approval(step_fp)

        if approved:
            step_state.approve(step_fp, input_modified=input_modified)
            new_ids = (
                state.approved_step_ids
                if step.id in state.approved_step_ids
                else [*state.approved_step_ids, step.id]
            )
            new_fps = {**state.approved_step_fingerprints, step.id: step_fp}
            new_tool_digests = dict(state.approved_tool_call_digests)
            new_tool_calls = dict(state.approved_tool_calls)
            new_tool_results = dict(getattr(state, "approved_tool_results", {}) or {})
            if step_state.approved_tool_call_digests:
                new_tool_digests[step.id] = list(step_state.approved_tool_call_digests)
            else:
                new_tool_digests.pop(step.id, None)
            if step_state.approved_tool_call is not None:
                new_tool_calls[step.id] = dict(step_state.approved_tool_call)
            else:
                new_tool_calls.pop(step.id, None)
            if step_state.approved_tool_results is not None:
                new_tool_results[step.id] = dict(step_state.approved_tool_results)
            else:
                new_tool_results.pop(step.id, None)

            return {
                "plan": updated_plan,
                "hitl_phase": step_state.phase.value,
                "requires_approval": False,
                "approval_granted": True,
                "approved_step_ids": new_ids,
                "approved_step_fingerprints": new_fps,
                "approved_tool_call_digests": new_tool_digests,
                "approved_tool_calls": new_tool_calls,
                "approved_tool_results": new_tool_results,
                "pending_tool_approval": None,
                "pending_tool_approvals": [
                    item
                    for item in getattr(state, "pending_tool_approvals", [])
                    if str(item.get("step_id") or "") != step.id
                ],
                "pending_approval_step_id": None,
            }

        step_state.reject()
        rejected_ids = (
            list(state.rejected_step_ids)
            if step.id in state.rejected_step_ids
            else [*state.rejected_step_ids, step.id]
        )
        return {
            "plan": updated_plan,
            "hitl_phase": HITLPhase.REJECTED.value,
            "requires_approval": False,
            "approval_granted": False,
            "rejected_step_ids": rejected_ids,
            "pending_approval_step_id": None,
            "current_step_index": state.current_step_index + 1,
        }
