"""Single authoritative HITLStateMachine with cryptographic step/args binding and four-eyes."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from src.agentic.domain.errors import ApprovalDeniedError, ConflictError
from src.agentic.domain.models import (
    ApprovalDecision,
    HITLState,
    Step,
    ToolCallRequest,
    canonical_args_digest,
)


def request_approval(
    *,
    step: Step,
    turn_id: str,
    requester_id: str,
    tool_name: str,
    tool_args: dict[str, object],
    reason: str,
    ttl_seconds: int = 86400 * 7,
) -> HITLState:
    """Transition idle -> pending bound to exact turn, step_fingerprint, and args_digest."""
    now = datetime.now(UTC)
    digest = canonical_args_digest(tool_name, tool_args)
    tool_call = ToolCallRequest(
        call_id=uuid4().hex,
        tool_name=tool_name,
        args=tool_args,
        args_digest=digest,
        risk_level="high",
        reason=reason,
    )
    return HITLState(
        phase="pending",
        approval_id=uuid4().hex,
        turn_id=turn_id,
        requester_id=requester_id,
        step_id=step.id,
        step_fingerprint=step.fingerprint,
        tool_call=tool_call,
        expires_at=now + timedelta(seconds=max(60, ttl_seconds)),
    )


def apply_decision(
    state: HITLState,
    decision: ApprovalDecision,
    *,
    approver_id: str,
    strict: bool,
    grant_token: str | None = None,
) -> HITLState:
    """Validate and apply approve/reject transition (constant-time digest checks + four-eyes)."""
    if state.phase != "pending":
        raise ConflictError(f"Approval is not pending (current phase='{state.phase}').")
    if state.expires_at is not None and datetime.now(UTC) >= state.expires_at:
        raise ConflictError("Approval request has expired.")
    if strict and state.requester_id and approver_id == state.requester_id:
        raise ApprovalDeniedError("Four-eyes policy violated: requester cannot approve own tool call.")
    if (
        decision.expected_step_fingerprint
        and state.step_fingerprint
        and not hmac.compare_digest(decision.expected_step_fingerprint, state.step_fingerprint)
    ):
        raise ApprovalDeniedError("Step fingerprint mismatch (possible plan substitution).")
    if (
        decision.expected_args_digest
        and state.tool_call is not None
        and not hmac.compare_digest(decision.expected_args_digest, state.tool_call.args_digest)
    ):
        raise ApprovalDeniedError("Tool arguments digest mismatch.")

    now = datetime.now(UTC)
    if decision.decision == "reject":
        return state.model_copy(
            update={
                "phase": "rejected",
                "decision": "reject",
                "approver_id": approver_id,
                "comment": decision.comment,
                "decided_at": now,
            }
        )
    return state.model_copy(
        update={
            "phase": "approved",
            "decision": "approve",
            "approver_id": approver_id,
            "modified_input": decision.modified_input,
            "comment": decision.comment,
            "grant_token": grant_token,
            "decided_at": now,
        }
    )


def mark_consumed(state: HITLState) -> HITLState:
    if state.phase != "approved":
        raise ConflictError(f"Cannot consume HITL state in phase='{state.phase}'.")
    return state.model_copy(update={"phase": "consumed"})
