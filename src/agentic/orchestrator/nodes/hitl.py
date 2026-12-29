"""Human-In-The-Loop (HITL) node pausing graph on high-risk steps."""

import asyncio
import hashlib
import hmac
import logging
import threading
import time
from typing import Any

from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt
from redis.exceptions import RedisError

from src.agentic.memory.approval_store import count_pending_approvals
from src.agentic.observability.metrics import HITL_APPROVALS_TOTAL, HITL_PENDING_APPROVALS
from src.agentic.observability.tracing import traced_operation
from src.agentic.orchestrator.state import AgentState, Step
from src.agentic.safety.audit import record_audit_event
from src.agentic.safety.policy import get_policy_manager

logger = logging.getLogger(__name__)

_PENDING_APPROVAL_KEYS: dict[str, float] = {}
_PENDING_APPROVAL_LOCK = threading.Lock()
# Local bound only: the durable Redis slot marker below owns correctness, so a
# local entry expiring must never decrement the shared count (that is exactly
# what leaked +1 whenever a resume happened on another pod or after this TTL).
_PENDING_GAUGE_TTL_SECONDS = 3600.0
_PENDING_REDIS_KEY = "agentic:metrics:hitl:pending"
_PENDING_SLOT_PREFIX = "agentic:metrics:hitl:slot:"


def _prune_expired_pending_locked(now: float) -> int:
    """Drop expired local slot entries (bounded local cache only)."""
    expired = [k for k, exp in _PENDING_APPROVAL_KEYS.items() if exp <= now]
    for k in expired:
        _PENDING_APPROVAL_KEYS.pop(k, None)
    return len(expired)


def _slot_ttl_seconds() -> int:
    try:
        from src.agentic.core.config import get_settings

        return max(
            int(_PENDING_GAUGE_TTL_SECONDS),
            int(getattr(get_settings(), "approval_pending_ttl_seconds", 604800)),
        )
    except (ImportError, RuntimeError, TypeError, ValueError):
        return int(_PENDING_GAUGE_TTL_SECONDS)


def _slot_key(pending_key: str) -> str:
    return f"{_PENDING_SLOT_PREFIX}{hashlib.sha256(pending_key.encode('utf-8')).hexdigest()}"


def _slot_redis_client() -> Any | None:
    """Return the durable state Redis client used for pending approval records."""
    from src.agentic.core.config import get_settings
    from src.agentic.core.redis import get_redis_client

    settings = get_settings()
    state_url = settings.redis_state_url
    if not state_url:
        return None
    return get_redis_client(state_url)


def _claim_pending_slot(pending_key: str) -> bool:
    """Claim the cluster-wide pending slot; True only for the caller that creates it.

    LangGraph replays the node on resume, often on a different pod, and
    ``save_pending_approval`` writes a durable record per approval. A cluster-wide
    Redis ``SET NX`` marker keyed by the pending identity makes the +1 increment
    idempotent across pods and across long reviewer waits.
    """
    now = time.monotonic()
    with _PENDING_APPROVAL_LOCK:
        _prune_expired_pending_locked(now)
        if pending_key in _PENDING_APPROVAL_KEYS:
            return False
    claimed = True
    try:
        client = _slot_redis_client()
    except (ImportError, OSError, RedisError, RuntimeError, TypeError, ValueError):
        logger.debug("HITL pending slot Redis unavailable", exc_info=True)
        client = None
    if client is not None:
        try:
            claimed = bool(
                client.set(_slot_key(pending_key), b"1", nx=True, ex=_slot_ttl_seconds())
            )
        except (OSError, RedisError, RuntimeError, TypeError, ValueError):
            # Fall back to the process-local guard; the exported gauge is read
            # from durable pending records, so it stays accurate regardless.
            logger.debug("HITL pending slot claim failed", exc_info=True)
    with _PENDING_APPROVAL_LOCK:
        if len(_PENDING_APPROVAL_KEYS) >= 8192:
            _PENDING_APPROVAL_KEYS.clear()
        _PENDING_APPROVAL_KEYS[pending_key] = time.monotonic() + _PENDING_GAUGE_TTL_SECONDS
    return claimed


def _release_pending_slot(pending_key: str) -> None:
    """Release the local entry and the cluster-wide Redis slot marker."""
    with _PENDING_APPROVAL_LOCK:
        _PENDING_APPROVAL_KEYS.pop(pending_key, None)
    try:
        client = _slot_redis_client()
        if client is not None:
            client.delete(_slot_key(pending_key))
    except (ImportError, OSError, RedisError, RuntimeError, TypeError, ValueError):
        logger.debug("HITL pending slot release failed", exc_info=True)


def _record_pending_delta(delta: int) -> None:
    """Update a shared pending-approval count, with a local metric fallback."""
    try:
        from src.agentic.core.config import get_settings
        from src.agentic.core.redis import get_redis_client

        settings = get_settings()
        redis_url = settings.redis_state_url or settings.redis_url
        client = get_redis_client(redis_url) if redis_url else None
        if client is not None and hasattr(client, "incrby"):
            value = int(client.incrby(_PENDING_REDIS_KEY, delta))
            if value < 0:
                client.set(_PENDING_REDIS_KEY, 0)
                value = 0
            if hasattr(client, "expire"):
                ttl_seconds = max(
                    int(_PENDING_GAUGE_TTL_SECONDS),
                    int(settings.approval_pending_ttl_seconds),
                )
                client.expire(_PENDING_REDIS_KEY, ttl_seconds)
            HITL_PENDING_APPROVALS.set(value)
            return
    except Exception:
        logger.debug("Shared HITL pending metric update unavailable", exc_info=True)
    if delta > 0:
        HITL_PENDING_APPROVALS.inc(delta)
    elif delta < 0:
        HITL_PENDING_APPROVALS.dec(abs(delta))


def _read_shared_pending_approvals() -> float:
    """Read the cluster-wide pending count at scrape time.

    Setting the gauge only on the pod that handled the approval left every
    other pod reporting a stale value until its next HITL event. A scrape-time
    callback makes all replicas export the same value, and the durable pending
    approval records (``count_pending_approvals``) are the source of truth.
    That count is backed by a Redis expiry index (ZSET), so a Prometheus scrape
    is O(log N) and never scans the full keyspace. The Redis delta counter is
    only a fallback: it must never override the durable count because
    increment/decrement bookkeeping can drift.
    """
    try:
        return float(max(0, count_pending_approvals()))
    except (ImportError, OSError, RedisError, RuntimeError, TypeError, ValueError):
        logger.debug("Durable HITL pending count unavailable", exc_info=True)
    try:
        from src.agentic.core.config import get_settings
        from src.agentic.core.redis import get_redis_client

        settings = get_settings()
        redis_url = settings.redis_state_url or settings.redis_url
        client = get_redis_client(redis_url) if redis_url else None
        if client is not None:
            raw = client.get(_PENDING_REDIS_KEY)
            if raw is not None:
                return max(0.0, float(raw))
    except Exception:
        logger.debug("Shared HITL pending metric read unavailable", exc_info=True)
    return max(0.0, float(HITL_PENDING_APPROVALS._value.get()))


HITL_PENDING_APPROVALS.set_function(_read_shared_pending_approvals)


def _pending_gauge_key(
    thread_id: str | None,
    step_id: str,
    step_fp: str,
    pending_tool: dict[str, Any] | None,
    turn_id: str | None = None,
) -> str:
    tool_digest = str(pending_tool.get("args_digest") or "") if pending_tool else ""
    return f"{thread_id or ''}:{turn_id or ''}:{step_id}:{step_fp}:{tool_digest}"


def compute_step_fingerprint(step: Step) -> str:
    """Computes a cryptographic hash of step parameters to bind approval to exact contents."""
    raw = f"{step.id}:{step.agent}:{step.input_query}:{step.risk_level}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _with_rejected_step(state: AgentState, step_id: str) -> list[str]:
    """Record a human rejection so reflection retries cannot re-approve it."""
    if step_id in state.rejected_step_ids:
        return list(state.rejected_step_ids)
    return [*state.rejected_step_ids, step_id]


def compute_idempotency_key(
    step: Step,
    *,
    tenant_id: str,
    owner_id: str,
    thread_id: str | None = None,
    turn_id: str | None = None,
    step_fingerprint: str | None = None,
    reflection_count: int = 0,
) -> str:
    """Computes a tenant-, owner-, thread-, turn-, and attempt-scoped A2A idempotency key."""
    fp = step_fingerprint or compute_step_fingerprint(step)
    raw = (
        f"{step.id}:{step.agent}:{tenant_id}:{owner_id}:"
        f"{thread_id or 'no_thread'}:{turn_id or 'no_turn'}:{fp}:"
        f"reflection={reflection_count}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@traced_operation("orchestrator.hitl")
async def hitl_node(state: AgentState) -> dict[str, Any]:
    """Inspects pending steps for high-risk actions and triggers HITL interrupt."""
    if not state.plan or not state.plan.steps:
        return {"requires_approval": False}

    completed_ids = {s.id for s in state.plan.steps if s.status == "completed"}
    ready_steps = [
        s
        for s in state.plan.steps
        if s.status == "pending" and all(dep in completed_ids for dep in s.depends_on)
    ]

    if not ready_steps:
        return {"requires_approval": False}

    # Fan-out may have produced several exact-call requests. Prefer the
    # high-risk step that actually owns a recorded request instead of blindly
    # selecting the first one and dropping the requested tool binding.
    recorded_pending: list[dict[str, Any]] = [
        item
        for item in getattr(state, "pending_tool_approvals", [])
        if isinstance(item, dict)
    ]
    if isinstance(state.pending_tool_approval, dict):
        recorded_pending.append(state.pending_tool_approval)
    pending_step_ids = {
        str(item.get("step_id") or "") for item in recorded_pending
    }
    high_risk_candidates = [s for s in ready_steps if s.risk_level == "high"]
    high_risk_step = next(
        (s for s in high_risk_candidates if s.id in pending_step_ids),
        high_risk_candidates[0] if high_risk_candidates else None,
    )

    # If no high-risk step is ready, proceed directly
    if not high_risk_step:
        return {"requires_approval": False}

    step_fp = compute_step_fingerprint(high_risk_step)
    pending_tool = next(
        (
            item
            for item in recorded_pending
            if item.get("step_id") == high_risk_step.id
        ),
        None,
    )

    # Check if previously approved with matching cryptographic fingerprint
    # (unless a specific tool-call approval was requested by the sub-agent).
    if (
        pending_tool is None
        and high_risk_step.id in state.approved_step_ids
        and state.approved_step_fingerprints.get(high_risk_step.id) == step_fp
    ):
        return {"requires_approval": False, "pending_approval_step_id": None}

    # A bare boolean in state is NOT proof of a human decision; the legacy
    # compatibility branch was removed to prevent HITL bypass via checkpoint.
    if state.approval_granted is False:
        HITL_APPROVALS_TOTAL.labels(decision="rejected", risk_level="high").inc()
        updated_steps = [
            s.model_copy(
                update={
                    "status": "failed",
                    "output": "Action rejected by Human-in-the-Loop supervisor.",
                }
            )
            if s.id == high_risk_step.id
            else s
            for s in state.plan.steps
        ]
        updated_plan = state.plan.model_copy(update={"steps": updated_steps})
        new_tool_results = dict(getattr(state, "approved_tool_results", {}) or {})
        new_tool_results.pop(high_risk_step.id, None)
        return {
            "plan": updated_plan,
            "requires_approval": False,
            "approval_granted": False,
            "approved_tool_results": new_tool_results,
            "rejected_step_ids": _with_rejected_step(state, high_risk_step.id),
            "pending_approval_step_id": None,
            "current_step_index": state.current_step_index + 1,
        }

    # Trigger LangGraph HITL interrupt
    logger.info(
        f"Triggering HITL interrupt for high-risk step: {high_risk_step.id} ('{high_risk_step.description}') [fp={step_fp[:8]}]"
    )
    policy = get_policy_manager()
    agent_tools = policy.get_agent_tools(high_risk_step.agent)
    approval_tools = [t for t in agent_tools if policy.is_approval_required(t)]
    turn_id = str(state.metadata.get("turn_id") or state.last_turn_human_message_id or "")
    pending_key = _pending_gauge_key(
        state.thread_id, high_risk_step.id, step_fp, pending_tool, turn_id=turn_id
    )
    now_mono = time.monotonic()
    with _PENDING_APPROVAL_LOCK:
        _prune_expired_pending_locked(now_mono)
    newly_claimed = await asyncio.to_thread(_claim_pending_slot, pending_key)
    if newly_claimed:
        await asyncio.to_thread(_record_pending_delta, 1)
    decremented = False
    try:
        interrupt_payload: dict[str, Any] = {
            "step_id": high_risk_step.id,
            "agent": high_risk_step.agent,
            "description": high_risk_step.description,
            "input_query": high_risk_step.input_query,
            "risk_level": high_risk_step.risk_level,
            "fingerprint": step_fp,
            "turn_id": turn_id,
            "allowed_tools": agent_tools,
            "approval_required_tools": approval_tools,
        }
        if pending_tool is not None:
            interrupt_payload["tool_name"] = pending_tool.get("tool_name")
            interrupt_payload["tool_arguments"] = pending_tool.get("arguments")
            interrupt_payload["args_digest"] = pending_tool.get("args_digest")
        approval_data = interrupt(interrupt_payload)

        # When resumed, approval_data contains the user's decision. Re-verify
        # every server-bound field against the live interrupt before the
        # decision can mutate state: a stale or hand-crafted resume payload
        # must not be able to approve this step or its exact tool call.
        if not isinstance(approval_data, dict):
            raise ValueError("HITL resume payload must be an approval object.")
        bound_step = str(approval_data.get("step_id") or "")
        if not hmac.compare_digest(bound_step, high_risk_step.id):
            raise ValueError("HITL resume does not match the pending step.")
        bound_fingerprint = str(approval_data.get("fingerprint") or "")
        if not hmac.compare_digest(bound_fingerprint, step_fp):
            raise ValueError("HITL resume does not match the pending step fingerprint.")
        bound_turn = str(approval_data.get("turn_id") or "")
        if not hmac.compare_digest(bound_turn, turn_id):
            raise ValueError("HITL resume does not match the pending conversation turn.")
        if pending_tool is not None:
            expected_digest = str(pending_tool.get("args_digest") or "")
            bound_digest = str(approval_data.get("args_digest") or "")
            if not hmac.compare_digest(expected_digest, bound_digest):
                raise ValueError(
                    "HITL resume does not match the pending tool arguments."
                )
        approved = False
        updated_plan = state.plan
        input_modified = False
        if isinstance(approval_data, dict):
            approved = bool(approval_data.get("approved", False))
            modified_input = approval_data.get("modified_input")
            if modified_input is not None and str(modified_input).strip():
                from src.agentic.safety.guardrails import get_guardrails

                sanitized_input = await asyncio.to_thread(
                    get_guardrails().sanitize_input, str(modified_input)
                )
                updated_steps = [
                    s.model_copy(update={"input_query": sanitized_input})
                    if s.id == high_risk_step.id
                    else s
                    for s in state.plan.steps
                ]
                updated_plan = state.plan.model_copy(update={"steps": updated_steps})
                high_risk_step = next(s for s in updated_steps if s.id == high_risk_step.id)
                step_fp = compute_step_fingerprint(high_risk_step)
                input_modified = True
        await asyncio.to_thread(_release_pending_slot, pending_key)
        # The gauge was incremented once when this interrupt was raised;
        # resume always releases exactly that one slot.
        await asyncio.to_thread(_record_pending_delta, -1)
        decremented = True
    except GraphInterrupt:
        # GraphInterrupt is the expected pause signal; the slot was already
        # claimed before ``interrupt()`` so replay cannot double-count it.
        pending_record = {
            **interrupt_payload,
            "thread_id": str(state.thread_id or state.metadata.get("thread_id") or ""),
            "owner_id": str(state.metadata.get("user_id") or ""),
            "tenant_id": str(state.metadata.get("tenant_id") or "").strip().lower(),
            "requester_id": str(state.metadata.get("user_id") or ""),
            "created_at": time.time(),
            "status": "pending",
        }
        if not pending_record["tenant_id"]:
            from src.agentic.core.config import get_settings, is_strict_env

            settings = get_settings()
            if is_strict_env(settings):
                raise ValueError(
                    "Pending approvals require a verified tenant context"
                ) from None
            pending_record["tenant_id"] = str(
                settings.rag_default_tenant_id or "public"
            ).strip().lower()
        from src.agentic.memory.approval_store import save_pending_approval

        try:
            await asyncio.to_thread(save_pending_approval, pending_record)
        except Exception:
            # Durable state failed after the gauge was incremented; release
            # both the local key and the shared count before propagating.
            await asyncio.to_thread(_release_pending_slot, pending_key)
            await asyncio.to_thread(_record_pending_delta, -1)
            raise
        try:
            from src.agentic.core.config import get_settings
            from src.agentic.core.providers import emit_registered_notification

            base_url = (get_settings().notification_public_app_url or "").rstrip("/")
            action_url = f"{base_url}/approvals/{pending_record['thread_id']}" if base_url else None
            await emit_registered_notification(
                event_type="hitl_pending",
                severity="warning",
                title="HITL approval required",
                summary=f"Step '{high_risk_step.id}' ({high_risk_step.agent}) is paused waiting for supervisor approval.",
                source="orchestrator.hitl",
                tenant_id=pending_record["tenant_id"],
                thread_id=pending_record["thread_id"],
                step_id=high_risk_step.id,
                action_url=action_url,
                metadata={
                    "agent": high_risk_step.agent,
                    "risk_level": high_risk_step.risk_level,
                },
            )
        except Exception:
            logger.debug("Skipping hitl_pending notification emit", exc_info=True)
        raise
    except Exception:
        if not decremented:
            await asyncio.to_thread(_release_pending_slot, pending_key)
            await asyncio.to_thread(_record_pending_delta, -1)
        raise

    approver_from_resume = (
        approval_data.get("approver_id") if isinstance(approval_data, dict) else None
    )
    actor_id = str(approver_from_resume or state.metadata.get("user_id") or "supervisor")
    reason_note = (
        str(approval_data.get("reason"))
        if isinstance(approval_data, dict) and approval_data.get("reason")
        else None
    )
    if approved:
        HITL_APPROVALS_TOTAL.labels(decision="approved", risk_level="high").inc()
        await asyncio.to_thread(
            record_audit_event,
            event_type="hitl_decision",
            actor_id=actor_id,
            thread_id=state.thread_id,
            step_id=high_risk_step.id,
            decision="approved",
            risk_level=high_risk_step.risk_level,
            details={
                "agent": high_risk_step.agent,
                "fingerprint": step_fp,
                "reason": reason_note,
                "tenant_id": str(state.metadata.get("tenant_id") or ""),
            },
        )
    else:
        HITL_APPROVALS_TOTAL.labels(decision="rejected", risk_level="high").inc()
        await asyncio.to_thread(
            record_audit_event,
            event_type="hitl_decision",
            actor_id=actor_id,
            thread_id=state.thread_id,
            step_id=high_risk_step.id,
            decision="rejected",
            risk_level=high_risk_step.risk_level,
            details={
                "agent": high_risk_step.agent,
                "fingerprint": step_fp,
                "reason": reason_note,
                "tenant_id": str(state.metadata.get("tenant_id") or ""),
            },
        )
        # Direct mutation for legacy in-memory references alongside immutable plan delta
        high_risk_step.status = "failed"
        high_risk_step.output = "Action rejected by Human-in-the-Loop supervisor."
        updated_steps = [
            s.model_copy(
                update={
                    "status": "failed",
                    "output": "Action rejected by Human-in-the-Loop supervisor.",
                }
            )
            if s.id == high_risk_step.id
            else s
            for s in updated_plan.steps
        ]
        updated_plan = updated_plan.model_copy(update={"steps": updated_steps})

    from src.agentic.core.providers import emit_registered_notification

    try:
        decision_label = "approved" if approved else "rejected"
        await emit_registered_notification(
            event_type="hitl_decision",
            severity="info",
            title=f"HITL decision: {decision_label}",
            summary=f"Step '{high_risk_step.id}' was {decision_label} by supervisor.",
            source="orchestrator.hitl",
            tenant_id=str(state.metadata.get("tenant_id") or "") or None,
            thread_id=state.thread_id,
            step_id=high_risk_step.id,
            metadata={
                "agent": high_risk_step.agent,
                "decision": decision_label,
                "risk_level": high_risk_step.risk_level,
            },
        )
    except Exception:
        logger.debug("Skipping hitl_decision notification emit", exc_info=True)

    from src.agentic.orchestrator.hitl_state_machine import HITLStateMachine

    machine = HITLStateMachine.from_agent_state(state)
    return machine.apply_decision(
        state,
        step=high_risk_step,
        step_fp=step_fp,
        pending_tool=pending_tool,
        approved=approved,
        input_modified=input_modified,
        updated_plan=updated_plan,
    )
