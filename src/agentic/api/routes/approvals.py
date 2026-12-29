"""Human-in-the-loop (HITL) approval endpoints to resume paused executions with RBAC."""

import asyncio
import hmac
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from langgraph.types import Command

from src.agentic.api.deps import get_graph, require_role
from src.agentic.api.queue import (
    QueueFullError,
    QueueTimeoutError,
    QueueUnavailableError,
    get_chat_queue,
)
from src.agentic.api.routes.chat import build_runtime_config
from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.deadline import (
    ExecutionDeadlineExceeded,
    ExecutionLeaseLost,
    run_with_deadline,
)
from src.agentic.core.errors import GuardrailUnavailable, GuardrailViolation
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.core.retry_budget import retry_budget_scope
from src.agentic.core.schemas import ApprovalRequest, ApprovalResponse
from src.agentic.memory.approval_store import (
    delete_pending_approval,
    list_pending_approvals,
)
from src.agentic.memory.thread_registry import (
    ThreadBusyError,
    ThreadRegistryUnavailable,
    get_thread_registry,
)
from src.agentic.observability.genai_conventions import langfuse_trace_context
from src.agentic.safety.audit import record_audit_event
from src.agentic.safety.guardrails import get_guardrails, sanitize_approval_records

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/approvals", tags=["Approvals"])


@router.get("/pending")
async def pending_approvals_endpoint(
    current_user: dict[str, Any] = Depends(require_role(["admin", "supervisor"])),
) -> dict[str, Any]:
    """List durable approvals for the caller's tenant only (redacted for display)."""
    tenant_id = str(current_user.get("tenant_id") or get_settings().rag_default_tenant_id)
    records = await asyncio.to_thread(list_pending_approvals, tenant_id)
    sanitized = await asyncio.to_thread(sanitize_approval_records, records)
    return {"tenant_id": tenant_id, "approvals": sanitized}


@router.post("/{thread_id}/resume", response_model=ApprovalResponse)
async def resume_hitl_endpoint(
    thread_id: str,
    req: ApprovalRequest,
    graph: Any = Depends(get_graph),
    current_user: dict[str, Any] = Depends(require_role(["admin", "supervisor"])),
) -> ApprovalResponse:
    """Resumes an interrupted LangGraph state with human decision."""
    if req.thread_id != thread_id:
        raise HTTPException(status_code=400, detail="Path and payload thread IDs do not match.")
    tenant_id = str(current_user.get("tenant_id") or get_settings().rag_default_tenant_id)
    registry = get_thread_registry()
    queue = get_chat_queue()
    try:
        owner_id = await registry.owner(thread_id, tenant_id)
    except ThreadRegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail="Thread registry is unavailable.") from exc
    if owner_id is None:
        raise HTTPException(status_code=404, detail="Thread was not found.")
    try:
        checkpoint_thread_id = await registry.checkpoint_thread_id(
            thread_id, owner_id, tenant_id
        )
    except ThreadRegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail="Thread registry is unavailable.") from exc
    config = build_runtime_config(
        checkpoint_thread_id=checkpoint_thread_id,
        owner_id=owner_id,
        tenant_id=tenant_id,
        public_thread_id=thread_id,
    )

    state_snapshot = await graph.aget_state(config)
    if not state_snapshot.next:
        raise HTTPException(
            status_code=400,
            detail=f"Thread '{thread_id}' is not in an interrupted state or has already finished.",
        )

    interrupt_value: Any | None = None
    if state_snapshot.tasks and state_snapshot.tasks[0].interrupts:
        interrupt_value = state_snapshot.tasks[0].interrupts[0].value
    pending_step_id = (
        str(interrupt_value.get("step_id"))
        if isinstance(interrupt_value, dict) and interrupt_value.get("step_id")
        else None
    )
    if pending_step_id != req.step_id:
        raise HTTPException(status_code=409, detail="Approval does not match the pending step.")

    pending_fingerprint = (
        str(interrupt_value.get("fingerprint"))
        if isinstance(interrupt_value, dict) and interrupt_value.get("fingerprint")
        else None
    )
    pending_args_digest = (
        str(interrupt_value.get("args_digest"))
        if isinstance(interrupt_value, dict) and interrupt_value.get("args_digest")
        else None
    )
    pending_turn_id = (
        str(interrupt_value.get("turn_id"))
        if isinstance(interrupt_value, dict) and interrupt_value.get("turn_id")
        else None
    )
    approver_id = str(current_user.get("user_id") or "supervisor")
    settings = get_settings()
    values = getattr(state_snapshot, "values", None)
    thread_metadata = values.get("metadata", {}) if isinstance(values, dict) else {}
    thread_tenant = (
        str(thread_metadata.get("tenant_id")).strip().lower()
        if isinstance(thread_metadata, dict) and thread_metadata.get("tenant_id")
        else None
    )
    approver_tenant = (
        str(current_user.get("tenant_id")).strip().lower()
        if current_user.get("tenant_id")
        else None
    )
    if thread_tenant and approver_tenant and thread_tenant != approver_tenant:
        raise HTTPException(
            status_code=403,
            detail="Cross-tenant approval is forbidden.",
        )
    if is_strict_env(settings) and owner_id and approver_id == owner_id:
        raise HTTPException(
            status_code=403,
            detail="Four-eyes policy: requester cannot approve their own high-risk action.",
        )

    # Bind the decision to the checkpoint interrupt whenever the interrupt
    # exposes a binding. The strict-environment gate is not sufficient: the
    # queued resume is replayed later by a worker, so any mismatch must be
    # rejected here as well as re-verified inside ``hitl_node``.
    if pending_fingerprint:
        supplied_fingerprint = req.decision.fingerprint
        if (
            not supplied_fingerprint
            or not hmac.compare_digest(pending_fingerprint, supplied_fingerprint)
        ):
            raise HTTPException(
                status_code=409,
                detail="Approval does not match the pending step fingerprint.",
            )
    elif is_strict_env(settings):
        raise HTTPException(
            status_code=409,
            detail="Approval does not match the pending step fingerprint.",
        )
    if pending_args_digest:
        supplied_args_digest = req.decision.args_digest
        if (
            not supplied_args_digest
            or not hmac.compare_digest(pending_args_digest, supplied_args_digest)
        ):
            raise HTTPException(
                status_code=409,
                detail="Approval does not match the pending tool arguments.",
            )
    if pending_turn_id:
        supplied_turn_id = req.decision.turn_id
        if (
            not supplied_turn_id
            or not hmac.compare_digest(pending_turn_id, supplied_turn_id)
        ):
            raise HTTPException(
                status_code=409,
                detail="Approval does not match the pending conversation turn.",
            )

    logger.info(
        f"Resuming thread '{thread_id}' with decision: approved={req.decision.approved} by {approver_id}"
    )

    # Server-verified bindings, not client-supplied values, travel to the
    # worker. ``hitl_node`` compares every field again before acting.
    resume_payload: dict[str, object] = {
        "approved": req.decision.approved,
        "reason": req.decision.reason,
        "modified_input": req.decision.modified_input,
        "approver_id": approver_id,
        "step_id": pending_step_id or req.step_id,
        "fingerprint": pending_fingerprint or req.decision.fingerprint,
        "args_digest": pending_args_digest,
        "turn_id": pending_turn_id or req.decision.turn_id,
    }

    requester_roles_raw = (
        thread_metadata.get("user_roles")
        if isinstance(thread_metadata, dict)
        else None
    )
    if requester_roles_raw is None and isinstance(thread_metadata, dict):
        requester_roles_raw = thread_metadata.get("roles")
    requester_roles = (
        tuple(str(r) for r in requester_roles_raw)
        if isinstance(requester_roles_raw, (list, tuple, set))
        else ()
    )
    requester_client_id = (
        str(thread_metadata.get("client_id") or "unattributed")
        if isinstance(thread_metadata, dict)
        else "unattributed"
    )
    requester_department = (
        str(thread_metadata.get("department") or "public")
        if isinstance(thread_metadata, dict)
        else "public"
    )
    requester_user: dict[str, object] = {
        "user_id": owner_id,
        "tenant_id": tenant_id,
        "roles": list(requester_roles),
        "client_id": requester_client_id,
        "department": requester_department,
    }

    # Only a distributed queue guarantees that a separate worker consumes the
    # job. Local/single-process deployments have no worker pool, so the HTTP
    # handler must execute inline after acquiring the checkpoint lease.
    if queue.uses_distributed_backend():
        try:
            await asyncio.to_thread(
                record_audit_event,
                event_type="hitl_resume_authorized",
                actor_id=approver_id,
                thread_id=thread_id,
                step_id=req.step_id,
                decision="approved" if req.decision.approved else "rejected",
                risk_level="high",
                details={"owner_id": owner_id, "tenant_id": tenant_id, "queued": True},
            )
            job_id, _ = await queue.enqueue_approval_resume(
                thread_id=thread_id,
                checkpoint_thread_id=checkpoint_thread_id,
                owner_id=owner_id,
                tenant_id=tenant_id,
                step_id=req.step_id,
                resume_payload=resume_payload,
                user=requester_user,
            )
            return ApprovalResponse(
                thread_id=thread_id,
                status="resumed" if req.decision.approved else "aborted",
                message=f"Execution for thread '{thread_id}' has been queued.",
                job_id=job_id,
            )
        except (QueueFullError, QueueTimeoutError) as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except QueueUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    lease_token = ""
    lease_heartbeat: asyncio.Task[None] | None = None
    lease_lost = asyncio.Event()
    try:
        lease_token = await registry.acquire_lease(thread_id, owner_id, tenant_id)
        lease_heartbeat = registry.start_lease_heartbeat(
            thread_id, lease_token, tenant_id, lost_event=lease_lost
        )
    except ThreadBusyError as exc:
        raise HTTPException(
            status_code=409,
            detail="Thread is already processing another request.",
        ) from exc
    except ThreadRegistryUnavailable as exc:
        raise HTTPException(
            status_code=503, detail="Thread lease registry is unavailable."
        ) from exc

    exec_token = set_tool_execution_context(
        ToolExecutionContext(
            agent_name="supervisor",
            step_id=req.step_id,
            owner_id=owner_id,
            user_roles=requester_roles,
            tenant_id=tenant_id,
            client_id=requester_client_id,
            department=requester_department,
        )
    )
    chat_slot: Any | None = None
    try:
        if settings.chat_queue_enabled:
            chat_slot = await get_chat_queue().acquire_slot()
        await asyncio.to_thread(
            record_audit_event,
            event_type="hitl_resume_authorized",
            actor_id=approver_id,
            thread_id=thread_id,
            step_id=req.step_id,
            decision="approved" if req.decision.approved else "rejected",
            risk_level="high",
            details={
                "owner_id": owner_id,
                "tenant_id": tenant_id,
                "reason": req.decision.reason,
                "modified_input": bool(req.decision.modified_input),
            },
        )

        # Resume LangGraph by passing Command(resume=...)
        with (
            langfuse_trace_context(
                user_id=owner_id,
                session_id=thread_id,
                tenant_id=tenant_id,
                department=requester_department,
                trace_name="chat.approval_resume",
            ),
            retry_budget_scope(),
        ):
            resumed_state = await run_with_deadline(
                graph.ainvoke(Command(resume=resume_payload), config=config),
                timeout=float(settings.graph_execution_timeout_seconds),
                lease_lost=lease_lost,
                label=f"approval resume thread {thread_id}",
            )
        action_status: Literal["resumed", "aborted"] = (
            "resumed" if req.decision.approved else "aborted"
        )
        final_answer = None
        if isinstance(resumed_state, dict):
            final_answer = resumed_state.get("final_answer")
        elif hasattr(resumed_state, "final_answer"):
            final_answer = resumed_state.final_answer
        if final_answer is not None:
            final_answer = await asyncio.to_thread(
                get_guardrails().sanitize_output, str(final_answer)
            )

        requires_approval = False
        pending_approval_step: str | None = None
        if req.decision.approved:
            post_snapshot = await graph.aget_state(config)
            post_next = getattr(post_snapshot, "next", None)
            if isinstance(post_next, (tuple, list)) and bool(post_next):
                requires_approval = True
                post_tasks = getattr(post_snapshot, "tasks", None)
                if isinstance(post_tasks, (tuple, list)) and post_tasks:
                    first_interrupts = getattr(post_tasks[0], "interrupts", None)
                    if isinstance(first_interrupts, (tuple, list)) and first_interrupts:
                        iv = getattr(first_interrupts[0], "value", None)
                        if isinstance(iv, dict) and iv.get("step_id") is not None:
                            pending_approval_step = str(iv.get("step_id"))

        if not requires_approval:
            await asyncio.to_thread(delete_pending_approval, tenant_id, thread_id)

        return ApprovalResponse(
            thread_id=thread_id,
            status=action_status,
            message=f"Execution for thread '{thread_id}' has been {action_status}.",
            final_answer=final_answer,
            requires_approval=requires_approval,
            pending_approval_step=pending_approval_step,
        )
    except GuardrailUnavailable as gu:
        logger.error("Guardrail infrastructure unavailable during resume: %s", gu)
        raise HTTPException(
            status_code=503,
            detail="Safety guardrail is temporarily unavailable.",
        ) from gu
    except GuardrailViolation as gv:
        raise HTTPException(
            status_code=400,
            detail=f"{gv.message} (rule: {gv.rule})",
        ) from gv
    except ExecutionLeaseLost as exc:
        raise HTTPException(
            status_code=409,
            detail="Thread ownership was lost during execution; the result was discarded.",
        ) from exc
    except ExecutionDeadlineExceeded as exc:
        raise HTTPException(
            status_code=504,
            detail="Agent execution timed out.",
        ) from exc
    except (QueueFullError, QueueTimeoutError) as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except QueueUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as e:
        logger.error(f"Error resuming graph on thread {thread_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to resume execution.") from e
    finally:
        reset_tool_execution_context(exec_token)
        await registry.stop_lease_heartbeat(lease_heartbeat)
        if lease_token:
            await registry.release_lease(thread_id, lease_token, tenant_id)
        if chat_slot is not None:
            await get_chat_queue().release_slot(chat_slot)
