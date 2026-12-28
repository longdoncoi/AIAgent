"""Async queued chat job submission, polling, and queue stats endpoints."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import cast

from fastapi import APIRouter, Depends, HTTPException

from src.agentic.api.deps import get_current_user, get_guardrails_dep, require_role, require_scope
from src.agentic.api.queue import (
    JobNotFoundError,
    JobOwnershipError,
    QueueFullError,
    QueueUnavailableError,
    get_chat_queue,
)
from src.agentic.core.config import get_settings
from src.agentic.core.errors import GuardrailUnavailable, GuardrailViolation
from src.agentic.core.schemas import (
    ChatJobStatusResponse,
    ChatJobSubmitResponse,
    ChatRequest,
)
from src.agentic.memory.thread_registry import (
    ThreadOwnershipError,
    ThreadRegistryUnavailable,
    get_thread_registry,
)
from src.agentic.safety.audit import record_audit_event
from src.agentic.safety.guardrails import GuardrailManager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post("/async", status_code=202, response_model=ChatJobSubmitResponse)
async def chat_async_submit_endpoint(
    req: ChatRequest,
    guardrails: GuardrailManager = Depends(get_guardrails_dep),
    user: dict[str, object] = Depends(require_scope("chat:invoke")),
) -> ChatJobSubmitResponse:
    """Enqueue a chat request for asynchronous background execution (HTTP 202)."""
    if not get_settings().chat_queue_enabled:
        raise HTTPException(status_code=503, detail="Async chat queue is disabled.")
    thread_id = req.thread_id or str(uuid.uuid4())
    owner_id = str(user.get("user_id") or "anonymous_user")
    default_tenant = get_settings().rag_default_tenant_id
    tenant_id = str(user.get("tenant_id") or default_tenant)
    registry = get_thread_registry()
    try:
        checkpoint_thread_id = await registry.claim(thread_id, owner_id, tenant_id)
    except ThreadOwnershipError as exc:
        await asyncio.to_thread(
            record_audit_event,
            event_type="thread_access_denied",
            actor_id=owner_id,
            thread_id=thread_id,
            decision="denied",
            details={"tenant_id": tenant_id, "reason": "owned_by_another_principal"},
        )
        raise HTTPException(status_code=403, detail="Thread is owned by another principal.") from exc
    except ThreadRegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail="Thread registry is unavailable.") from exc

    try:
        clean_query = await guardrails.asanitize_input(req.query, tenant_id=tenant_id)
        safe_metadata = await asyncio.to_thread(
            guardrails.sanitize_context,
            cast(dict[str, object], req.metadata),
            tenant_id=tenant_id,
        )
    except GuardrailUnavailable as gu:
        logger.error("Guardrail infrastructure unavailable: %s", gu)
        raise HTTPException(
            status_code=503,
            detail="Safety guardrail is temporarily unavailable.",
        ) from gu
    except GuardrailViolation as gv:
        await asyncio.to_thread(
            record_audit_event,
            event_type="guardrail_violation",
            actor_id=owner_id,
            thread_id=thread_id,
            decision="blocked",
            details={"tenant_id": tenant_id, "rule": gv.rule, "stage": "input"},
        )
        raise HTTPException(
            status_code=400,
            detail=f"{gv.message} (rule: {gv.rule})",
        ) from gv

    chat_queue = get_chat_queue()
    try:
        job_id, queue_position = await chat_queue.enqueue_job(
            thread_id=thread_id,
            checkpoint_thread_id=checkpoint_thread_id,
            owner_id=owner_id,
            tenant_id=tenant_id,
            clean_query=clean_query,
            safe_metadata=safe_metadata,
            user=user,
        )
    except (QueueFullError, QueueUnavailableError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc

    return ChatJobSubmitResponse(
        job_id=job_id,
        thread_id=thread_id,
        status="queued",
        queue_position=queue_position,
        status_url=f"/api/v1/chat/jobs/{job_id}",
    )


@router.get("/jobs/{job_id}", response_model=ChatJobStatusResponse)
async def chat_async_status_endpoint(
    job_id: str,
    user: dict[str, object] = Depends(get_current_user),
) -> ChatJobStatusResponse:
    """Poll the status and result of a queued async chat job."""
    owner_id = str(user.get("user_id") or "anonymous_user")
    default_tenant = get_settings().rag_default_tenant_id
    tenant_id = str(user.get("tenant_id") or default_tenant)
    chat_queue = get_chat_queue()
    try:
        return await chat_queue.get_job_status(job_id, owner_id=owner_id, tenant_id=tenant_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except QueueUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/queue/stats")
async def chat_queue_stats_endpoint(
    _user: dict[str, object] = Depends(require_role(["admin", "supervisor"])),
) -> dict[str, int]:
    """Return live chat queue depth and active execution capacity."""
    try:
        return await get_chat_queue().get_stats()
    except QueueUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
