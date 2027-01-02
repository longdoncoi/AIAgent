"""Unified FastAPI route handlers (chat SSE, approvals, admin, DLQ, webhooks, health, metrics)."""

from __future__ import annotations

import asyncio
import hmac
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src.agentic.application.container import AppContainer
from src.agentic.domain.context import ExecutionContext, Principal
from src.agentic.domain.errors import AuthenticationError, AuthorizationError, RateLimitError
from src.agentic.domain.models import ApprovalDecision
from src.agentic.entrypoints.http.sse import encode_safe_sse_stream
from src.agentic.infrastructure.observability.metrics import REGISTRY
from src.agentic.ports.observability import NotificationEvent

router = APIRouter()


class ChatStreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=16_000)
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=128)


class WorkflowSignalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signal_name: str = Field(min_length=1, max_length=64)
    payload: dict[str, object] | None = None


class RTBFRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=64)
    owner_id: str = Field(min_length=1, max_length=255)
    dry_run: bool = False


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


async def get_principal(
    request: Request,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> Principal:
    cached: Principal | None = getattr(request.state, "principal", None)
    if cached is not None:
        return cached
    if not container.settings.auth.require_auth and not container.settings.is_strict:
        principal = Principal(subject="dev-user", tenant_id="default", roles=("admin",))
        request.state.principal = principal
        return principal
    if container.jwt_verifier is None:
        raise AuthenticationError("JWT verifier not initialized.")
    principal = await container.jwt_verifier.verify_bearer(authorization)
    request.state.principal = principal
    return principal


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(
    response: Response,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    snap = await container.health_snapshot()
    if snap.get("status") != "ok":
        response.status_code = 503
    return snap


@router.get("/metrics")
async def metrics(
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> Response:
    token_secret = container.settings.auth.metrics_auth_token
    if container.settings.is_strict or token_secret is not None:
        if token_secret is None or not token_secret.get_secret_value().strip():
            raise AuthenticationError("Metrics bearer token is not configured.")
        expected = f"Bearer {token_secret.get_secret_value()}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise AuthenticationError("Invalid metrics bearer token.")
    payload = await asyncio.to_thread(generate_latest, REGISTRY)
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)


@router.post("/api/v1/chat/stream")
async def chat_stream(
    body: ChatStreamRequest,
    request: Request,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    assert container.guardrails is not None and container.chat_service is not None
    # Pre-stream checks raise typed DomainError -> proper HTTP 400/429/503 RFC 9457.
    guarded = await container.guardrails.check_input(body.query)
    if container.rate_limiter is not None:
        est_tokens = max(64, len(guarded.text) // 4 + 256)
        tok_rl = await container.rate_limiter.check_tokens(
            user_key=f"{principal.tenant_id}:{principal.subject}",
            estimated_tokens=est_tokens,
        )
        if not tok_rl.allowed:
            raise RateLimitError(tok_rl.reason or "Token rate limit exceeded.")

    request_id = str(getattr(request.state, "request_id", uuid.uuid4().hex))
    ctx = ExecutionContext(
        principal=principal,
        request_id=request_id,
        turn_id=uuid.uuid4().hex,
        thread_id=body.thread_id,
        deadline_monotonic=time.monotonic() + float(container.settings.safety.graph_execution_timeout_seconds),
    )

    async def _gen() -> Any:
        assert container.chat_service is not None and container.guardrails is not None
        async with container.bulkhead.acquire():
            stream = container.chat_service.stream_turn(
                query=guarded.text,
                thread_id=body.thread_id,
                context=ctx,
                safety_flags=guarded.flags,
            )
            safe_guard = container.guardrails.new_streaming_guard()
            async for chunk in encode_safe_sse_stream(stream, guard=safe_guard):
                if await request.is_disconnected():
                    break
                yield chunk

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.post("/api/v1/approvals/{thread_id}/{approval_id}/decision", status_code=202)
async def decide_approval(
    thread_id: str,
    approval_id: str,
    body: ApprovalDecision,
    request: Request,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    if not principal.is_approver:
        raise AuthorizationError("Approver or admin role required.")
    assert container.approval_service is not None
    ctx = ExecutionContext(
        principal=principal,
        request_id=str(getattr(request.state, "request_id", uuid.uuid4().hex)),
        turn_id=uuid.uuid4().hex,
        thread_id=thread_id,
    )
    return await container.approval_service.decide(
        thread_id=thread_id,
        approval_id=approval_id,
        decision=body,
        context=ctx,
    )


@router.post("/api/v1/admin/policy/reload")
async def reload_policy(
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    if not principal.is_admin:
        raise AuthorizationError("Admin role required.")
    assert container.admin_service is not None
    return container.admin_service.reload_policy()


@router.post("/api/v1/admin/workflows/{workflow_id}/signal")
async def signal_workflow(
    workflow_id: str,
    body: WorkflowSignalBody,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    if not principal.is_admin:
        raise AuthorizationError("Admin role required.")
    assert container.admin_service is not None
    return await container.admin_service.signal_workflow(
        workflow_id=workflow_id, signal_name=body.signal_name, payload=body.payload
    )


@router.get("/api/v1/admin/notifications/dlq")
async def inspect_notifications_dlq(
    limit: int = 50,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    if not principal.is_admin:
        raise AuthorizationError("Admin role required.")
    safe_limit = max(1, min(limit, 200))
    if container.redis_pools is None:
        return {"count": 0, "items": []}
    state_redis = container.redis_pools.state_client()
    dlq_key = container.settings.notifications.dlq_key
    depth = int(await state_redis.xlen(dlq_key))
    entries = await state_redis.xrevrange(dlq_key, max="+", min="-", count=safe_limit)
    items = [
        {
            "id": eid.decode("utf-8") if isinstance(eid, bytes) else str(eid),
            "fields": {
                (k.decode("utf-8") if isinstance(k, bytes) else str(k)): (
                    v.decode("utf-8") if isinstance(v, bytes) else str(v)
                )
                for k, v in fields.items()
            },
        }
        for eid, fields in (entries or [])
        if isinstance(fields, dict)
    ]
    return {"count": depth, "items": items}


@router.post("/api/v1/admin/rtbf/purge")
async def purge_user(
    body: RTBFRequest,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    same_tenant = principal.tenant_id == body.tenant_id
    allowed = (
        principal.is_platform_admin
        or (principal.is_admin and same_tenant)
        or (same_tenant and principal.subject == body.owner_id)
    )
    if not allowed:
        raise AuthorizationError("Cannot purge another tenant or principal's data.")
    assert container.rtbf_service is not None
    report = await container.rtbf_service.purge(
        tenant_id=body.tenant_id, owner_id=body.owner_id, dry_run=body.dry_run
    )
    return {
        "tenant_id": report.tenant_id,
        "owner_id": report.owner_id,
        "dry_run": report.dry_run,
        "counts": report.counts,
        "errors": report.errors,
    }


@router.post("/api/v1/webhooks/alertmanager", status_code=202)
async def alertmanager_webhook(
    payload: dict[str, object],
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    cfg = container.settings.notifications
    if not cfg.alertmanager_webhook_enabled or cfg.alertmanager_webhook_token is None:
        raise AuthorizationError("Alertmanager webhook is disabled.")
    expected = f"Bearer {cfg.alertmanager_webhook_token.get_secret_value()}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise AuthenticationError("Invalid Alertmanager webhook token.")
    alerts = payload.get("alerts")
    count = 0
    if isinstance(alerts, list) and container.notifications is not None:
        for alert in alerts:
            if not isinstance(alert, dict):
                continue
            labels_raw = alert.get("labels")
            labels: dict[str, Any] = labels_raw if isinstance(labels_raw, dict) else {}
            ann_raw = alert.get("annotations")
            ann: dict[str, Any] = ann_raw if isinstance(ann_raw, dict) else {}
            raw_sev = str(labels.get("severity", "warning")).lower()
            sev = raw_sev if raw_sev in {"info", "warning", "critical"} else "warning"
            await container.notifications.emit(
                NotificationEvent(
                    event_type="alertmanager",
                    severity=sev,  # type: ignore[arg-type]
                    title=str(labels.get("alertname", "Alert")),
                    summary=str(ann.get("summary", "Operational alert received.")),
                    source="alertmanager",
                    dedup_key=str(alert.get("fingerprint", "")),
                )
            )
            count += 1
    return {"accepted": count}
