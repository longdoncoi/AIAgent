"""Platform-admin API routes for notification status, test sends, and DLQ replay."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from src.agentic.api.deps import require_platform_admin
from src.agentic.notifications.models import NotificationChannelName
from src.agentic.notifications.service import get_notification_service
from src.agentic.safety.audit import record_audit_event

router = APIRouter(prefix="/api/v1/admin/notifications", tags=["Notifications"])


class NotificationTestRequest(BaseModel):
    """Payload for sending an immediate probe notification to one channel."""

    channel: NotificationChannelName
    message: str | None = Field(default=None, max_length=500)


class NotificationDLQReplayRequest(BaseModel):
    """Payload for replaying one or a bounded batch of DLQ entries."""

    entry_id: str | None = Field(default=None, max_length=128)
    limit: int = Field(default=50, ge=1, le=100)


@router.get("/status")
async def notification_status_endpoint(
    current_user: dict[str, object] = Depends(require_platform_admin()),
) -> dict[str, object]:
    """Return redacted channel configuration, circuit breaker state, and queue depths."""
    del current_user
    return await get_notification_service().status_snapshot()


@router.post("/test")
async def notification_test_endpoint(
    req: NotificationTestRequest,
    current_user: dict[str, object] = Depends(require_platform_admin()),
) -> dict[str, object]:
    """Send an immediate test notification bypassing dedup and report provider outcome."""
    actor_id = str(current_user.get("user_id") or "platform_admin")
    result = await get_notification_service().send_direct_test(
        req.channel,
        message=req.message,
        actor_id=actor_id,
    )
    return {
        "channel": req.channel,
        "outcome": result.outcome,
        "status_code": result.status_code,
        "error_code": result.error_code,
        "error_message": result.error_message,
    }


@router.get("/dlq")
async def notification_dlq_list_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    current_user: dict[str, object] = Depends(require_platform_admin()),
) -> dict[str, object]:
    """List recent failed notification envelopes held in the dead-letter stream."""
    del current_user
    items = await get_notification_service().queue.list_dlq(limit=limit)
    return {"count": len(items), "items": items}


@router.post("/dlq/replay")
async def notification_dlq_replay_endpoint(
    req: NotificationDLQReplayRequest,
    current_user: dict[str, object] = Depends(require_platform_admin()),
) -> dict[str, object]:
    """Re-enqueue one DLQ entry or a bounded batch and record an audit event."""
    actor_id = str(current_user.get("user_id") or "platform_admin")
    replayed = await get_notification_service().queue.replay_dlq(
        entry_id=req.entry_id,
        limit=req.limit,
    )
    await asyncio.to_thread(
        record_audit_event,
        event_type="notification_dlq_replay",
        actor_id=actor_id,
        decision="replayed",
        risk_level="low",
        details={
            "entry_id": req.entry_id,
            "limit": req.limit,
            "replayed": replayed,
            "tenant_id": str(current_user.get("tenant_id") or ""),
        },
    )
    return {"status": "ok", "replayed": replayed}
