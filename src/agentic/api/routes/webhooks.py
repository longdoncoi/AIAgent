"""Internal-only Alertmanager webhook bridge routing alerts into the notification queue."""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, status
from pydantic import BaseModel, Field

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.context import get_request_id
from src.agentic.notifications.models import (
    NotificationEvent,
    NotificationSeverity,
)
from src.agentic.notifications.security import verify_alertmanager_bearer
from src.agentic.notifications.service import get_notification_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/webhooks", tags=["Webhooks"])

_STORM_GROUP_THRESHOLD = 5


class AlertmanagerAlert(BaseModel):
    """Subset of Alertmanager v4 webhook alert object."""

    status: Literal["firing", "resolved"] = "firing"
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)
    startsAt: str | None = None
    endsAt: str | None = None
    generatorURL: str | None = None
    fingerprint: str | None = None


class AlertmanagerWebhookPayload(BaseModel):
    """Alertmanager webhook v4 payload with bounded alert count."""

    version: str = "4"
    groupKey: str = ""
    status: Literal["firing", "resolved"] = "firing"
    receiver: str = ""
    groupLabels: dict[str, str] = Field(default_factory=dict)
    commonLabels: dict[str, str] = Field(default_factory=dict)
    commonAnnotations: dict[str, str] = Field(default_factory=dict)
    externalURL: str | None = None
    alerts: list[AlertmanagerAlert] = Field(default_factory=list, max_length=100)


def _normalize_severity(raw: str | None) -> NotificationSeverity:
    label = (raw or "warning").strip().lower()
    if label in {"critical", "page", "fatal", "sev1"}:
        return "critical"
    if label in {"info", "informational", "low", "debug"}:
        return "info"
    return "warning"


def _parse_iso_dt(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    candidate = raw.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(candidate)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return datetime.now(UTC)


def _build_events(payload: AlertmanagerWebhookPayload) -> list[NotificationEvent]:
    req_id = get_request_id()
    if len(payload.alerts) > _STORM_GROUP_THRESHOLD:
        grouped: dict[tuple[str, str], list[AlertmanagerAlert]] = {}
        for alert in payload.alerts:
            name = (
                alert.labels.get("alertname")
                or payload.groupLabels.get("alertname")
                or "AlertGroup"
            )
            grouped.setdefault((alert.status, name), []).append(alert)
        events: list[NotificationEvent] = []
        for (alert_status, name), items in grouped.items():
            severities = [_normalize_severity(a.labels.get("severity")) for a in items]
            sev: NotificationSeverity = (
                "critical"
                if "critical" in severities
                else "warning"
                if "warning" in severities
                else "info"
            )
            sample_desc = (
                items[0].annotations.get("summary")
                or items[0].annotations.get("description")
                or f"{len(items)} alerts grouped"
            )
            group_fp = hashlib.sha256(
                f"{payload.groupKey}|{alert_status}|{name}".encode()
            ).hexdigest()[:24]
            events.append(
                NotificationEvent(
                    event_type="prometheus_alert",
                    severity=sev,
                    status="resolved" if alert_status == "resolved" else "firing",
                    title=f"{name} ({len(items)} alerts)",
                    summary=f"Nhóm {len(items)} cảnh báo cùng loại: {sample_desc}",
                    source="alertmanager",
                    fingerprint=group_fp,
                    correlation_id=req_id,
                    metadata={
                        "alertname": name,
                        "group_size": str(len(items)),
                        "tier": payload.commonLabels.get("tier", "unknown"),
                    },
                )
            )
        return events

    events = []
    for alert in payload.alerts:
        alert_name = (
            alert.labels.get("alertname")
            or payload.commonLabels.get("alertname")
            or "PrometheusAlert"
        )
        severity = _normalize_severity(
            alert.labels.get("severity") or payload.commonLabels.get("severity")
        )
        summary = (
            alert.annotations.get("description")
            or alert.annotations.get("summary")
            or payload.commonAnnotations.get("description")
            or payload.commonAnnotations.get("summary")
            or alert_name
        )
        fp = (alert.fingerprint or "").strip()[:128] or hashlib.sha256(
            f"{alert_name}|{alert.labels.get('tier', '')}|{payload.groupKey}".encode()
        ).hexdigest()[:24]
        metadata = {
            "alertname": alert_name,
            "tier": alert.labels.get("tier") or payload.commonLabels.get("tier", "unknown"),
        }
        if alert.labels.get("namespace"):
            metadata["namespace"] = alert.labels["namespace"]
        if alert.labels.get("instance"):
            metadata["instance"] = alert.labels["instance"]
        timestamp_raw = alert.endsAt if alert.status == "resolved" else alert.startsAt
        events.append(
            NotificationEvent(
                event_type="prometheus_alert",
                severity=severity,
                status="resolved" if alert.status == "resolved" else "firing",
                title=alert.annotations.get("summary") or alert_name,
                summary=summary,
                source="alertmanager",
                fingerprint=fp,
                correlation_id=req_id,
                metadata=metadata,
                occurred_at=_parse_iso_dt(timestamp_raw),
            )
        )
    return events


@router.post("/alertmanager", status_code=status.HTTP_202_ACCEPTED)
async def alertmanager_webhook_endpoint(
    payload: AlertmanagerWebhookPayload,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Receive internal Alertmanager notifications and enqueue them for fan-out."""
    settings = get_settings()
    if not settings.alertmanager_webhook_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Alertmanager webhook bridge is disabled.",
        )
    expected = (
        settings.alertmanager_webhook_token.get_secret_value()
        if settings.alertmanager_webhook_token is not None
        else ""
    )
    if not expected.strip():
        if is_strict_env(settings):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Alertmanager webhook token is not configured.",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Alertmanager webhook authentication is not configured.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not verify_alertmanager_bearer(authorization, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Alertmanager webhook bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    service = get_notification_service()
    queued = 0
    deduplicated = 0
    failed = 0
    for event in _build_events(payload):
        outcome = await service.enqueue_event(event)
        if outcome == "queued":
            queued += 1
        elif outcome == "deduplicated":
            deduplicated += 1
        elif outcome == "error":
            failed += 1
    logger.info(
        "Processed Alertmanager webhook (alerts=%d queued=%d deduplicated=%d failed=%d)",
        len(payload.alerts),
        queued,
        deduplicated,
        failed,
    )
    return {
        "status": "accepted",
        "queued": queued,
        "deduplicated": deduplicated,
        "failed": failed,
    }
