"""Typed models for outbound notification and alerting webhooks."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

NotificationSeverity = Literal["info", "warning", "critical"]
NotificationChannelName = Literal["slack", "telegram", "zalo"]
NotificationStatus = Literal["firing", "resolved", "event"]
DeliveryOutcome = Literal["sent", "retryable_error", "permanent_error"]

ALL_CHANNELS: tuple[NotificationChannelName, ...] = ("slack", "telegram", "zalo")
SEVERITY_RANK: dict[NotificationSeverity, int] = {
    "info": 1,
    "warning": 2,
    "critical": 3,
}


def severity_meets_threshold(
    severity: NotificationSeverity,
    min_severity: NotificationSeverity,
) -> bool:
    """Return True when ``severity`` is at or above ``min_severity``."""
    return SEVERITY_RANK[severity] >= SEVERITY_RANK[min_severity]


class NotificationEvent(BaseModel):
    """Canonical notification or alert payload fanned out across channels."""

    model_config = {"frozen": True}

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str = Field(min_length=1, max_length=64)
    severity: NotificationSeverity = "warning"
    status: NotificationStatus = "event"
    title: str = Field(min_length=1, max_length=240)
    summary: str = Field(min_length=1, max_length=2000)
    source: str = Field(default="agentic-platform", min_length=1, max_length=128)
    fingerprint: str = Field(default="", max_length=128)
    correlation_id: str | None = Field(default=None, max_length=128)
    tenant_id: str | None = Field(default=None, max_length=128)
    thread_id: str | None = Field(default=None, max_length=128)
    step_id: str | None = Field(default=None, max_length=128)
    action_url: str | None = Field(default=None, max_length=512)
    metadata: dict[str, str] = Field(default_factory=dict)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    target_channels: tuple[NotificationChannelName, ...] | None = None

    @model_validator(mode="after")
    def ensure_fingerprint(self) -> NotificationEvent:
        if not self.fingerprint:
            raw = "|".join(
                (
                    self.event_type,
                    self.severity,
                    self.source,
                    self.title,
                    self.tenant_id or "",
                    self.thread_id or "",
                    self.step_id or "",
                )
            )
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
            object.__setattr__(self, "fingerprint", digest)
        return self


class ChannelDeliveryResult(BaseModel):
    """Structured outcome from a single channel webhook invocation."""

    model_config = {"frozen": True}

    outcome: DeliveryOutcome
    status_code: int | None = None
    retry_after_seconds: float | None = Field(default=None, ge=0.0)
    error_code: str | None = None
    error_message: str = ""


class QueuedNotificationEnvelope(BaseModel):
    """Queue envelope preserving per-channel retry state to prevent duplicate fan-out."""

    event: NotificationEvent
    pending_channels: list[NotificationChannelName]
    attempts_by_channel: dict[str, int] = Field(default_factory=dict)
    last_error_by_channel: dict[str, str] = Field(default_factory=dict)
    enqueued_at: float
