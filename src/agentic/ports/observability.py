"""Ports for outbound notifications and optional evaluation feedback export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

Severity = Literal["info", "warning", "critical"]


@dataclass(frozen=True)
class NotificationEvent:
    """Normalized outbound operational/security notification."""

    event_type: str
    severity: Severity
    title: str
    summary: str
    source: str
    dedup_key: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


class NotificationEmitterProtocol(Protocol):
    """Durable async notifier dispatching to Slack/Telegram/Zalo via Redis Streams."""

    async def emit(self, event: NotificationEvent) -> bool: ...

    async def aclose(self) -> None: ...


class EvalFeedbackProtocol(Protocol):
    """Optional dataset sync and evaluation feedback exporter (e.g., LangSmith)."""

    def log_feedback(self, *, run_id: str, key: str, score: float, comment: str = "") -> bool: ...

    def sync_dataset(self, *, name: str, examples: list[dict[str, object]]) -> str | None: ...
