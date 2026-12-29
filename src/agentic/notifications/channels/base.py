"""Shared protocol and HTTP helpers for outbound notification channels."""

from __future__ import annotations

from typing import Protocol

import httpx

from src.agentic.notifications.models import (
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
)


class NotificationChannel(Protocol):
    """Contract implemented by Slack, Telegram, and Zalo adapters."""

    name: NotificationChannelName
    min_severity: NotificationSeverity

    async def send(self, event: NotificationEvent) -> ChannelDeliveryResult: ...

    def status_snapshot(self) -> dict[str, object]: ...

    async def aclose(self) -> None: ...


def build_async_client(
    *,
    timeout_seconds: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create a hardened pooled httpx client with redirects disabled."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
        limits=httpx.Limits(
            max_connections=20,
            max_keepalive_connections=10,
            keepalive_expiry=30.0,
        ),
        transport=transport,
    )


def parse_retry_after(raw_header: str | None) -> float | None:
    """Parse a numeric ``Retry-After`` header value safely."""
    if not raw_header:
        return None
    try:
        value = float(raw_header.strip())
    except ValueError:
        return None
    return max(0.0, value)
