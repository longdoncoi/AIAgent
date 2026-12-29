"""Slack Incoming Webhook adapter using Block Kit payloads."""

from __future__ import annotations

from urllib.parse import urlparse

import httpx

from src.agentic.notifications.channels.base import build_async_client, parse_retry_after
from src.agentic.notifications.formatting import Locale, build_slack_payload
from src.agentic.notifications.models import (
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
)
from src.agentic.notifications.security import mask_secret_url, validate_outbound_url


class SlackChannel:
    """Delivers formatted Block Kit notifications to a Slack Incoming Webhook."""

    name: NotificationChannelName = "slack"

    def __init__(
        self,
        *,
        webhook_url: str,
        min_severity: NotificationSeverity = "info",
        locale: Locale = "vi",
        timeout_seconds: float = 8.0,
        allowed_hosts: set[str] | None = None,
        allow_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        hosts = (
            allowed_hosts
            if allowed_hosts is not None
            else {"hooks.slack.com", "hooks.slack-gov.com"}
        )
        self._webhook_url = validate_outbound_url(
            webhook_url,
            allowed_hosts=None if allow_http and allowed_hosts is None else hosts,
            allow_http=allow_http,
            required_path_prefix=None if allow_http else "/services/",
        )
        self.min_severity = min_severity
        self._locale = locale
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = build_async_client(
                timeout_seconds=self._timeout_seconds,
                transport=self._transport,
            )
        return self._client

    def _mask(self, text: str) -> str:
        return mask_secret_url(text, (self._webhook_url,))

    async def send(self, event: NotificationEvent) -> ChannelDeliveryResult:
        payload = build_slack_payload(event, locale=self._locale)
        try:
            resp = await self._get_client().post(self._webhook_url, json=payload)
        except httpx.TimeoutException as exc:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                error_code="timeout",
                error_message=self._mask(str(exc) or "Slack webhook timeout"),
            )
        except httpx.HTTPError as exc:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                error_code="network_error",
                error_message=self._mask(str(exc) or "Slack webhook transport error"),
            )

        body = resp.text.strip()
        if resp.status_code == 200 and body.lower() == "ok":
            return ChannelDeliveryResult(outcome="sent", status_code=200)
        if resp.status_code == 429:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=429,
                retry_after_seconds=parse_retry_after(resp.headers.get("Retry-After")),
                error_code="rate_limited",
                error_message=self._mask(body[:200] or "Slack rate limit"),
            )
        if resp.status_code >= 500:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=resp.status_code,
                error_code=f"http_{resp.status_code}",
                error_message=self._mask(body[:200] or "Slack upstream error"),
            )
        return ChannelDeliveryResult(
            outcome="permanent_error",
            status_code=resp.status_code,
            error_code=f"http_{resp.status_code}",
            error_message=self._mask(body[:200] or "Slack rejected webhook payload"),
        )

    def status_snapshot(self) -> dict[str, object]:
        parsed = urlparse(self._webhook_url)
        return {
            "channel": self.name,
            "enabled": True,
            "min_severity": self.min_severity,
            "destination": f"{parsed.hostname}/services/***",
        }

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
