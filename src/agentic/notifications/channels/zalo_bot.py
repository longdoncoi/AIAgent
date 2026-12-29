"""Zalo Platform Bot API adapter."""

from __future__ import annotations

from typing import Any

import httpx

from src.agentic.notifications.channels.base import build_async_client, parse_retry_after
from src.agentic.notifications.formatting import Locale, build_zalo_messages
from src.agentic.notifications.models import (
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
)
from src.agentic.notifications.security import mask_secret_url, validate_outbound_url


class ZaloBotChannel:
    """Delivers plain-text notifications via Zalo Platform Bot API."""

    name: NotificationChannelName = "zalo"

    def __init__(
        self,
        *,
        bot_token: str,
        chat_id: str,
        api_base_url: str = "https://bot-api.zaloplatforms.com",
        min_severity: NotificationSeverity = "critical",
        locale: Locale = "vi",
        timeout_seconds: float = 8.0,
        allow_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        token = bot_token.strip()
        clean_chat = chat_id.strip()
        if not token or not clean_chat:
            raise ValueError("Zalo bot_token and chat_id are required.")
        self._bot_token = token
        self._chat_id = clean_chat
        self._api_base_url = validate_outbound_url(
            api_base_url,
            allow_http=allow_http,
        ).rstrip("/")
        self._endpoint = f"{self._api_base_url}/bot{self._bot_token}/sendMessage"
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
        return mask_secret_url(text, (self._bot_token,))

    async def send(self, event: NotificationEvent) -> ChannelDeliveryResult:
        chunks = build_zalo_messages(event, locale=self._locale, max_chars=2000)
        last_result = ChannelDeliveryResult(outcome="sent", status_code=200)
        for chunk in chunks:
            try:
                resp = await self._get_client().post(
                    self._endpoint,
                    json={"chat_id": self._chat_id, "text": chunk},
                )
            except httpx.TimeoutException as exc:
                return ChannelDeliveryResult(
                    outcome="retryable_error",
                    error_code="timeout",
                    error_message=self._mask(str(exc) or "Zalo Bot API timeout"),
                )
            except httpx.HTTPError as exc:
                return ChannelDeliveryResult(
                    outcome="retryable_error",
                    error_code="network_error",
                    error_message=self._mask(str(exc) or "Zalo Bot transport error"),
                )

            data: dict[str, Any] = {}
            try:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    data = parsed
            except ValueError:
                data = {}

            if resp.status_code == 200 and data.get("ok", True) is not False and data.get("error", 0) in (0, None):
                last_result = ChannelDeliveryResult(outcome="sent", status_code=200)
                continue

            error_code = str(data.get("error_code") or data.get("error") or resp.status_code)
            description = self._mask(
                str(data.get("description") or data.get("message") or resp.text)[:240]
            )
            if resp.status_code == 429 or data.get("error_code") == 429:
                return ChannelDeliveryResult(
                    outcome="retryable_error",
                    status_code=429,
                    retry_after_seconds=parse_retry_after(resp.headers.get("Retry-After")),
                    error_code="rate_limited",
                    error_message=description or "Zalo Bot rate limited",
                )
            if resp.status_code >= 500:
                return ChannelDeliveryResult(
                    outcome="retryable_error",
                    status_code=resp.status_code,
                    error_code=f"http_{resp.status_code}",
                    error_message=description or "Zalo Bot upstream error",
                )
            return ChannelDeliveryResult(
                outcome="permanent_error",
                status_code=resp.status_code,
                error_code=error_code,
                error_message=description or "Zalo Bot rejected message",
            )
        return last_result

    def status_snapshot(self) -> dict[str, object]:
        suffix = self._chat_id[-4:] if len(self._chat_id) > 4 else "****"
        return {
            "channel": self.name,
            "enabled": True,
            "mode": "bot",
            "min_severity": self.min_severity,
            "destination": f"chat:***{suffix}",
        }

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
