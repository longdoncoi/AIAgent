"""Telegram Bot API adapter with HTML formatting and UTF-16 chunking."""

from __future__ import annotations

from typing import Any

import httpx

from src.agentic.notifications.channels.base import build_async_client, parse_retry_after
from src.agentic.notifications.formatting import (
    Locale,
    build_plain_text_message,
    build_telegram_messages,
    split_utf16_chunks,
)
from src.agentic.notifications.models import (
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
)
from src.agentic.notifications.security import mask_secret_url, validate_outbound_url


class TelegramChannel:
    """Delivers notifications via Telegram Bot API ``sendMessage``."""

    name: NotificationChannelName = "telegram"

    def __init__(
        self,
        *,
        bot_token: str,
        chat_id: str,
        message_thread_id: int | None = None,
        api_base_url: str = "https://api.telegram.org",
        min_severity: NotificationSeverity = "warning",
        locale: Locale = "vi",
        timeout_seconds: float = 8.0,
        allow_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        token = bot_token.strip()
        clean_chat = chat_id.strip()
        if not token or not clean_chat:
            raise ValueError("Telegram bot_token and chat_id are required.")
        self._bot_token = token
        self._chat_id = clean_chat
        self._message_thread_id = message_thread_id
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

    async def _post_chunk(
        self,
        text: str,
        parse_mode: str | None,
    ) -> ChannelDeliveryResult:
        payload: dict[str, Any] = {
            "chat_id": self._chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if self._message_thread_id is not None:
            payload["message_thread_id"] = self._message_thread_id
        try:
            resp = await self._get_client().post(self._endpoint, json=payload)
        except httpx.TimeoutException as exc:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                error_code="timeout",
                error_message=self._mask(str(exc) or "Telegram API timeout"),
            )
        except httpx.HTTPError as exc:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                error_code="network_error",
                error_message=self._mask(str(exc) or "Telegram transport error"),
            )

        data: dict[str, Any] = {}
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            data = {}

        if resp.status_code == 200 and data.get("ok") is True:
            return ChannelDeliveryResult(outcome="sent", status_code=200)

        description = self._mask(str(data.get("description") or resp.text)[:240])
        error_code = str(data.get("error_code") or resp.status_code)
        if resp.status_code == 429 or data.get("error_code") == 429:
            params = data.get("parameters")
            retry_after = (
                float(params["retry_after"])
                if isinstance(params, dict) and isinstance(params.get("retry_after"), (int, float))
                else parse_retry_after(resp.headers.get("Retry-After"))
            )
            return ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=429,
                retry_after_seconds=retry_after,
                error_code="rate_limited",
                error_message=description or "Telegram rate limited",
            )
        if resp.status_code >= 500:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=resp.status_code,
                error_code=f"http_{resp.status_code}",
                error_message=description or "Telegram upstream error",
            )
        return ChannelDeliveryResult(
            outcome="permanent_error",
            status_code=resp.status_code,
            error_code=error_code,
            error_message=description or "Telegram rejected message",
        )

    async def send(self, event: NotificationEvent) -> ChannelDeliveryResult:
        chunks, parse_mode = build_telegram_messages(event, locale=self._locale)
        last_result = ChannelDeliveryResult(outcome="sent", status_code=200)
        for chunk in chunks:
            res = await self._post_chunk(chunk, parse_mode)
            if (
                res.outcome == "permanent_error"
                and parse_mode == "HTML"
                and res.status_code == 400
                and "parse entities" in res.error_message.lower()
            ):
                plain_chunks = split_utf16_chunks(
                    build_plain_text_message(event, locale=self._locale)
                )
                for plain in plain_chunks:
                    res = await self._post_chunk(plain, None)
                    if res.outcome != "sent":
                        return res
                return res
            if res.outcome != "sent":
                return res
            last_result = res
        return last_result

    def status_snapshot(self) -> dict[str, object]:
        suffix = self._chat_id[-4:] if len(self._chat_id) > 4 else "****"
        return {
            "channel": self.name,
            "enabled": True,
            "min_severity": self.min_severity,
            "destination": f"chat:***{suffix}",
        }

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
