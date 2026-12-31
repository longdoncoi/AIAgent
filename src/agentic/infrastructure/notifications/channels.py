"""Slack, Telegram, and Zalo (Bot API / OA v3) webhook delivery adapters."""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from src.agentic.domain.config import NotificationConfig
from src.agentic.ports.observability import NotificationEvent

logger = logging.getLogger(__name__)


class ChannelSender(Protocol):
    name: str

    async def send(self, event: NotificationEvent) -> None: ...


def _format_text(event: NotificationEvent, locale: str) -> str:
    prefix = {"info": "[INFO]", "warning": "[CẢNH BÁO]" if locale == "vi" else "[WARN]", "critical": "[NGHIÊM TRỌNG]" if locale == "vi" else "[CRITICAL]"}
    return f"{prefix[event.severity]} {event.title}\n{event.summary}\nSource: {event.source}"


class SlackChannel:
    name = "slack"

    def __init__(self, client: httpx.AsyncClient, config: NotificationConfig) -> None:
        self._client = client
        self._config = config

    async def send(self, event: NotificationEvent) -> None:
        url = self._config.slack_webhook_url
        if url is None:
            raise ValueError("Slack webhook URL not configured")
        resp = await self._client.post(
            url.get_secret_value(),
            json={"text": _format_text(event, self._config.locale)},
            timeout=self._config.http_timeout_seconds,
        )
        resp.raise_for_status()


class TelegramChannel:
    name = "telegram"

    def __init__(self, client: httpx.AsyncClient, config: NotificationConfig) -> None:
        self._client = client
        self._config = config

    async def send(self, event: NotificationEvent) -> None:
        token = self._config.telegram_bot_token
        chat_id = self._config.telegram_chat_id
        if token is None or not chat_id:
            raise ValueError("Telegram bot token/chat_id not configured")
        url = f"https://api.telegram.org/bot{token.get_secret_value()}/sendMessage"
        resp = await self._client.post(
            url,
            json={"chat_id": chat_id, "text": _format_text(event, self._config.locale)},
            timeout=self._config.http_timeout_seconds,
        )
        resp.raise_for_status()


class ZaloChannel:
    """Supports both Zalo Bot API and Zalo Official Account (OA v3)."""

    name = "zalo"

    def __init__(self, client: httpx.AsyncClient, config: NotificationConfig) -> None:
        self._client = client
        self._config = config

    async def send(self, event: NotificationEvent) -> None:
        text = _format_text(event, self._config.locale)
        if self._config.zalo_mode == "bot":
            token = self._config.zalo_bot_token
            chat_id = self._config.zalo_chat_id
            if token is None or not chat_id:
                raise ValueError("Zalo bot token/chat_id not configured")
            url = f"https://bot-api.zaloplatforms.com/bot{token.get_secret_value()}/sendMessage"
            resp = await self._client.post(
                url,
                json={"chat_id": chat_id, "text": text},
                timeout=self._config.http_timeout_seconds,
            )
            resp.raise_for_status()
            return
        access_token = self._config.zalo_oa_access_token
        recipient_id = self._config.zalo_oa_recipient_id
        if access_token is None or not recipient_id:
            raise ValueError("Zalo OA access_token/recipient_id not configured")
        resp = await self._client.post(
            "https://openapi.zalo.me/v3.0/oa/message/cs",
            headers={"access_token": access_token.get_secret_value()},
            json={"recipient": {"user_id": recipient_id}, "message": {"text": text}},
            timeout=self._config.http_timeout_seconds,
        )
        resp.raise_for_status()
