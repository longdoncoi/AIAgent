"""Slack, Telegram, and Zalo (Bot API / OA v3) webhook delivery adapters with SSRF validation."""

from __future__ import annotations

import logging
from typing import Protocol
from urllib.parse import urlparse

import httpx

from src.agentic.domain.config import NotificationConfig
from src.agentic.ports.observability import NotificationEvent

logger = logging.getLogger(__name__)

_SEVERITY_RANK = {"info": 1, "warning": 2, "critical": 3}


def severity_allowed(event_severity: str, min_severity: str) -> bool:
    return _SEVERITY_RANK.get(event_severity, 2) >= _SEVERITY_RANK.get(min_severity, 2)


def _require_https_host(url: str, *, allowed_hosts: set[str] | None = None) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or not host or parsed.username or parsed.password:
        raise ValueError(f"Notification URL must be HTTPS without credentials: {host!r}")
    if allowed_hosts is not None and host not in allowed_hosts:
        raise ValueError(f"Notification host {host!r} is not in allowlist.")
    return url.strip().rstrip("/")


class ChannelSender(Protocol):
    name: str
    @property
    def min_severity(self) -> str: ...

    async def send(self, event: NotificationEvent) -> None: ...


def _format_text(event: NotificationEvent, locale: str) -> str:
    prefix = {
        "info": "[INFO]",
        "warning": "[CẢNH BÁO]" if locale == "vi" else "[WARN]",
        "critical": "[NGHIÊM TRỌNG]" if locale == "vi" else "[CRITICAL]",
    }
    return f"{prefix[event.severity]} {event.title}\n{event.summary}\nSource: {event.source}"


class SlackChannel:
    name = "slack"

    def __init__(self, client: httpx.AsyncClient, config: NotificationConfig) -> None:
        self._client = client
        self._config = config
        self.min_severity = config.slack_min_severity

    async def send(self, event: NotificationEvent) -> None:
        url = self._config.slack_webhook_url
        if url is None:
            raise ValueError("Slack webhook URL not configured")
        allowed = {h.strip().lower() for h in self._config.slack_allowed_hosts if h.strip()}
        safe_url = _require_https_host(url.get_secret_value(), allowed_hosts=allowed or None)
        resp = await self._client.post(
            safe_url,
            json={"text": _format_text(event, self._config.locale)},
            timeout=self._config.http_timeout_seconds,
        )
        resp.raise_for_status()


class TelegramChannel:
    name = "telegram"

    def __init__(self, client: httpx.AsyncClient, config: NotificationConfig) -> None:
        self._client = client
        self._config = config
        self.min_severity = config.telegram_min_severity

    async def send(self, event: NotificationEvent) -> None:
        token = self._config.telegram_bot_token
        chat_id = self._config.telegram_chat_id
        if token is None or not chat_id:
            raise ValueError("Telegram bot token/chat_id not configured")
        base = _require_https_host(self._config.telegram_api_base_url)
        url = f"{base}/bot{token.get_secret_value()}/sendMessage"
        payload: dict[str, object] = {"chat_id": chat_id, "text": _format_text(event, self._config.locale)}
        if self._config.telegram_message_thread_id:
            payload["message_thread_id"] = self._config.telegram_message_thread_id
        resp = await self._client.post(
            url,
            json=payload,
            timeout=self._config.http_timeout_seconds,
        )
        resp.raise_for_status()


class ZaloChannel:
    """Supports both Zalo Bot API and Zalo Official Account (OA v3) with token refresh."""

    name = "zalo"

    def __init__(self, client: httpx.AsyncClient, config: NotificationConfig) -> None:
        self._client = client
        self._config = config
        self.min_severity = config.zalo_min_severity
        self._oa_access_token = (
            config.zalo_oa_access_token.get_secret_value() if config.zalo_oa_access_token else None
        )

    async def _refresh_oa_token(self) -> str | None:
        refresh = self._config.zalo_oa_refresh_token
        app_id = self._config.zalo_oa_app_id
        app_secret = self._config.zalo_oa_app_secret
        if not (refresh and app_id and app_secret):
            return None
        oauth_url = _require_https_host(self._config.zalo_oa_oauth_url)
        resp = await self._client.post(
            oauth_url,
            headers={"secret_key": app_secret.get_secret_value()},
            data={
                "refresh_token": refresh.get_secret_value(),
                "app_id": app_id,
                "grant_type": "refresh_token",
            },
            timeout=self._config.http_timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        new_token = str(data.get("access_token", "")).strip()
        if new_token:
            self._oa_access_token = new_token
            return new_token
        return None

    async def send(self, event: NotificationEvent) -> None:
        text = _format_text(event, self._config.locale)
        if self._config.zalo_mode == "bot":
            token = self._config.zalo_bot_token
            chat_id = self._config.zalo_chat_id
            if token is None or not chat_id:
                raise ValueError("Zalo bot token/chat_id not configured")
            base = _require_https_host(self._config.zalo_bot_api_base_url)
            url = f"{base}/bot{token.get_secret_value()}/sendMessage"
            resp = await self._client.post(
                url,
                json={"chat_id": chat_id, "text": text},
                timeout=self._config.http_timeout_seconds,
            )
            resp.raise_for_status()
            return
        recipient_id = self._config.zalo_oa_recipient_id
        if self._oa_access_token is None or not recipient_id:
            raise ValueError("Zalo OA access_token/recipient_id not configured")
        oa_base = _require_https_host(self._config.zalo_oa_api_base_url)
        resp = await self._client.post(
            f"{oa_base}/v3.0/oa/message/cs",
            headers={"access_token": self._oa_access_token},
            json={"recipient": {"user_id": recipient_id}, "message": {"text": text}},
            timeout=self._config.http_timeout_seconds,
        )
        if resp.status_code == 401:
            refreshed = await self._refresh_oa_token()
            if refreshed:
                resp = await self._client.post(
                    f"{oa_base}/v3.0/oa/message/cs",
                    headers={"access_token": refreshed},
                    json={"recipient": {"user_id": recipient_id}, "message": {"text": text}},
                    timeout=self._config.http_timeout_seconds,
                )
        resp.raise_for_status()
