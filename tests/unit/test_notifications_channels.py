"""Unit tests for Slack, Telegram, Zalo Bot, and Zalo OA v3 webhook adapters."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.agentic.notifications.channels.slack import SlackChannel
from src.agentic.notifications.channels.telegram import TelegramChannel
from src.agentic.notifications.channels.zalo_bot import ZaloBotChannel
from src.agentic.notifications.channels.zalo_oa import ZaloOAChannel
from src.agentic.notifications.models import NotificationEvent


def _event(summary: str = "CPU > 90%") -> NotificationEvent:
    return NotificationEvent(
        event_type="prometheus_alert",
        severity="critical",
        status="firing",
        title="HighCPU",
        summary=summary,
        source="alertmanager",
    )


class _FakeAsyncRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        del ex
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        del script, numkeys
        if self.kv.get(key) == token:
            self.kv.pop(key, None)
            return 1
        return 0


@pytest.mark.asyncio
async def test_slack_channel_outcomes_and_secret_masking() -> None:
    calls: list[httpx.Request] = []
    responses = [
        httpx.Response(200, text="ok"),
        httpx.Response(429, text="rate_limited", headers={"Retry-After": "3"}),
        httpx.Response(503, text="upstream down"),
        httpx.Response(404, text="no_service https://hooks.slack.com/services/T1/B2/SECRET"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return responses.pop(0)

    channel = SlackChannel(
        webhook_url="https://hooks.slack.com/services/T1/B2/SECRET",
        transport=httpx.MockTransport(handler),
    )
    try:
        r1 = await channel.send(_event())
        assert r1.outcome == "sent"
        r2 = await channel.send(_event())
        assert r2.outcome == "retryable_error" and r2.retry_after_seconds == 3.0
        r3 = await channel.send(_event())
        assert r3.outcome == "retryable_error" and r3.status_code == 503
        r4 = await channel.send(_event())
        assert r4.outcome == "permanent_error" and "SECRET" not in r4.error_message
        assert "SECRET" not in str(channel.status_snapshot())
    finally:
        await channel.aclose()


@pytest.mark.asyncio
async def test_telegram_channel_html_preview_disabled_and_429_retry_after() -> None:
    seen_payloads: list[dict[str, Any]] = []
    queue = [
        httpx.Response(200, json={"ok": True, "result": {"message_id": 1}}),
        httpx.Response(
            429,
            json={"ok": False, "error_code": 429, "description": "Too many requests", "parameters": {"retry_after": 9}},
        ),
        httpx.Response(403, json={"ok": False, "error_code": 403, "description": "bot was kicked"}),
        httpx.Response(400, json={"ok": False, "error_code": 400, "description": "Bad Request: can't parse entities"}),
        httpx.Response(200, json={"ok": True, "result": {"message_id": 2}}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return queue.pop(0)

    channel = TelegramChannel(
        bot_token="123456:SECRET_TG_TOKEN",
        chat_id="-100999888777",
        message_thread_id=42,
        transport=httpx.MockTransport(handler),
    )
    try:
        r1 = await channel.send(_event())
        assert r1.outcome == "sent"
        assert seen_payloads[0]["parse_mode"] == "HTML"
        assert seen_payloads[0]["disable_web_page_preview"] is True
        assert seen_payloads[0]["message_thread_id"] == 42

        r2 = await channel.send(_event())
        assert r2.outcome == "retryable_error" and r2.retry_after_seconds == 9.0

        r3 = await channel.send(_event())
        assert r3.outcome == "permanent_error" and r3.error_code == "403"

        r4 = await channel.send(_event())
        assert r4.outcome == "sent"
        assert "parse_mode" not in seen_payloads[-1]
        assert "SECRET_TG_TOKEN" not in str(channel.status_snapshot())
    finally:
        await channel.aclose()


@pytest.mark.asyncio
async def test_zalo_bot_channel_outcomes() -> None:
    responses = [
        httpx.Response(200, json={"ok": True, "result": {"message_id": "m1"}}),
        httpx.Response(429, json={"ok": False, "error_code": 429}, headers={"Retry-After": "2"}),
        httpx.Response(401, json={"ok": False, "error_code": 401, "description": "invalid token SECRET_ZALO"}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    channel = ZaloBotChannel(
        bot_token="SECRET_ZALO",
        chat_id="zalo-group-1234",
        transport=httpx.MockTransport(handler),
    )
    try:
        assert (await channel.send(_event())).outcome == "sent"
        r2 = await channel.send(_event())
        assert r2.outcome == "retryable_error" and r2.retry_after_seconds == 2.0
        r3 = await channel.send(_event())
        assert r3.outcome == "permanent_error" and "SECRET_ZALO" not in r3.error_message
    finally:
        await channel.aclose()


@pytest.mark.asyncio
async def test_zalo_oa_v3_handles_http_200_error_refresh_and_permanent_codes() -> None:
    redis = _FakeAsyncRedis()
    send_attempts = 0
    refresh_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal send_attempts, refresh_calls
        if "oauth.zaloapp.com" in str(request.url):
            refresh_calls += 1
            assert request.headers["secret_key"] == "app-secret-xyz"
            return httpx.Response(
                200,
                json={"access_token": "new-access-tok", "refresh_token": "new-refresh-tok"},
            )
        send_attempts += 1
        token = request.headers.get("access_token")
        if send_attempts == 1:
            assert token == "old-access-tok"
            # Zalo OA returns HTTP 200 with error=-216 when access_token expired.
            return httpx.Response(200, json={"error": -216, "message": "Access token invalid"})
        if send_attempts == 2:
            assert token == "new-access-tok"
            return httpx.Response(200, json={"error": 0, "message": "Success"})
        return httpx.Response(200, json={"error": -213, "message": "User has not interacted"})

    channel = ZaloOAChannel(
        access_token="old-access-tok",
        refresh_token="old-refresh-tok",
        app_id="12345",
        app_secret="app-secret-xyz",
        recipient_id="uid-9876",
        redis_client_getter=lambda: redis,
        transport=httpx.MockTransport(handler),
    )
    try:
        r1 = await channel.send(_event())
        assert r1.outcome == "sent"
        assert refresh_calls == 1
        assert send_attempts == 2
        stored = json.loads(redis.kv["agentic:notifications:zalo_oa:tokens"])
        assert stored["access_token"] == "new-access-tok"
        assert stored["refresh_token"] == "new-refresh-tok"

        r2 = await channel.send(_event())
        assert r2.outcome == "permanent_error" and r2.error_code == "-213"
    finally:
        await channel.aclose()
