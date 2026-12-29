"""Tests for Alertmanager webhook bridge, admin notification routes, strict config, and hooks."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.agentic.api.main import app
from src.agentic.core import config as config_mod
from src.agentic.core.config import Settings
from src.agentic.core.providers import emit_registered_notification, register_notification_emitter
from src.agentic.notifications.models import ChannelDeliveryResult
from src.agentic.notifications.service import NotificationService, reset_notification_service


def _prod_base_kwargs() -> dict[str, Any]:
    return {
        "environment": "production",
        "service_role": "api",
        "require_authentication": True,
        "allowed_origins": ["https://app.agentic.example.com"],
        "jwt_jwks_url": "https://auth.agentic.example.com/.well-known/jwks.json",
        "jwt_algorithm": "RS256",
        "jwt_allowed_algorithms": ["RS256"],
        "s2s_internal_token": "s2s-prod-strong-token-9876543210",
        "checkpoint_hmac_secret": "chkpt-prod-strong-secret-1234567890",
        "approval_private_key": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "litellm_api_key": "sk-real-prod-gateway-key",
        "postgres_uri": "postgresql://app:realpass@postgres-svc:5432/agentic_db",
        "use_postgres_checkpoint": True,
        "redis_url": "redis://redis-cache:6379/0",
        "redis_state_url": "redis://redis-state:6379/0",
        "trusted_proxies": ["10.96.0.0/12"],
        "otel_exporter_otlp_endpoint": "http://otel-collector-svc:4317",
    }


def test_strict_config_validates_notification_inviolables() -> None:
    base = _prod_base_kwargs()

    # Valid disabled baseline.
    Settings(**base)

    # Alertmanager enabled with short token must fail closed.
    with pytest.raises(ValueError, match="alertmanager_webhook_token"):
        Settings(**base, alertmanager_webhook_enabled=True, alertmanager_webhook_token=SecretStr("short"))

    # Valid Alertmanager + Slack + Telegram + Zalo Bot config passes.
    Settings(
        **base,
        alertmanager_webhook_enabled=True,
        alertmanager_webhook_token=SecretStr("a" * 32),
        notifications_enabled=True,
        notification_public_app_url="https://app.agentic.example.com",
        slack_notifications_enabled=True,
        slack_webhook_url=SecretStr("https://hooks.slack.com/services/T1/B2/C3"),
        telegram_notifications_enabled=True,
        telegram_bot_token=SecretStr("123456:ABC"),
        telegram_chat_id="-100123456",
        zalo_notifications_enabled=True,
        zalo_mode="bot",
        zalo_bot_token=SecretStr("zalo-tok"),
        zalo_chat_id="zalo-chat",
    )

    # Unallowlisted Slack host fails closed.
    with pytest.raises(ValueError, match="not allowlisted"):
        Settings(
            **base,
            notifications_enabled=True,
            slack_notifications_enabled=True,
            slack_webhook_url=SecretStr("https://evil.example.com/services/T1/B2/C3"),
        )

    # Missing Slack webhook URL fails closed.
    with pytest.raises(ValueError, match="slack_webhook_url"):
        Settings(**base, notifications_enabled=True, slack_notifications_enabled=True)

    # Bad Slack path prefix fails closed.
    with pytest.raises(ValueError, match="path must start"):
        Settings(
            **base,
            notifications_enabled=True,
            slack_notifications_enabled=True,
            slack_webhook_url=SecretStr("https://hooks.slack.com/api/chat.postMessage"),
        )

    # Private IP or localhost rejected.
    with pytest.raises(ValueError, match="loopback"):
        Settings(
            **base,
            notifications_enabled=True,
            notification_public_app_url="https://localhost/app",
        )
    with pytest.raises(ValueError, match="private"):
        Settings(
            **base,
            notifications_enabled=True,
            telegram_notifications_enabled=True,
            telegram_bot_token=SecretStr("123:ABC"),
            telegram_chat_id="-100",
            telegram_api_base_url="https://10.0.0.10",
        )

    # Missing Telegram / Zalo Bot / Zalo OA credentials fail closed.
    with pytest.raises(ValueError, match="telegram_bot_token"):
        Settings(**base, notifications_enabled=True, telegram_notifications_enabled=True)
    with pytest.raises(ValueError, match="zalo_bot_token"):
        Settings(**base, notifications_enabled=True, zalo_notifications_enabled=True, zalo_mode="bot")
    with pytest.raises(ValueError, match="Zalo OA v3"):
        Settings(**base, notifications_enabled=True, zalo_notifications_enabled=True, zalo_mode="oa_v3")

    # Valid Zalo OA v3 passes.
    Settings(
        **base,
        notifications_enabled=True,
        zalo_notifications_enabled=True,
        zalo_mode="oa_v3",
        zalo_oa_access_token=SecretStr("acc"),
        zalo_oa_refresh_token=SecretStr("ref"),
        zalo_oa_app_id="app1",
        zalo_oa_app_secret=SecretStr("sec"),
        zalo_oa_recipient_id="uid1",
    )


def test_alertmanager_webhook_and_admin_notification_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_notification_service()
    test_settings = Settings(
        environment="test",
        enable_test_auth_tokens=True,
        notifications_enabled=True,
        alertmanager_webhook_enabled=True,
        alertmanager_webhook_token=SecretStr("super-secret-alertmanager-token-12345"),
    )
    service = NotificationService(settings=test_settings, channels={})

    class _FakeSlack:
        name = "slack"
        min_severity = "info"

        async def send(self, event: Any) -> ChannelDeliveryResult:
            del event
            return ChannelDeliveryResult(outcome="sent", status_code=200)

        def status_snapshot(self) -> dict[str, object]:
            return {
                "channel": "slack",
                "enabled": True,
                "min_severity": "info",
                "destination": "hooks.slack.com/services/***",
            }

        async def aclose(self) -> None:
            return None

    service._channels["slack"] = _FakeSlack()  # type: ignore[assignment]

    monkeypatch.setattr(config_mod, "get_settings", lambda: test_settings)
    monkeypatch.setattr("src.agentic.api.routes.webhooks.get_settings", lambda: test_settings)
    monkeypatch.setattr(
        "src.agentic.api.routes.webhooks.get_notification_service", lambda: service
    )
    monkeypatch.setattr(
        "src.agentic.api.routes.notifications.get_notification_service", lambda: service
    )
    monkeypatch.setattr(
        "src.agentic.api.routes.notifications.record_audit_event", lambda **kwargs: "audit-1"
    )

    client = TestClient(app)

    # 1. Missing/invalid bearer token rejected with 401.
    payload = {
        "groupKey": "g1",
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {"alertname": "HighAPIErrorRate", "severity": "critical", "tier": "l1-interface"},
                "annotations": {"summary": "API errors high", "description": "SLO breached"},
                "fingerprint": "fp-1",
            }
        ],
    }
    assert client.post("/api/v1/webhooks/alertmanager", json=payload).status_code == 401
    assert (
        client.post(
            "/api/v1/webhooks/alertmanager",
            json=payload,
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )

    # 2. Valid webhook accepted (202); duplicate suppressed; storm grouped.
    ok_headers = {"Authorization": "Bearer super-secret-alertmanager-token-12345"}
    r_ok = client.post("/api/v1/webhooks/alertmanager", json=payload, headers=ok_headers)
    assert r_ok.status_code == 202
    assert r_ok.json()["queued"] == 1

    r_dup = client.post("/api/v1/webhooks/alertmanager", json=payload, headers=ok_headers)
    assert r_dup.status_code == 202
    assert r_dup.json()["deduplicated"] == 1

    storm_payload = {
        "groupKey": "storm-1",
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {"alertname": "PodCrash", "severity": "warning"},
                "annotations": {"summary": f"Pod {i} down"},
            }
            for i in range(8)
        ],
    }
    r_storm = client.post("/api/v1/webhooks/alertmanager", json=storm_payload, headers=ok_headers)
    assert r_storm.status_code == 202
    assert r_storm.json()["queued"] == 1

    # 3. Disabled webhook returns 404.
    disabled_settings = test_settings.model_copy(update={"alertmanager_webhook_enabled": False})
    monkeypatch.setattr("src.agentic.api.routes.webhooks.get_settings", lambda: disabled_settings)
    assert client.post("/api/v1/webhooks/alertmanager", json=payload, headers=ok_headers).status_code == 404

    # 4. Admin endpoints expose redacted status, direct test, and audited DLQ replay.
    admin_headers = {"Authorization": "Bearer admin_token"}
    r_status = client.get("/api/v1/admin/notifications/status", headers=admin_headers)
    assert r_status.status_code == 200
    assert r_status.json()["channels"]["slack"]["destination"] == "hooks.slack.com/services/***"

    r_test = client.post(
        "/api/v1/admin/notifications/test",
        json={"channel": "slack", "message": "Ping"},
        headers=admin_headers,
    )
    assert r_test.status_code == 200
    assert r_test.json()["outcome"] == "sent"

    assert client.get("/api/v1/admin/notifications/dlq", headers=admin_headers).status_code == 200
    r_replay = client.post(
        "/api/v1/admin/notifications/dlq/replay",
        json={"limit": 10},
        headers=admin_headers,
    )
    assert r_replay.status_code == 200 and r_replay.json()["replayed"] == 0


@pytest.mark.asyncio
async def test_emit_registered_notification_hook() -> None:
    seen: list[dict[str, Any]] = []

    async def fake_emitter(**kwargs: Any) -> bool:
        seen.append(kwargs)
        return True

    register_notification_emitter(fake_emitter)
    try:
        assert await emit_registered_notification(event_type="hitl_pending", title="Need review", summary="Step s1") is True
        assert seen[0]["event_type"] == "hitl_pending"
    finally:
        from src.agentic.api.main import _emit_registered_notification

        register_notification_emitter(_emit_registered_notification)


@pytest.mark.asyncio
async def test_notification_service_builds_all_channels_and_emits() -> None:
    from src.agentic.notifications.service import NotificationService

    bot_settings = Settings(
        environment="test",
        notifications_enabled=True,
        notifications_consumer_enabled=True,
        slack_notifications_enabled=True,
        slack_webhook_url=SecretStr("https://hooks.slack.com/services/T1/B2/C3"),
        telegram_notifications_enabled=True,
        telegram_bot_token=SecretStr("123:TG"),
        telegram_chat_id="-1001234",
        zalo_notifications_enabled=True,
        zalo_mode="bot",
        zalo_bot_token=SecretStr("zbot-tok"),
        zalo_chat_id="zchat-1",
    )
    svc = NotificationService(settings=bot_settings)
    try:
        assert set(svc._channels) == {"slack", "telegram", "zalo"}
        assert svc.enabled is True
        assert await svc.emit(event_type="test_evt", title="Hello", summary="World") is True
        snap = await svc.status_snapshot()
        assert snap["queue_depth"] == 1
        assert snap["channels"]["slack"]["enabled"] is True
        assert "C3" not in str(snap)
        assert "TG" not in str(snap)
        assert "zbot-tok" not in str(snap)
    finally:
        await svc.aclose()

    oa_settings = Settings(
        environment="test",
        notifications_enabled=True,
        zalo_notifications_enabled=True,
        zalo_mode="oa_v3",
        zalo_oa_access_token=SecretStr("oa-acc"),
        zalo_oa_refresh_token=SecretStr("oa-ref"),
        zalo_oa_app_id="oa-app",
        zalo_oa_app_secret=SecretStr("oa-sec"),
        zalo_oa_recipient_id="oa-user-1234",
    )
    oa_svc = NotificationService(settings=oa_settings)
    try:
        assert "zalo" in oa_svc._channels
        missing_res = await oa_svc.send_direct_test("slack")
        assert missing_res.error_code == "channel_not_configured"
    finally:
        await oa_svc.aclose()

    disabled_svc = NotificationService(settings=Settings(environment="test", notifications_enabled=False))
    assert await disabled_svc.emit(event_type="x", title="t", summary="s") is False
    await disabled_svc.aclose()
