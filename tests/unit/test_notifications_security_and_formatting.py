"""Unit tests for notification URL security, secret masking, PII redaction, and formatting."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.agentic.notifications.formatting import (
    build_slack_payload,
    build_telegram_messages,
    build_zalo_messages,
    escape_slack_mrkdwn,
    split_text_chunks,
    split_utf16_chunks,
    utf16_len,
)
from src.agentic.notifications.models import NotificationEvent
from src.agentic.notifications.security import (
    mask_secret_url,
    sanitize_notification_event,
    validate_outbound_url,
    verify_alertmanager_bearer,
)


def test_validate_outbound_url_blocks_ssrf_and_insecure_schemes() -> None:
    ok = validate_outbound_url(
        "https://hooks.slack.com/services/T01/B02/XYZ123",
        allowed_hosts={"hooks.slack.com"},
        required_path_prefix="/services/",
    )
    assert ok.startswith("https://hooks.slack.com/services/")

    for bad in (
        "",
        "http://hooks.slack.com/services/T/B/X",
        "https://user:pass@hooks.slack.com/services/T/B/X",
        "https://hooks.slack.com/services/T/B/X#frag",
        "https://localhost/services/T/B/X",
        "https://127.0.0.1/services/T/B/X",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/services/T/B/X",
        "https://evil.example.com/services/T/B/X",
        "https://hooks.slack.com/api/chat.postMessage",
        "https://hooks.slack.com/services/a\nb",
    ):
        with pytest.raises(ValueError):
            validate_outbound_url(
                bad,
                allowed_hosts={"hooks.slack.com"},
                required_path_prefix="/services/",
            )

    assert validate_outbound_url("http://127.0.0.1:8080/hook", allow_http=True) == "http://127.0.0.1:8080/hook"


def test_mask_secret_url_and_verify_bearer() -> None:
    raw = (
        "POST https://hooks.slack.com/services/T123/B456/SECRET999 "
        "https://api.telegram.org/bot123456:ABC-DEF/sendMessage "
        "token=my-secret-val postgresql://admin:pw@db/app"
    )
    masked = mask_secret_url(raw, ("my-secret-val", "123456:ABC-DEF"))
    assert "SECRET999" not in masked
    assert "123456:ABC-DEF" not in masked
    assert "my-secret-val" not in masked
    assert ":pw@" not in masked
    assert "/services/***" in masked
    assert "/bot***/" in masked

    assert verify_alertmanager_bearer("Bearer abcdef", "abcdef") is True
    assert verify_alertmanager_bearer("bearer abcdef", "abcdef") is True
    assert verify_alertmanager_bearer("Bearer wrong", "abcdef") is False
    assert verify_alertmanager_bearer("Basic abcdef", "abcdef") is False
    assert verify_alertmanager_bearer(None, "abcdef") is False
    assert verify_alertmanager_bearer("Bearer abcdef", "") is False


def test_sanitize_notification_event_redacts_pii_and_pins_action_origin() -> None:
    ev = NotificationEvent(
        event_type="hitl_pending",
        severity="warning",
        status="event",
        title="Contact user@example.com or 0901234567",
        summary="Key sk-abcdefghijklmnop1234 leaked",
        action_url="https://evil.example.com/phish",
        metadata={f"k{i}": "email a@b.co" for i in range(20)},
    )
    clean = sanitize_notification_event(
        ev,
        public_app_url="https://app.agentic.example.com",
        strict=True,
    )
    assert "user@example.com" not in clean.title
    assert "0901234567" not in clean.title
    assert "sk-abcdefghijklmnop1234" not in clean.summary
    assert clean.action_url is None
    assert len(clean.metadata) == 16
    assert all("a@b.co" not in v for v in clean.metadata.values())

    allowed_ev = ev.model_copy(update={"action_url": "https://app.agentic.example.com/approvals/t1"})
    clean_allowed = sanitize_notification_event(
        allowed_ev,
        public_app_url="https://app.agentic.example.com",
        strict=True,
    )
    assert clean_allowed.action_url == "https://app.agentic.example.com/approvals/t1"


def test_slack_telegram_and_zalo_formatting_and_chunking() -> None:
    assert escape_slack_mrkdwn("<!channel> & <@U1>") == "&lt;!channel&gt; &amp; &lt;@U1&gt;"

    ev = NotificationEvent(
        event_type="prometheus_alert",
        severity="critical",
        status="firing",
        title="HighAPIErrorRate <alert>",
        summary="Lỗi <!channel> & <b>tag</b>",
        source="alertmanager",
        tenant_id="acme",
        thread_id="t-1",
        step_id="s-1",
        correlation_id="req-9",
        action_url="https://app.agentic.example.com/approvals/t-1",
        metadata={"tier": "l1-interface"},
        occurred_at=datetime(2026, 12, 29, 14, 0, tzinfo=UTC),
    )

    slack = build_slack_payload(ev, locale="vi")
    assert "blocks" in slack and len(slack["blocks"]) <= 50
    assert "<!channel>" not in slack["text"]
    assert "&lt;!channel&gt;" in slack["blocks"][1]["text"]["text"]

    tg_chunks, parse_mode = build_telegram_messages(ev, locale="vi")
    assert parse_mode == "HTML"
    assert len(tg_chunks) == 1
    assert "&lt;b&gt;tag&lt;/b&gt;" in tg_chunks[0]
    assert "2026-12-29 21:00:00 UTC+7" in tg_chunks[0]

    # Long message with emojis (2 UTF-16 code units each) must fall back to plain chunks
    long_ev = ev.model_copy(update={"summary": "🔥 Cảnh báo dài " * 400})
    long_tg_chunks, long_mode = build_telegram_messages(long_ev, locale="en", max_units=4096)
    assert long_mode is None
    assert len(long_tg_chunks) >= 2
    assert all(utf16_len(chunk) <= 4096 for chunk in long_tg_chunks)

    zalo_chunks = build_zalo_messages(long_ev, locale="vi", max_chars=2000)
    assert len(zalo_chunks) >= 2
    assert all(len(c) <= 2000 for c in zalo_chunks)
    assert zalo_chunks[0].startswith("[1/")

    assert split_utf16_chunks("") == [""]
    assert split_text_chunks("short", max_chars=100) == ["short"]
