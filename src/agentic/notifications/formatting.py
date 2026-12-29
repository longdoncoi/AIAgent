"""Channel-specific formatting, escaping, and UTF-16/char chunking helpers."""

from __future__ import annotations

import html
from datetime import UTC, datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.agentic.notifications.models import NotificationEvent, NotificationSeverity

Locale = Literal["vi", "en"]

_SEVERITY_META: dict[NotificationSeverity, tuple[str, str]] = {
    "critical": ("[CRITICAL]", "🔴"),
    "warning": ("[WARNING]", "🟠"),
    "info": ("[INFO]", "🔵"),
}

_LABELS: dict[Locale, dict[str, str]] = {
    "vi": {
        "firing": "ĐANG CẢNH BÁO",
        "resolved": "ĐÃ KHÔI PHỤC",
        "event": "THÔNG BÁO",
        "source": "Nguồn",
        "severity": "Mức độ",
        "tenant": "Tenant",
        "thread": "Thread",
        "step": "Bước",
        "correlation": "Mã truy vết",
        "time": "Thời gian",
        "action": "Mở xử lý",
    },
    "en": {
        "firing": "FIRING",
        "resolved": "RESOLVED",
        "event": "EVENT",
        "source": "Source",
        "severity": "Severity",
        "tenant": "Tenant",
        "thread": "Thread",
        "step": "Step",
        "correlation": "Correlation ID",
        "time": "Time",
        "action": "Open action",
    },
}


def _ho_chi_minh_tz() -> ZoneInfo | timezone:
    try:
        return ZoneInfo("Asia/Ho_Chi_Minh")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=7), name="ICT")


_VN_TZ = _ho_chi_minh_tz()


def format_timestamp_vn(dt: datetime) -> str:
    """Format an event timestamp in Asia/Ho_Chi_Minh (UTC+7)."""
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone(_VN_TZ).strftime("%Y-%m-%d %H:%M:%S UTC+7")


def escape_slack_mrkdwn(text: str) -> str:
    """Escape Slack control characters to prevent ``<!channel>`` / link injection."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def utf16_len(text: str) -> int:
    """Return length in UTF-16 code units (required by Telegram Bot API limits)."""
    return len(text.encode("utf-16-le")) // 2


def split_utf16_chunks(text: str, *, max_units: int = 4096) -> list[str]:
    """Split text into chunks guaranteed not to exceed ``max_units`` UTF-16 code units."""
    if not text:
        return [""]
    if utf16_len(text) <= max_units:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if utf16_len(remaining) <= max_units:
            chunks.append(remaining)
            break
        units = 0
        split_at = 0
        last_break = -1
        for idx, ch in enumerate(remaining):
            ch_units = 2 if ord(ch) > 0xFFFF else 1
            if units + ch_units > max_units:
                break
            units += ch_units
            split_at = idx + 1
            if ch in ("\n", " "):
                last_break = idx + 1
        cut = last_break if last_break > max(1, split_at // 2) else split_at
        if cut <= 0:
            cut = 1
        chunk = remaining[:cut].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[cut:].lstrip()
    return chunks or [""]


def split_text_chunks(text: str, *, max_chars: int = 2000) -> list[str]:
    """Split plain text into chunks of at most ``max_chars`` with ``[i/N]`` prefixes."""
    if len(text) <= max_chars:
        return [text]
    # Reserve space for prefix like "[10/10] "
    body_limit = max(64, max_chars - 12)
    raw_chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= body_limit:
            raw_chunks.append(remaining)
            break
        cut = remaining.rfind("\n", 0, body_limit)
        if cut < body_limit // 2:
            cut = remaining.rfind(" ", 0, body_limit)
        if cut <= 0:
            cut = body_limit
        chunk = remaining[:cut].rstrip()
        if chunk:
            raw_chunks.append(chunk)
        remaining = remaining[cut:].lstrip()
    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks
    return [f"[{idx}/{total}] {chunk}"[:max_chars] for idx, chunk in enumerate(raw_chunks, 1)]


def _event_context_pairs(event: NotificationEvent, locale: Locale) -> list[tuple[str, str]]:
    labels = _LABELS[locale]
    pairs: list[tuple[str, str]] = [
        (labels["severity"], event.severity.upper()),
        (labels["source"], event.source),
        (labels["time"], format_timestamp_vn(event.occurred_at)),
    ]
    if event.tenant_id:
        pairs.append((labels["tenant"], event.tenant_id))
    if event.thread_id:
        pairs.append((labels["thread"], event.thread_id))
    if event.step_id:
        pairs.append((labels["step"], event.step_id))
    if event.correlation_id:
        pairs.append((labels["correlation"], event.correlation_id))
    for key, value in list(event.metadata.items())[:8]:
        pairs.append((key, value))
    return pairs


def _status_banner(event: NotificationEvent, locale: Locale) -> tuple[str, str]:
    labels = _LABELS[locale]
    badge, emoji = _SEVERITY_META[event.severity]
    if event.status == "resolved":
        return "RESOLVED", f"✅ {labels['resolved']}"
    return badge, f"{emoji} {labels[event.status]}"


def build_slack_payload(event: NotificationEvent, *, locale: Locale = "vi") -> dict[str, object]:
    """Build a Slack Incoming Webhook Block Kit payload with escaped ``mrkdwn``."""
    labels = _LABELS[locale]
    _, status_text = _status_banner(event, locale)
    header_text = f"{status_text} | {event.title}"[:150]
    fallback = f"[{event.severity.upper()}] {event.title}: {event.summary}"[:2900]
    blocks: list[dict[str, object]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": header_text, "emoji": True},
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": escape_slack_mrkdwn(event.summary)[:2950]},
        },
    ]
    pairs = _event_context_pairs(event, locale)
    # Slack allows at most 10 fields per section block.
    for start in range(0, min(len(pairs), 20), 10):
        fields = [
            {
                "type": "mrkdwn",
                "text": f"*{escape_slack_mrkdwn(k)}:*\n{escape_slack_mrkdwn(v)}"[:1900],
            }
            for k, v in pairs[start : start + 10]
        ]
        blocks.append({"type": "section", "fields": fields})
    if event.action_url:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"<{escape_slack_mrkdwn(event.action_url)}|{labels['action']}>",
                },
            }
        )
    return {"text": escape_slack_mrkdwn(fallback), "blocks": blocks[:50]}


def build_plain_text_message(event: NotificationEvent, *, locale: Locale = "vi") -> str:
    """Build a clean plain-text message suitable for Zalo or Telegram fallback."""
    labels = _LABELS[locale]
    _, status_text = _status_banner(event, locale)
    lines = [
        f"{status_text} — {event.title}",
        "",
        event.summary,
        "",
    ]
    for key, value in _event_context_pairs(event, locale):
        lines.append(f"- {key}: {value}")
    if event.action_url:
        lines.append(f"- {labels['action']}: {event.action_url}")
    return "\n".join(lines)


def build_telegram_messages(
    event: NotificationEvent,
    *,
    locale: Locale = "vi",
    max_units: int = 4096,
) -> tuple[list[str], Literal["HTML"] | None]:
    """Build Telegram HTML payload when it fits in one message, else plain-text chunks."""
    labels = _LABELS[locale]
    _, status_text = _status_banner(event, locale)
    lines = [
        f"<b>{html.escape(status_text)}</b> — <b>{html.escape(event.title)}</b>",
        "",
        html.escape(event.summary),
        "",
    ]
    for key, value in _event_context_pairs(event, locale):
        lines.append(f"• <b>{html.escape(key)}:</b> {html.escape(value)}")
    if event.action_url:
        safe_href = html.escape(event.action_url, quote=True)
        lines.append(f'• <a href="{safe_href}">{html.escape(labels["action"])}</a>')
    html_body = "\n".join(lines)
    if utf16_len(html_body) <= max_units:
        return [html_body], "HTML"
    # Avoid tearing HTML tags across chunk boundaries on long messages.
    plain = build_plain_text_message(event, locale=locale)
    return split_utf16_chunks(plain, max_units=max_units), None


def build_zalo_messages(
    event: NotificationEvent,
    *,
    locale: Locale = "vi",
    max_chars: int = 2000,
) -> list[str]:
    """Build Zalo plain-text messages chunked safely within 2000 characters."""
    plain = build_plain_text_message(event, locale=locale)
    return split_text_chunks(plain, max_chars=max_chars)
