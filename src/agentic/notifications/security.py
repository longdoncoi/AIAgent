"""SSRF validation, PII/URL-secret redaction, and webhook authentication helpers."""

from __future__ import annotations

import hmac
import ipaddress
import re
from collections.abc import Sequence
from contextlib import suppress
from urllib.parse import urlparse

from src.agentic.core.redaction import redact_credentials, redact_pii
from src.agentic.notifications.models import NotificationEvent

_MAX_METADATA_KEYS = 16
_MAX_METADATA_VALUE_LEN = 256
_MAX_TITLE_LEN = 240
_MAX_SUMMARY_LEN = 2000

_SLACK_WEBHOOK_PATH_RE = re.compile(r"/services/[A-Za-z0-9]+/[A-Za-z0-9]+/[A-Za-z0-9]+")
_BOT_TOKEN_PATH_RE = re.compile(r"/bot[^/\s?#]+/")


def validate_outbound_url(
    url: str,
    *,
    allowed_hosts: set[str] | None = None,
    allow_http: bool = False,
    required_path_prefix: str | None = None,
) -> str:
    """Validate an outbound webhook or API URL against SSRF and scheme rules."""
    cleaned = url.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("Outbound notification URL is empty or contains control characters.")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme != "https" and not (allow_http and scheme == "http"):
        raise ValueError("Outbound notification URL must use HTTPS.")
    host = (parsed.hostname or "").strip().lower()
    if (
        not host
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.fragment)
    ):
        raise ValueError("Outbound notification URL must not contain credentials or fragments.")
    if not allow_http:
        if host == "localhost":
            raise ValueError("Outbound notification URL cannot target loopback host.")
        parsed_ip = None
        with suppress(ValueError):
            parsed_ip = ipaddress.ip_address(host)
        if parsed_ip is not None and (
            parsed_ip.is_private
            or parsed_ip.is_loopback
            or parsed_ip.is_link_local
            or parsed_ip.is_reserved
        ):
            raise ValueError("Outbound notification URL cannot target a private or link-local IP.")
    if allowed_hosts is not None:
        normalized = {item.strip().lower() for item in allowed_hosts if item.strip()}
        if host not in normalized:
            raise ValueError(f"Outbound notification host '{host}' is not allowlisted.")
    if required_path_prefix and not parsed.path.startswith(required_path_prefix):
        raise ValueError(
            f"Outbound notification URL path must start with '{required_path_prefix}'."
        )
    return cleaned


def sanitize_action_url(
    action_url: str | None,
    public_app_url: str | None,
    *,
    strict: bool,
) -> str | None:
    """Allow action deep-links only when safe and matching the configured app origin."""
    if not action_url:
        return None
    cleaned = action_url.strip()
    if not cleaned:
        return None
    try:
        validated = validate_outbound_url(cleaned, allow_http=not strict)
    except ValueError:
        return None
    if public_app_url:
        base = urlparse(public_app_url.strip())
        target = urlparse(validated)
        if (
            target.scheme.lower() != base.scheme.lower()
            or (target.hostname or "").lower() != (base.hostname or "").lower()
            or target.port != base.port
        ):
            return None
    return validated[:512]


def sanitize_notification_event(
    event: NotificationEvent,
    *,
    public_app_url: str | None = None,
    strict: bool = False,
) -> NotificationEvent:
    """Redact PII/credentials and bound field sizes before enqueueing or formatting."""
    safe_title = redact_credentials(redact_pii(event.title)).strip()[:_MAX_TITLE_LEN] or "Notification"
    safe_summary = (
        redact_credentials(redact_pii(event.summary)).strip()[:_MAX_SUMMARY_LEN] or "(empty)"
    )
    safe_metadata: dict[str, str] = {}
    for idx, (key, value) in enumerate(event.metadata.items()):
        if idx >= _MAX_METADATA_KEYS:
            break
        clean_key = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(key).strip())[:64]
        if not clean_key:
            continue
        safe_metadata[clean_key] = redact_credentials(redact_pii(str(value)))[
            :_MAX_METADATA_VALUE_LEN
        ]
    safe_action_url = sanitize_action_url(event.action_url, public_app_url, strict=strict)
    return event.model_copy(
        update={
            "title": safe_title,
            "summary": safe_summary,
            "metadata": safe_metadata,
            "action_url": safe_action_url,
        }
    )


def mask_secret_url(text: str, secrets: Sequence[str] = ()) -> str:
    """Strip explicit secret strings and token-bearing URL paths from error/log text."""
    masked = redact_credentials(text)
    for secret in secrets:
        candidate = secret.strip()
        if candidate:
            masked = masked.replace(candidate, "***")
    masked = _SLACK_WEBHOOK_PATH_RE.sub("/services/***", masked)
    masked = _BOT_TOKEN_PATH_RE.sub("/bot***/", masked)
    return masked


def verify_alertmanager_bearer(
    authorization: str | None,
    expected_token: str | None,
) -> bool:
    """Verify the Alertmanager bridge Bearer token in constant time."""
    configured = (expected_token or "").strip()
    if not configured or not authorization:
        return False
    scheme, sep, credentials = authorization.strip().partition(" ")
    if not sep or scheme.lower() != "bearer":
        return False
    provided = credentials.strip()
    if not provided:
        return False
    return hmac.compare_digest(
        provided.encode("utf-8"),
        configured.encode("utf-8"),
    )
