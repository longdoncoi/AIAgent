"""Unified secret, PII, and URL-safe base64 redaction (fixes v1 pattern gaps)."""

from __future__ import annotations

import base64
import re

# Expanded secret patterns covering AWS, Slack, GitLab, HuggingFace, Google, GitHub, OpenAI, PEM keys.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+ PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"(?i)(?:password|passwd|secret|api_key|token)\s*[:=]\s*['\"]?([^\s'\"]{8,})"),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:3|5|7|8|9)\d{8}(?!\d)")
# Narrowed national ID (CCCD) match: requires contextual keyword or valid 3-digit VN province code (001-096).
_CCCD_RE = re.compile(r"(?i)(?:cccd|cmnd|national\s*id|căn\s*cước)\s*[:#]?\s*(0(?:0[1-9]|[1-8]\d|9[0-6])\d{9})\b")
# Matches standard AND URL-safe base64, padded or unpadded.
_B64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/\-_])([A-Za-z0-9+/\-_]{16,}={0,2})(?![A-Za-z0-9+/\-_])")


def redact_secrets(text: str) -> str:
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED_SECRET]"), cleaned)
        else:
            cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    return cleaned


def redact_pii(text: str) -> str:
    cleaned = redact_secrets(text)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _CCCD_RE.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED_ID]"), cleaned)
    return cleaned


def decode_base64_candidates(text: str) -> list[str]:
    """Decode standard/URL-safe (padded or unpadded) base64 segments for injection scanning."""
    decoded: list[str] = []
    for match in _B64_CANDIDATE_RE.finditer(text):
        token = match.group(1)
        padded = token + "=" * (-len(token) % 4)
        try:
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
            as_text = raw.decode("utf-8", errors="ignore")
            if as_text and sum(ch.isprintable() for ch in as_text) / len(as_text) >= 0.85:
                decoded.append(as_text)
        except Exception:
            continue
    return decoded


def fence_untrusted_content(content: str, *, source: str = "external") -> str:
    """Wrap external/RAG text inside untrusted markers and neutralize terminator spoofing."""
    safe_source = re.sub(r"[^A-Za-z0-9_.\-]", "_", source)[:64]
    neutralized = re.sub(r"</\s*untrusted_content\s*>", "[/untrusted_content]", content, flags=re.IGNORECASE)
    return f'<untrusted_content source="{safe_source}">\n{neutralized}\n</untrusted_content>'
