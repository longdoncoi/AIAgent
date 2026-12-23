"""Dependency-inverted PII redaction for cache payloads.

The cache layer must never persist raw LLM responses or retrieved document
text: Redis is a shared, long-lived store outside the guardrail boundary. This
module is the single implementation used by both the cache layer and
``safety.guardrails.GuardrailManager`` so cache and output masking cannot drift.

Numeric PII detection is deliberately conservative. An unanchored 10-13 digit
pattern masks order numbers, VND amounts and epoch timestamps, corrupting RAG
answers. Phone numbers must either start with an international ``+`` prefix, a
Vietnamese mobile prefix, or use a separator-based layout.
"""

import math
import re
from collections.abc import Callable
from typing import Final

# Bearer/token prefixes are only redacted when the following value actually
# looks like a credential (JWT, high entropy, or length + characteristic
# characters). Plain prose such as "token validation" or "bearer
# authentication" must remain intact.
_BEARER_OR_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:bearer|token)(?:\s*[:=]\s*|\s+)(?P<secret>[A-Za-z0-9._~+/=\-]{8,})",
    re.IGNORECASE,
)
_JWT_CANDIDATE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"
)
_SECRET_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\bghp_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_\-]{16,}", re.IGNORECASE
)
_EMAIL_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+"
)
# International E.164-ish numbers, Vietnamese mobile numbers, and common
# separator-based national formats. Bare 10-digit numeric identifiers never match.
_PHONE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![\dA-Za-z])(?:"
    r"\+\d{1,3}[-.\s]?(?:\(?\d{2,4}\)?[-.\s]?){2,4}\d{2,4}"
    r"|0(?:3|5|7|8|9)\d{8}"
    r"|0(?:3|5|7|8|9)\d{2}[-.\s]\d{3}[-.\s]\d{3}"
    r"|\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}"
    r")(?![\dA-Za-z])"
)
# Candidate card spans are validated with Luhn in ``_replace_card`` below.
_CARD_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b\(?(?:\d[ -]?){13,19}\b")
_NATIONAL_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b0\d{11}\b"
    r"|(?i:(?:cmnd|cccd|căn\s*cước|chứng\s*minh|national[\s_]?id)[^\d\n]{0,24})\b\d{9}\b"
)
_CARD_CONTEXT: Final[tuple[str, ...]] = (
    "card",
    "visa",
    "mastercard",
    "amex",
    "thẻ",
    "payment",
)

_CITATION_BLOCK_RE = re.compile(r"(\[CITATIONS\]\s*.*?\s*\[/CITATIONS\])", re.DOTALL)
# Matches ``scheme://userinfo@host`` anywhere in free-form text, so it can also
# sanitize driver exception messages that echo a connection string.
_URL_CREDENTIALS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?P<userinfo>[^/@\s]+)@"
)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for char in value:
        counts[char] = counts.get(char, 0) + 1
    length = len(value)
    return -sum(
        (count / length) * math.log2(count / length) for count in counts.values()
    )


def _looks_like_jwt(value: str) -> bool:
    parts = value.split(".")
    if len(parts) != 3:
        return False
    if any(
        len(part) < 8 or not re.fullmatch(r"[A-Za-z0-9_-]+", part)
        for part in parts
    ):
        return False
    return parts[0].startswith("eyJ") or len(parts[1]) >= 16


def _looks_like_secret_token(value: str) -> bool:
    """Distinguish real credentials from ordinary prose after Bearer/token."""
    if not value:
        return False
    if _looks_like_jwt(value):
        return True
    if len(value) < 16:
        return False
    if value.startswith(("sk-", "ghp_")):
        return True
    classes = sum(
        (
            any(char.islower() for char in value),
            any(char.isupper() for char in value),
            any(char.isdigit() for char in value),
            any(not char.isalnum() for char in value),
        )
    )
    entropy = _shannon_entropy(value)
    if classes >= 3 and entropy >= 3.2:
        return True
    if classes >= 2 and entropy >= 3.3:
        return True
    return classes >= 2 and len(value) >= 20 and entropy >= 3.8


def _replace_bearer_candidate(match: re.Match[str]) -> str:
    secret = match.group("secret")
    if _looks_like_secret_token(secret):
        return "[REDACTED_SECRET]"
    return match.group(0)


def _replace_jwt_candidate(match: re.Match[str]) -> str:
    token = match.group(0)
    if _looks_like_jwt(token):
        return "[REDACTED_SECRET]"
    return token


def _luhn_valid(digits: str) -> bool:
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _replace_card(match: re.Match[str], full_text: str) -> str:
    raw = match.group(0)
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) < 13 or len(digits) > 19:
        return raw
    # Recognised issuer ranges are masked even when the test/order number fails
    # Luhn, matching the previous guardrail behaviour for Discover/synthetic
    # card fixtures. Non-card numeric identifiers (epochs, order ids starting
    # with 1/7+) are left untouched unless Luhn or explicit context says card.
    issuer_like = (
        (digits[0] == "4" and len(digits) in {13, 16, 19})
        or (digits[:2] in {"34", "37"} and len(digits) == 15)
        or (digits[:2] in {"51", "52", "53", "54", "55"} and len(digits) == 16)
        or (digits[:4] == "6011" and len(digits) == 16)
        or (digits[:2] == "62" and len(digits) in {16, 19})
    )
    prefix = full_text[max(0, match.start() - 32) : match.start()].lower()
    has_card_context = any(tok in prefix for tok in _CARD_CONTEXT)
    if issuer_like or (_luhn_valid(digits) and has_card_context):
        return "[REDACTED_CARD]"
    return raw


def mask_pii(text: str) -> str:
    """Mask secrets and common PII without corrupting ordinary numeric data."""
    redacted = _BEARER_OR_TOKEN_PATTERN.sub(_replace_bearer_candidate, text)
    redacted = _JWT_CANDIDATE_PATTERN.sub(_replace_jwt_candidate, redacted)
    redacted = _SECRET_PATTERN.sub("[REDACTED_SECRET]", redacted)
    redacted = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", redacted)
    redacted = _PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
    redacted = _CARD_PATTERN.sub(lambda match: _replace_card(match, redacted), redacted)
    redacted = _NATIONAL_ID_PATTERN.sub("[REDACTED_NATIONAL_ID]", redacted)
    return redacted


def pii_match_end(text: str, boundary: int) -> int | None:
    """Return the end of a PII match that straddles ``boundary``, if any.

    Streaming emitters cut text at a boundary and mask only the emitted part.
    If a phone number or secret starts before the boundary and ends after it,
    masking the prefix cannot match the pattern and the remainder leaks
    unmasked. Extending the cut to the match end keeps the sensitive span in a
    single masked chunk.
    """
    end: int | None = None

    def _is_secret_candidate(match: re.Match[str]) -> bool:
        return _looks_like_secret_token(match.group("secret"))

    def _is_jwt_candidate(match: re.Match[str]) -> bool:
        return _looks_like_jwt(match.group(0))

    checks: tuple[
        tuple[re.Pattern[str], Callable[[re.Match[str]], bool] | None], ...
    ] = (
        (_BEARER_OR_TOKEN_PATTERN, _is_secret_candidate),
        (_JWT_CANDIDATE_PATTERN, _is_jwt_candidate),
        (_SECRET_PATTERN, None),
        (_EMAIL_PATTERN, None),
        (_PHONE_PATTERN, None),
        (_NATIONAL_ID_PATTERN, None),
    )
    for pattern, validator in checks:
        for match in pattern.finditer(text):
            if match.start() >= boundary:
                break
            if boundary < match.end() and (validator is None or validator(match)):
                end = match.end() if end is None else max(end, match.end())
                break
    # Card candidates are only masked after Luhn/issuer/context validation.
    for match in _CARD_PATTERN.finditer(text):
        if match.start() >= boundary:
            break
        if boundary < match.end() and _replace_card(match, text) != match.group(0):
            end = match.end() if end is None else max(end, match.end())
            break
    return end


def redact_credentials(text: str) -> str:
    """Mask the password/userinfo of any URL or DSN embedded in ``text``.

    Safe to apply to log messages and driver exception strings: connection
    URLs such as ``postgresql://user:secret@host/db`` and
    ``redis://:secret@host:6379/0`` become ``...://user:***@host``.
    """

    def _replace(match: re.Match[str]) -> str:
        userinfo = match.group("userinfo")
        user = userinfo.split(":", 1)[0]
        masked = f"{user}:***" if ":" in userinfo and user else "***"
        return f"{match.group('scheme')}{masked}@"

    return _URL_CREDENTIALS_RE.sub(_replace, text)


def _redact_plain_text(text: str) -> str:
    return mask_pii(text)


def redact_pii(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys and common PII masked.

    Preserves ``[CITATIONS]...[/CITATIONS]`` structured JSON blocks intact so
    cached RAG responses never lose citation metadata or fail JSON parsing.
    Idempotent: applying it twice does not change the result.
    """
    if "[CITATIONS]" not in text or "[/CITATIONS]" not in text:
        return _redact_plain_text(text)
    parts = _CITATION_BLOCK_RE.split(text)
    out: list[str] = []
    for part in parts:
        if part.startswith("[CITATIONS]") and part.endswith("[/CITATIONS]"):
            out.append(part)
        else:
            out.append(_redact_plain_text(part))
    return "".join(out)


__all__: list[str] = ["mask_pii", "pii_match_end", "redact_credentials", "redact_pii"]
