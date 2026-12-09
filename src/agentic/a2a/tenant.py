"""Validation for tenant identifiers propagated over A2A transport headers.

The tenant id becomes part of Redis keys and task-store namespaces, so it must
be a bounded identifier. Header parsing is deliberately strict: anything with
control characters, glob metacharacters or path separators is rejected and the
caller then fails closed (no unscoped fallback in staging/production).
"""

from __future__ import annotations

import re

_TENANT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def normalize_tenant_id(value: object) -> str:
    """Return a safe tenant identifier, or an empty string when invalid."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    if not text or not _TENANT_ID_PATTERN.fullmatch(text):
        return ""
    return text
