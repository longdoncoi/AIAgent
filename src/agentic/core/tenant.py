"""Canonical validation for tenant identifiers shared across trust boundaries."""

from __future__ import annotations

import re

_TENANT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def normalize_tenant_id(value: object) -> str:
    """Return a bounded canonical tenant identifier, or ``""`` if invalid."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    if not text or not _TENANT_ID_PATTERN.fullmatch(text):
        return ""
    return text
