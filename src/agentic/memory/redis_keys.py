"""Redis key helpers shared by the checkpointer and its blob mixin."""

from __future__ import annotations

import re

# Glob metacharacters supplied by callers cannot widen a SCAN pattern.
_GLOB_SPECIAL = re.compile(r"([*?\[\]{}])")


def escape_glob(value: str) -> str:
    """Escape Redis glob metacharacters in a tenant scope component."""
    return _GLOB_SPECIAL.sub(r"\\\1", value)
