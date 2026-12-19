"""Backward-compatible re-export of the dependency-inverted redaction helper.

The implementation lives in :mod:`src.agentic.core.redaction` so observability
and cache consumers can share it without creating a cache/observability import
cycle.
"""

from src.agentic.core.redaction import redact_pii

__all__ = ["redact_pii"]
