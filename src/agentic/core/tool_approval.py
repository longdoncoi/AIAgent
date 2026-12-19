"""Pure helpers for preserving tool-call approval control flow."""

from __future__ import annotations

import json


def iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """Return an exception and its explicit/Temporal cause chain once each."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        cause = getattr(current, "cause", None) or getattr(current, "__cause__", None)
        current = cause if isinstance(cause, BaseException) else None
    return chain


def extract_tool_approval_payload(exc: BaseException) -> dict[str, object] | None:
    """Find a structured ``tool_call_approval_required`` payload in any cause."""
    for item in reversed(iter_exception_chain(exc)):
        raw_message = str(getattr(item, "message", None) or item)
        try:
            payload = json.loads(raw_message)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict) and payload.get("type") == "tool_call_approval_required":
            return payload
        details = getattr(item, "details", None)
        if isinstance(details, list):
            for detail in details:
                if (
                    isinstance(detail, dict)
                    and detail.get("type") == "tool_call_approval_required"
                ):
                    return dict(detail)
    return None
