"""Canonical SSE encoder with sliding-window redaction emitting ALL safety flags."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from src.agentic.domain.models import ChatEvent
from src.agentic.infrastructure.security.guardrails import StreamingOutputGuard


def format_sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def encode_safe_sse_stream(
    events: AsyncIterator[ChatEvent],
    *,
    guard: StreamingOutputGuard,
) -> AsyncIterator[str]:
    """Stream events live while scanning tokens with a sliding-window guard."""
    async for ev in events:
        if ev.event == "token":
            raw_piece = str(ev.data.get("text", ""))
            safe_piece, flags = guard.feed(raw_piece)
            for flag in flags:
                yield format_sse("safety_flag", flag.model_dump())
            if safe_piece:
                yield format_sse("token", {"text": safe_piece})
            continue

        if ev.event in {"final", "hitl_required", "error"}:
            tail, flags = guard.flush()
            for flag in flags:
                yield format_sse("safety_flag", flag.model_dump())
            if tail:
                yield format_sse("token", {"text": tail})
        yield format_sse(ev.event, ev.data)

    tail, flags = guard.flush()
    for flag in flags:
        yield format_sse("safety_flag", flag.model_dump())
    if tail:
        yield format_sse("token", {"text": tail})
