"""Canonical SSE encoder with sliding-window redaction that blocks flagged tokens."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from src.agentic.domain.models import ChatEvent
from src.agentic.infrastructure.security.guardrails import StreamingOutputGuard

_BLOCKED_REPLACEMENT = "[Content blocked by safety policy]"


def format_sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def encode_safe_sse_stream(
    events: AsyncIterator[ChatEvent],
    *,
    guard: StreamingOutputGuard,
) -> AsyncIterator[str]:
    """Stream events live while blocking critical chunks and sanitizing final payloads."""
    async for ev in events:
        if ev.event == "token":
            raw_piece = str(ev.data.get("text", ""))
            safe_piece, flags = guard.feed(raw_piece)
            blocked = any(flag.blocked for flag in flags)
            for flag in flags:
                yield format_sse("safety_flag", flag.model_dump())
            if blocked:
                yield format_sse("token", {"text": _BLOCKED_REPLACEMENT})
            elif safe_piece:
                yield format_sse("token", {"text": safe_piece})
            continue

        if ev.event in {"final", "hitl_required", "error"}:
            tail, flags = guard.flush()
            tail_blocked = any(flag.blocked for flag in flags)
            for flag in flags:
                yield format_sse("safety_flag", flag.model_dump())
            if tail_blocked:
                yield format_sse("token", {"text": _BLOCKED_REPLACEMENT})
            elif tail:
                yield format_sse("token", {"text": tail})
            if ev.event == "final":
                answer = str(ev.data.get("answer", ""))
                cleaned, final_flags = guard._filter(answer)
                for flag in final_flags:
                    yield format_sse("safety_flag", flag.model_dump())
                safe_data = dict(ev.data)
                if any(f.blocked for f in final_flags):
                    safe_data["answer"] = _BLOCKED_REPLACEMENT
                    safe_data["review_required"] = True
                else:
                    safe_data["answer"] = cleaned
                yield format_sse(ev.event, safe_data)
                continue
        yield format_sse(ev.event, ev.data)

    tail, flags = guard.flush()
    tail_blocked = any(flag.blocked for flag in flags)
    for flag in flags:
        yield format_sse("safety_flag", flag.model_dump())
    if tail_blocked:
        yield format_sse("token", {"text": _BLOCKED_REPLACEMENT})
    elif tail:
        yield format_sse("token", {"text": tail})
