"""Pure helpers for decoding A2A Server-Sent Events (SSE) frames.

The A2A client keeps the transport loop; this module owns the stateless
translation from JSON-RPC/SSE payloads into the platform's internal event
vocabulary. Keeping these helpers free of client state makes them directly
testable and prevents the transport class from accumulating protocol
normalisation responsibilities.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from prometheus_client import Counter

from src.agentic.core.errors import A2ACommunicationError

logger = logging.getLogger(__name__)

# Dedicated metric for malformed SSE frames. A2A_REQUESTS_TOTAL keeps the
# request outcome (success/error) while this counter isolates parser failures.
A2A_SSE_PARSE_ERRORS_TOTAL = Counter(
    "agent_a2a_sse_parse_errors_total",
    "Malformed SSE data frames received from A2A sub-agent streams",
    ["caller", "target_agent"],
)

LIFECYCLE_EVENT_RE = re.compile(
    r'"(?:event|state)"\s*:\s*"(completed|error|failed|canceled|rejected|input-required)"',
    re.IGNORECASE,
)


def extract_parts_text(parts: list[Any]) -> str:
    """Join every text part from an SDK object or a raw JSON-RPC payload."""
    texts: list[str] = []
    for part in parts:
        part_obj = part.get("root", part) if isinstance(part, dict) else getattr(part, "root", part)
        if isinstance(part_obj, dict):
            if part_obj.get("kind") == "text" and part_obj.get("text"):
                texts.append(str(part_obj["text"]))
        elif hasattr(part_obj, "text") and getattr(part_obj, "text", None):
            texts.append(str(part_obj.text))
    return "".join(texts)


def extract_parts_data(parts: list[Any]) -> dict[str, Any] | None:
    """Return the first data part as a plain dictionary, if present."""
    for part in parts:
        part_obj = part.get("root", part) if isinstance(part, dict) else getattr(part, "root", part)
        if isinstance(part_obj, dict):
            if part_obj.get("kind") == "data" and isinstance(part_obj.get("data"), dict):
                return dict(part_obj["data"])
        elif hasattr(part_obj, "data") and isinstance(part_obj.data, dict):
            return dict(part_obj.data)
    return None


def record_sse_parse_error(
    target_agent: str,
    payload: str,
    exc: Exception,
    *,
    caller: str = "supervisor",
) -> None:
    """Surface a malformed SSE frame instead of silently swallowing it."""
    A2A_SSE_PARSE_ERRORS_TOTAL.labels(caller=caller, target_agent=target_agent).inc()
    logger.warning(
        "Dropping malformed A2A SSE data frame from '%s': %s (payload=%.160s)",
        target_agent,
        exc,
        payload,
    )


def raise_if_broken_lifecycle(payload: str, target_agent: str, step_id: str) -> None:
    """A corrupt completed/error event must never look like an empty success."""
    if LIFECYCLE_EVENT_RE.search(payload):
        raise A2ACommunicationError(
            target_agent=target_agent,
            message=(
                f"Malformed A2A lifecycle event for step '{step_id}'; refusing to "
                "treat an empty stream as completed."
            ),
        )


def normalize_sse_payload(
    obj: dict[str, Any],
    target_agent: str,
    step_id: str,
    stream_state: dict[str, Any],
) -> list[dict[str, Any]]:
    """Translate one decoded SSE object into internal stream events.

    ``stream_state`` carries the per-call ``started`` flag and accumulated
    ``tokens`` so the caller can emit exactly one start event and a completed
    event with the full output.
    """
    if "jsonrpc" not in obj:
        return [obj]
    if obj.get("error"):
        err = obj["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return [
            {
                "event": "error",
                "task_id": step_id,
                "agent": target_agent,
                "error": str(msg or "jsonrpc_error"),
            }
        ]
    result = obj.get("result")
    if not isinstance(result, dict):
        return []
    kind = result.get("kind")
    if kind == "task":
        events: list[dict[str, Any]] = []
        if not stream_state["started"]:
            stream_state["started"] = True
            events.append(
                {
                    "event": "start",
                    "task_id": step_id,
                    "agent": target_agent,
                    "a2a_task_id": result.get("id"),
                }
            )
        status_obj = result.get("status") or {}
        if status_obj.get("state") == "completed":
            out = extract_parts_text((status_obj.get("message") or {}).get("parts") or [])
            events.append(
                {
                    "event": "completed",
                    "task_id": step_id,
                    "agent": target_agent,
                    "output": out or "".join(stream_state["tokens"]),
                }
            )
        return events
    if kind == "artifact-update":
        artifact = result.get("artifact") or {}
        token = extract_parts_text(artifact.get("parts") or [])
        if token:
            stream_state["tokens"].append(token)
            return [
                {
                    "event": "token",
                    "task_id": step_id,
                    "agent": target_agent,
                    "token": token,
                }
            ]
        return []
    if kind == "status-update":
        status_obj = result.get("status") or {}
        state = str(status_obj.get("state") or "")
        parts = (status_obj.get("message") or {}).get("parts") or []
        if state in {"submitted", "working"}:
            if not stream_state["started"]:
                stream_state["started"] = True
                event_obj: dict[str, Any] = {
                    "event": "start",
                    "task_id": step_id,
                    "agent": target_agent,
                }
                if result.get("taskId") or result.get("id"):
                    event_obj["a2a_task_id"] = result.get("taskId") or result.get("id")
                return [event_obj]
            return []
        if state == "input-required":
            data_payload = extract_parts_data(parts) or {}
            approval_event: dict[str, Any] = {
                "event": "approval_required",
                "task_id": step_id,
                "agent": target_agent,
                "tool_name": str(data_payload.get("tool_name") or ""),
                "arguments": dict(data_payload.get("arguments") or {}),
                "args_digest": str(data_payload.get("args_digest") or ""),
            }
            completed_tool_calls = list(data_payload.get("completed_tool_calls") or [])
            if completed_tool_calls:
                approval_event["completed_tool_calls"] = completed_tool_calls
            return [approval_event]
        if state == "completed":
            out = extract_parts_text(parts) or "".join(stream_state["tokens"])
            return [
                {
                    "event": "completed",
                    "task_id": step_id,
                    "agent": target_agent,
                    "output": out,
                }
            ]
        if state in {"failed", "canceled", "rejected"}:
            err_text = extract_parts_text(parts) or f"Task ended with state '{state}'"
            return [
                {
                    "event": "error",
                    "task_id": step_id,
                    "agent": target_agent,
                    "error": err_text,
                }
            ]
        return []
    if kind == "message":
        text = extract_parts_text(result.get("parts") or [])
        out_events: list[dict[str, Any]] = []
        if not stream_state["started"]:
            stream_state["started"] = True
            out_events.append({"event": "start", "task_id": step_id, "agent": target_agent})
        if text:
            out_events.append(
                {"event": "token", "task_id": step_id, "agent": target_agent, "token": text}
            )
        out_events.append(
            {
                "event": "completed",
                "task_id": step_id,
                "agent": target_agent,
                "output": text,
            }
        )
        return out_events
    return []


def decode_sse_frames(
    buffered: list[str],
    target_agent: str,
    step_id: str,
) -> list[dict[str, Any]]:
    """Decode one SSE event, joining consecutive ``data:`` lines per spec."""
    joined = "\n".join(buffered)
    if joined.strip() == "[DONE]":
        return []
    try:
        obj = json.loads(joined)
    except json.JSONDecodeError as exc:
        if len(buffered) == 1:
            record_sse_parse_error(target_agent, joined, exc)
            raise_if_broken_lifecycle(joined, target_agent, step_id)
            return []
        decoded: list[dict[str, Any]] = []
        for line in buffered:
            if line.strip() == "[DONE]":
                continue
            try:
                line_obj = json.loads(line)
            except json.JSONDecodeError as line_exc:
                record_sse_parse_error(target_agent, line, line_exc)
                raise_if_broken_lifecycle(line, target_agent, step_id)
                continue
            if isinstance(line_obj, dict):
                decoded.append(line_obj)
            else:
                record_sse_parse_error(
                    target_agent, line, ValueError("SSE payload is not a JSON object")
                )
        return decoded

    if isinstance(obj, dict):
        return [obj]
    record_sse_parse_error(
        target_agent, joined, ValueError("SSE payload is not a JSON object")
    )
    return []
