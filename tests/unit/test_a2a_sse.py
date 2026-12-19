"""Direct contract tests for the stateless A2A SSE decoder."""

from __future__ import annotations

import json

import pytest

from src.agentic.a2a.sse import (
    decode_sse_frames,
    extract_parts_data,
    extract_parts_text,
    normalize_sse_payload,
)
from src.agentic.core.errors import A2ACommunicationError


def test_extract_parts_text_and_data_handle_sdk_and_dict_shapes() -> None:
    assert extract_parts_text([{"kind": "text", "text": "hello"}]) == "hello"
    assert extract_parts_data([{"kind": "data", "data": {"tool_name": "x"}}]) == {"tool_name": "x"}
    assert extract_parts_data([{"kind": "text", "text": "x"}]) is None


def test_normalize_message_emits_start_token_and_completed() -> None:
    state: dict[str, object] = {"started": False, "tokens": []}
    events = normalize_sse_payload(
        {
            "jsonrpc": "2.0",
            "result": {"kind": "message", "parts": [{"kind": "text", "text": "hi"}]},
        },
        "chat",
        "step-1",
        state,
    )
    assert [event["event"] for event in events] == ["start", "token", "completed"]
    assert events[-1]["output"] == "hi"
    assert state["started"] is True


def test_normalize_status_update_requires_approval() -> None:
    state: dict[str, object] = {"started": True, "tokens": []}
    events = normalize_sse_payload(
        {
            "jsonrpc": "2.0",
            "result": {
                "kind": "status-update",
                "status": {
                    "state": "input-required",
                    "message": {
                        "parts": [
                            {
                                "kind": "data",
                                "data": {
                                    "tool_name": "repo_write_file",
                                    "arguments": {"path": "a"},
                                    "args_digest": "d",
                                },
                            }
                        ]
                    },
                },
            },
        },
        "coding",
        "step-2",
        state,
    )
    assert events == [
        {
            "event": "approval_required",
            "task_id": "step-2",
            "agent": "coding",
            "tool_name": "repo_write_file",
            "arguments": {"path": "a"},
            "args_digest": "d",
        }
    ]


def test_decode_sse_frames_joins_multiline_data_and_handles_done() -> None:
    assert decode_sse_frames(["[DONE]"], "chat", "s") == []
    assert decode_sse_frames(['{"a":', ' "b"}'], "chat", "s") == [{"a": "b"}]
    assert decode_sse_frames([json.dumps({"ok": True})], "chat", "s") == [{"ok": True}]


def test_decode_sse_frames_rejects_corrupt_lifecycle_event() -> None:
    with pytest.raises(A2ACommunicationError):
        decode_sse_frames(['{"state": "completed"'], "chat", "step-x")
