"""Regression tests for SSE progress throttling on the chat stream."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agentic.api.routes.chat import chat_stream_endpoint
from src.agentic.core.schemas import ChatRequest
from src.agentic.safety.guardrails import GuardrailManager


@pytest.mark.asyncio
async def test_step_progress_is_emitted_once_per_model_run() -> None:
    async def mock_astream_events(*args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        # Two tokens from the same internal ReAct run: only one progress frame.
        yield {
            "event": "on_chat_model_stream",
            "run_id": "run-1",
            "metadata": {"langgraph_node": "chat_agent"},
            "data": {"chunk": MagicMock(content="draft-a")},
        }
        yield {
            "event": "on_chat_model_stream",
            "run_id": "run-1",
            "metadata": {"langgraph_node": "chat_agent"},
            "data": {"chunk": MagicMock(content="draft-b")},
        }
        # A different model run gets its own single progress frame.
        yield {
            "event": "on_chat_model_stream",
            "run_id": "run-2",
            "metadata": {"langgraph_node": "rag_agent"},
            "data": {"chunk": MagicMock(content="draft-c")},
        }
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "finalize"},
            "data": {"output": {"final_answer": "Final answer"}},
        }

    graph = MagicMock()
    graph.astream_events = mock_astream_events
    graph.get_state.return_value = MagicMock(next=(), tasks=[])

    guardrails = GuardrailManager()
    guardrails.asanitize_input = AsyncMock(return_value="hello")  # type: ignore[method-assign]

    response = await chat_stream_endpoint(
        req=ChatRequest(query="hello", thread_id=f"thr-{uuid.uuid4().hex}"),
        graph=graph,
        guardrails=guardrails,
        user={"user_id": "u1", "tenant_id": "org-a"},
    )

    progress_frames: list[dict[str, Any]] = []
    async for item in response.body_iterator:
        if isinstance(item, dict) and item.get("event") == "step_progress":
            progress_frames.append(json.loads(str(item["data"])))

    assert len(progress_frames) == 2
    assert {frame["node"] for frame in progress_frames} == {"chat_agent", "rag_agent"}
