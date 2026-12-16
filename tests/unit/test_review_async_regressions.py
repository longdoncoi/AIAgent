"""Focused async regression tests moved out of the consolidated review module."""

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_bounded_graph_events_cancels_pending_read_on_consumer_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(graph_execution_timeout_seconds=30),
    )
    started = asyncio.Event()
    closed = asyncio.Event()

    async def _events() -> AsyncIterator[dict[str, object]]:
        started.set()
        try:
            await asyncio.Event().wait()
            yield {"event": "unreachable"}
        finally:
            closed.set()

    graph = SimpleNamespace(astream_events=lambda *_args, **_kwargs: _events())
    stream = chat_module._bounded_graph_events(graph, {}, config={}, lease_lost=None)

    async def _consume() -> None:
        async for _event in stream:
            pass

    consumer = asyncio.create_task(_consume())
    await asyncio.wait_for(started.wait(), timeout=2.0)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert closed.is_set()
