"""Regression tests for the supervisor graph cache keyed by checkpointer."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from src.agentic.orchestrator import graph as graph_module


class _CompiledStub:
    def __init__(self, checkpointer: Any) -> None:
        self.checkpointer = checkpointer


@pytest.fixture(autouse=True)
def _reset_graph_cache() -> Iterator[None]:
    graph_module.reset_supervisor_graph()
    yield
    graph_module.reset_supervisor_graph()


def test_cached_graph_is_rebuilt_when_durable_checkpointer_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_CompiledStub] = []

    def fake_create(checkpointer: Any | None = None) -> _CompiledStub:
        compiled = _CompiledStub(checkpointer)
        created.append(compiled)
        return compiled

    monkeypatch.setattr(graph_module, "create_supervisor_graph", fake_create)
    default_saver = object()
    durable_saver = object()

    first = graph_module.get_supervisor_graph(default_saver)
    assert graph_module.get_supervisor_graph(default_saver) is first
    assert len(created) == 1

    # The API lifespan passes the durable saver after a worker/test already
    # populated the cache with the process default: it must not be ignored.
    second = graph_module.get_supervisor_graph(durable_saver)
    assert second is not first
    assert second.checkpointer is durable_saver
    assert len(created) == 2

    # Callers that omit the checkpointer keep using the durable compilation.
    assert graph_module.get_supervisor_graph() is second
    assert len(created) == 2
