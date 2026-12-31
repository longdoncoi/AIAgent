"""Official LangGraph AsyncPostgresSaver checkpointer factory."""

from __future__ import annotations

from typing import Any, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from src.agentic.infrastructure.persistence.postgres import PostgresManager


async def build_postgres_checkpointer(
    manager: PostgresManager,
    *,
    auto_setup: bool = False,
) -> BaseCheckpointSaver[Any]:
    """Build AsyncPostgresSaver sharing the managed pool (no DDL in strict mode)."""
    saver = AsyncPostgresSaver(conn=cast(Any, manager.pool))
    if auto_setup:
        await saver.setup()
    return saver


def build_memory_checkpointer() -> BaseCheckpointSaver[Any]:
    """Local dev/unit-test only checkpointer (blocked in strict envs by Settings)."""
    return MemorySaver()
