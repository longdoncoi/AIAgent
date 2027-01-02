"""Official LangGraph AsyncPostgresSaver checkpointer factory."""

from __future__ import annotations

from typing import Any, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from src.agentic.infrastructure.persistence.postgres import PostgresManager

ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("src.agentic.domain.models", "PlannerStep"),
    ("src.agentic.domain.models", "PlannerPlan"),
    ("src.agentic.domain.models", "Step"),
    ("src.agentic.domain.models", "Plan"),
    ("src.agentic.domain.models", "ToolCallRequest"),
    ("src.agentic.domain.models", "HITLState"),
    ("src.agentic.domain.models", "ApprovalDecision"),
    ("src.agentic.domain.models", "SafetyFlag"),
    ("src.agentic.domain.models", "ChatEvent"),
    ("src.agentic.domain.models", "MemoryEntry"),
)


def build_safe_serde() -> JsonPlusSerializer:
    """Explicit allowlist serializer safe under LANGGRAPH_STRICT_MSGPACK=true."""
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


async def build_postgres_checkpointer(
    manager: PostgresManager,
    *,
    auto_setup: bool = False,
) -> BaseCheckpointSaver[Any]:
    """Build AsyncPostgresSaver sharing the managed pool (no DDL in strict mode)."""
    saver = AsyncPostgresSaver(conn=cast(Any, manager.pool), serde=build_safe_serde())
    if auto_setup:
        await saver.setup()
    return saver


def build_memory_checkpointer() -> BaseCheckpointSaver[Any]:
    """Local dev/unit-test only checkpointer (blocked in strict envs by Settings)."""
    return MemorySaver(serde=build_safe_serde())
