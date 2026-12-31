"""Port contract for invoking sub-agents (in-process or remote A2A SDK)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol

from src.agentic.domain.context import ExecutionContext
from src.agentic.domain.models import AgentName


@dataclass(frozen=True)
class AgentChunk:
    """Single streaming chunk produced by a sub-agent execution."""

    kind: Literal["token", "tool_start", "tool_end", "status", "approval_required", "final"]
    text: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentResult:
    """Final normalized result from a sub-agent execution."""

    agent: AgentName
    output: str
    completed_tool_calls: list[str] = field(default_factory=list)
    tool_outputs: list[str] = field(default_factory=list)
    approval_required: dict[str, object] | None = None
    degraded: bool = False


class AgentRunnerProtocol(Protocol):
    """Unified invocation boundary supporting both in-process graphs and A2A SDK."""

    def stream_step(
        self,
        agent: AgentName,
        instruction: str,
        *,
        context: ExecutionContext,
        idempotency_key: str,
        timeout_seconds: float,
    ) -> AsyncIterator[AgentChunk]: ...

    async def run_step(
        self,
        agent: AgentName,
        instruction: str,
        *,
        context: ExecutionContext,
        idempotency_key: str,
        timeout_seconds: float,
    ) -> AgentResult: ...

    async def aclose(self) -> None: ...
