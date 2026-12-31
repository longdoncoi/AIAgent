"""Ports for tool policy, MCP execution, sandboxing, and Ed25519 HITL capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.agentic.domain.context import ExecutionContext


@dataclass(frozen=True)
class SandboxResult:
    """Bounded output produced by an isolated code execution sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False


class PolicyProtocol(Protocol):
    """Default-deny tool authorization and risk classification."""

    def get_tool_risk(self, tool_name: str) -> str: ...

    def is_approval_required(self, tool_name: str) -> bool: ...

    def get_tool_timeout(self, tool_name: str) -> int: ...

    def is_tool_allowed(self, agent_name: str, tool_name: str) -> bool: ...

    def get_agent_tools(self, agent_name: str) -> list[str]: ...

    def reload(self) -> None: ...


class ToolExecutorProtocol(Protocol):
    """Executes policy-authorized tools via remote MCP v2 or local dev runner."""

    async def invoke(
        self,
        tool_name: str,
        args: dict[str, object],
        *,
        context: ExecutionContext,
        timeout_seconds: float,
    ) -> str: ...

    async def aclose(self) -> None: ...


class SandboxProtocol(Protocol):
    """Isolated runtime executing untrusted Python/shell code."""

    async def execute(
        self,
        language: str,
        code: str,
        *,
        timeout_seconds: int,
        tenant_id: str,
    ) -> SandboxResult: ...

    async def aclose(self) -> None: ...


class ApprovalCryptoProtocol(Protocol):
    """Asymmetric Ed25519 approval grant signing and single-use verification."""

    def sign_grant(
        self,
        *,
        approval_id: str,
        tenant_id: str,
        owner_id: str,
        turn_id: str,
        step_fingerprint: str,
        args_digest: str,
        tool_name: str,
        ttl_seconds: int,
    ) -> str: ...

    async def verify_and_consume(
        self,
        token: str,
        *,
        expected_tenant_id: str,
        expected_tool_name: str,
        expected_args_digest: str,
    ) -> dict[str, object]: ...
