"""Policy-enforced LangChain BaseTool adapters binding RAGService and MCPClientManager."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from src.agentic.domain.citations import NO_CONTEXT_MARKER
from src.agentic.domain.context import ExecutionContext, get_execution_context
from src.agentic.domain.errors import (
    ApprovalDeniedError,
    ApprovalRequiredError,
    GuardrailViolationError,
)
from src.agentic.domain.models import AgentName, canonical_args_digest
from src.agentic.infrastructure.security.guardrails import GuardrailsService
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.security.redaction import fence_untrusted_content
from src.agentic.ports.tools import ToolExecutorProtocol

RAGSearchFn = Callable[[str, ExecutionContext, int], Awaitable[str]]


class _WebSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=500, description="Search query string.")


class _PolicySearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=1000, description="Internal policy question.")
    top_k: int = Field(default=6, ge=1, le=20)


class _RepoListInput(BaseModel):
    path: str = Field(default=".", max_length=512, description="Relative directory path.")


class _RepoReadInput(BaseModel):
    path: str = Field(min_length=1, max_length=512, description="Relative file path to read.")


class _RepoSearchInput(BaseModel):
    pattern: str = Field(min_length=1, max_length=200, description="Symbol or regex pattern.")
    path: str = Field(default=".", max_length=512, description="Relative directory path.")


class _RepoWriteInput(BaseModel):
    path: str = Field(min_length=1, max_length=512, description="Relative scratch file path.")
    content: str = Field(max_length=1_048_576, description="File content (UTF-8).")


class _CodeExecPythonInput(BaseModel):
    code: str = Field(min_length=1, max_length=65_536, description="Python code to execute in sandbox.")


class _CodeExecBashInput(BaseModel):
    command: str = Field(min_length=1, max_length=16_384, description="Shell command to execute in sandbox.")


def _require_ctx(agent_name: AgentName) -> ExecutionContext:
    ctx = get_execution_context()
    if ctx is None:
        raise RuntimeError(f"ExecutionContext must be bound before invoking {agent_name} tool.")
    return ctx


def _check_tool_guardrails(guardrails: GuardrailsService | None, args: dict[str, object]) -> None:
    if guardrails is None:
        return
    flags = guardrails.scan_tool_input(json.dumps(args, ensure_ascii=False, default=str))
    for flag in flags:
        if flag.blocked:
            raise GuardrailViolationError(flag.message, category=flag.category)


def _enforce_approval_gate(
    *,
    policy: PolicyManager,
    tool_name: str,
    args: dict[str, object],
    ctx: ExecutionContext,
    require_approval: bool,
) -> None:
    if not require_approval or not policy.is_approval_required(tool_name):
        return
    digest = canonical_args_digest(tool_name, args)
    if ctx.approval_grant_token or digest in ctx.approved_args_digests:
        return
    raise ApprovalRequiredError(
        tool_name,
        args,
        reason="policy_requires_approval",
        args_digest=digest,
    )


def _make_mcp_tool(
    *,
    name: str,
    description: str,
    args_schema: type[BaseModel],
    agent_name: AgentName,
    mcp_client: ToolExecutorProtocol,
    policy: PolicyManager,
    guardrails: GuardrailsService | None,
    require_approval: bool,
) -> BaseTool:
    async def _invoke(**kwargs: Any) -> str:
        ctx = _require_ctx(agent_name)
        args: dict[str, object] = dict(kwargs)
        if not policy.is_tool_allowed(agent_name, name):
            raise ApprovalDeniedError(f"Tool '{name}' is not allowlisted for agent '{agent_name}'.")
        _check_tool_guardrails(guardrails, args)
        _enforce_approval_gate(
            policy=policy,
            tool_name=name,
            args=args,
            ctx=ctx,
            require_approval=require_approval,
        )
        timeout = float(policy.get_tool_timeout(name))
        result = await mcp_client.invoke(name, args, context=ctx, timeout_seconds=timeout)
        if name == "web_search":
            return fence_untrusted_content(result, source="web_search")
        return result

    return StructuredTool.from_function(
        coroutine=_invoke,
        name=name,
        description=description,
        args_schema=args_schema,
    )


def build_agent_tools(
    agent_name: AgentName,
    *,
    policy: PolicyManager,
    mcp_client: ToolExecutorProtocol | None = None,
    rag_search: RAGSearchFn | None = None,
    guardrails: GuardrailsService | None = None,
    require_approval: bool = True,
    use_remote_mcp: bool = False,
) -> list[BaseTool]:
    """Build policy-filtered LangChain tools for a sub-agent (never exposes unauthorized tools)."""
    allowed = set(policy.get_agent_tools(agent_name))
    tools: list[BaseTool] = []

    if agent_name == "rag" and "search_policy" in allowed and rag_search is not None:
        async def _search_policy(query: str, top_k: int = 6) -> str:
            ctx = _require_ctx("rag")
            text = await rag_search(query, ctx, top_k)
            if not text.strip():
                return NO_CONTEXT_MARKER
            return text

        tools.append(
            StructuredTool.from_function(
                coroutine=_search_policy,
                name="search_policy",
                description="Search internal enterprise documentation and policies with ACL filtering.",
                args_schema=_PolicySearchInput,
            )
        )

    if mcp_client is None or not use_remote_mcp:
        return tools

    mcp_specs: dict[str, tuple[str, type[BaseModel]]] = {
        "web_search": ("Search external web sources for up-to-date facts.", _WebSearchInput),
        "repo_list_files": ("List files inside the authorized repository workspace.", _RepoListInput),
        "repo_read_file": ("Read text contents of an allowed repository file.", _RepoReadInput),
        "repo_search_symbol": ("Search code symbols or regex patterns across the workspace.", _RepoSearchInput),
        "repo_write_file": ("Write a file into the tenant scratch workspace (requires HITL approval).", _RepoWriteInput),
        "code_exec_python": ("Execute Python code inside an isolated gVisor sandbox (requires HITL approval).", _CodeExecPythonInput),
        "code_exec_bash": ("Execute shell command inside an isolated gVisor sandbox (requires HITL approval).", _CodeExecBashInput),
    }
    for tool_name, (desc, schema) in mcp_specs.items():
        if tool_name in allowed:
            tools.append(
                _make_mcp_tool(
                    name=tool_name,
                    description=desc,
                    args_schema=schema,
                    agent_name=agent_name,
                    mcp_client=mcp_client,
                    policy=policy,
                    guardrails=guardrails,
                    require_approval=require_approval,
                )
            )
    return tools
