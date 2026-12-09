"""Reusable ReAct graph builder for all L3 Sub-Agents."""

import logging
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphInterrupt

from src.agentic.core.errors import GuardrailViolation, ToolCallApprovalRequired

logger = logging.getLogger(__name__)


def _handle_react_tool_error(exc: Exception) -> str:
    """Propagate security/HITL/interrupt control-flow exceptions instead of masking them."""
    if isinstance(
        exc,
        (
            ToolCallApprovalRequired,
            PermissionError,
            GuardrailViolation,
            GraphInterrupt,
        ),
    ):
        raise exc
    return f"Tool execution failed: {exc}"


class _ReactToolErrorMiddleware(AgentMiddleware[Any, Any]):
    """Intercepts tool execution errors while re-raising HITL/security exceptions."""

    def wrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Any],
    ) -> Any:
        try:
            return handler(request)
        except Exception as exc:
            msg = _handle_react_tool_error(exc)
            return ToolMessage(
                content=msg,
                tool_call_id=str(request.tool_call.get("id") or ""),
                name=str(request.tool_call.get("name") or ""),
                status="error",
            )

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        try:
            return await handler(request)
        except Exception as exc:
            msg = _handle_react_tool_error(exc)
            return ToolMessage(
                content=msg,
                tool_call_id=str(request.tool_call.get("id") or ""),
                name=str(request.tool_call.get("name") or ""),
                status="error",
            )


def load_prompt_file(prompt_path: Path) -> str:
    """Reads prompt template from markdown file."""
    if prompt_path.exists():
        try:
            with open(prompt_path, encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            logger.warning(f"Could not read prompt from {prompt_path}: {e}")
    return "You are an AI assistant."


def build_react_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    prompt: str | Path | None = None,
) -> Any:
    """Constructs a compiled LangGraph ReAct agent loop with bound tools and system prompt."""
    system_prompt = ""
    if isinstance(prompt, Path):
        system_prompt = load_prompt_file(prompt)
    elif isinstance(prompt, str):
        system_prompt = prompt

    tool_list = list(tools)
    middleware = (_ReactToolErrorMiddleware(),) if tool_list else ()
    return create_agent(
        model=model,
        tools=tool_list,
        system_prompt=system_prompt or None,
        middleware=middleware,
    )
