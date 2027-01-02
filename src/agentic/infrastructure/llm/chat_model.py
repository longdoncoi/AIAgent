"""Minimal strict-typed LangChain BaseChatModel adapter over litellm.Router with tool calling."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolCall, ToolMessage
from langchain_core.messages.tool import ToolCallChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool


def _parse_tool_args(raw_args: object) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return dict(parsed)
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {}


def _to_openai_messages(messages: Sequence[BaseMessage]) -> list[dict[str, object]]:
    role_map = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
    out: list[dict[str, object]] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg.tool_call_id),
                    "content": str(msg.content),
                }
            )
            continue
        if isinstance(msg, AIMessage) and msg.tool_calls:
            openai_calls = [
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(tc.get("name", "")),
                        "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                    },
                }
                for idx, tc in enumerate(msg.tool_calls)
            ]
            entry: dict[str, object] = {
                "role": "assistant",
                "content": str(msg.content) if msg.content else None,
                "tool_calls": openai_calls,
            }
            out.append(entry)
            continue
        role = role_map.get(msg.type, "user")
        out.append({"role": role, "content": str(msg.content)})
    return out


def _extract_tool_calls(message: Any) -> list[ToolCall]:
    raw_calls = getattr(message, "tool_calls", None) or []
    parsed: list[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        fn = getattr(tc, "function", None)
        if fn is None and isinstance(tc, dict):
            fn = tc.get("function")
            call_id = str(tc.get("id") or f"call_{idx}")
        else:
            call_id = str(getattr(tc, "id", None) or f"call_{idx}")
        if fn is None:
            continue
        name = str(fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", ""))
        args_raw = fn.get("arguments", "") if isinstance(fn, dict) else getattr(fn, "arguments", "")
        if name:
            parsed.append(ToolCall(name=name, args=_parse_tool_args(args_raw), id=call_id))
    return parsed


class LiteLLMRouterChatModel(BaseChatModel):
    """Thin streaming BaseChatModel delegating directly to the managed litellm.Router."""

    model_alias: str
    router: Any
    temperature: float = 0.0
    max_tokens: int = 4096
    bound_tools: tuple[dict[str, Any], ...] = ()
    bound_tool_choice: str | dict[str, Any] | None = None

    @property
    def _llm_type(self) -> str:
        return "litellm-router"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        del kwargs
        schemas = tuple(convert_to_openai_tool(tool) for tool in tools)
        return self.model_copy(update={"bound_tools": schemas, "bound_tool_choice": tool_choice})

    def _call_kwargs(self, stop: list[str] | None, *, stream: bool) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model_alias,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stop": stop,
        }
        if stream:
            params["stream"] = True
        if self.bound_tools:
            params["tools"] = list(self.bound_tools)
            if self.bound_tool_choice is not None:
                params["tool_choice"] = self.bound_tool_choice
        return params

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use async invocation (ainvoke/astream_events).")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del run_manager, kwargs
        params = self._call_kwargs(stop, stream=False)
        params["messages"] = _to_openai_messages(messages)
        response = await self.router.acompletion(**params)
        message = response.choices[0].message
        text = str(getattr(message, "content", None) or "")
        tool_calls = _extract_tool_calls(message)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=text, tool_calls=tool_calls))]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del run_manager, kwargs
        params = self._call_kwargs(stop, stream=True)
        params["messages"] = _to_openai_messages(messages)
        stream = await self.router.acompletion(**params)
        async for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            piece = getattr(delta, "content", None)
            raw_tool_deltas = getattr(delta, "tool_calls", None) or []
            tc_chunks: list[ToolCallChunk] = []
            for item in raw_tool_deltas:
                idx = int(getattr(item, "index", 0) or 0)
                fn = getattr(item, "function", None)
                tc_id = getattr(item, "id", None)
                fn_name = getattr(fn, "name", None) if fn is not None else None
                fn_args = getattr(fn, "arguments", None) if fn is not None else None
                tc_chunks.append(
                    ToolCallChunk(
                        name=str(fn_name) if fn_name else None,
                        args=str(fn_args) if fn_args else "",
                        id=str(tc_id) if tc_id else None,
                        index=idx,
                    )
                )
            if piece or tc_chunks:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=str(piece) if piece else "",
                        tool_call_chunks=tc_chunks,
                    )
                )
