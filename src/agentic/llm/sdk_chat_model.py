"""Strict-typed LangChain ``BaseChatModel`` backed by ``litellm.Router``.

Replaces the standalone HTTP Proxy ``ChatOpenAI`` client with in-process
``litellm.Router.completion`` / ``acompletion`` calls while preserving:
- SystemMessage invariance (never strips or reorders system prompts)
- Exact-match tenant/owner-scoped prompt caching for plain calls
- Per-call live ``ModelCircuitBreaker`` failover to ``llama-chat-backup``
- Streaming token usage + ``response_cost`` + fallback identity metadata
- ``bind_tools`` and ``with_structured_output`` (including ``llama-server`` CPU fallback)
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import Any, Literal, cast

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolCallChunk,
    ToolMessage,
)
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field, PrivateAttr

from src.agentic.core.retry_budget import get_retry_budget, try_consume_retry
from src.agentic.llm.router import RouterProtocol, get_router, is_backup_deployment

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_attr(obj: object, key: str, default: object = None) -> object:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _messages_to_openai(messages: Sequence[BaseMessage]) -> list[dict[str, object]]:
    """Convert LangChain messages into OpenAI-compatible dicts without reordering."""
    converted: list[dict[str, object]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            converted.append({"role": "system", "content": msg.content})
        elif isinstance(msg, HumanMessage):
            converted.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            item: dict[str, object] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {
                            "name": str(tc.get("name") or ""),
                            "arguments": (
                                tc["args"]
                                if isinstance(tc.get("args"), str)
                                else json.dumps(tc.get("args") or {})
                            ),
                        },
                    }
                    for idx, tc in enumerate(msg.tool_calls)
                ]
            converted.append(item)
        elif isinstance(msg, ToolMessage):
            tool_item: dict[str, object] = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": msg.content if isinstance(msg.content, str) else json.dumps(msg.content),
            }
            if msg.name:
                tool_item["name"] = msg.name
            converted.append(tool_item)
        elif isinstance(msg, ChatMessage):
            converted.append({"role": msg.role, "content": msg.content})
        else:
            converted.append({"role": "user", "content": str(msg.content)})
    return converted


def _parse_tool_calls(raw_calls: object) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        return parsed
    for call in raw_calls:
        fn = _extract_attr(call, "function")
        name = str(_extract_attr(fn, "name", "") or "")
        raw_args = _extract_attr(fn, "arguments", "{}") or "{}"
        args: dict[str, object]
        if isinstance(raw_args, Mapping):
            args = dict(raw_args)
        else:
            try:
                loaded = json.loads(str(raw_args))
                args = dict(loaded) if isinstance(loaded, Mapping) else {}
            except (TypeError, ValueError):
                args = {}
        call_id = _extract_attr(call, "id")
        parsed.append(
            ToolCall(
                name=name,
                args=args,
                id=str(call_id) if call_id is not None else None,
            )
        )
    return parsed


def _to_int(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, str)):
        return int(value)
    return 0


def _parse_usage(usage_obj: object) -> dict[str, int]:
    if usage_obj is None:
        return {}
    prompt = _to_int(_extract_attr(usage_obj, "prompt_tokens", 0))
    completion = _to_int(_extract_attr(usage_obj, "completion_tokens", 0))
    total = _to_int(_extract_attr(usage_obj, "total_tokens", prompt + completion))
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def _extract_hidden_info(response: object, requested_alias: str) -> dict[str, object]:
    hidden = _extract_attr(response, "_hidden_params", None)
    if not isinstance(hidden, Mapping):
        hidden = {}
    observed_model = str(
        _extract_attr(response, "model", "") or hidden.get("model") or ""
    ).strip()
    model_id = str(hidden.get("model_id") or "").strip()
    api_base = str(hidden.get("api_base") or "").strip()
    response_cost = hidden.get("response_cost")
    fallback_used = is_backup_deployment(
        requested_alias=requested_alias,
        observed_model=observed_model,
        api_base=api_base,
        model_id=model_id,
    )
    info: dict[str, object] = {
        "model_name": observed_model,
        "litellm_model_id": model_id,
        "litellm_api_base": api_base,
        "litellm_fallback_used": fallback_used,
    }
    if response_cost is not None:
        info["response_cost"] = response_cost
    return info


def _extract_json_payload(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return stripped
    fenced = _JSON_FENCE_RE.search(stripped)
    if fenced:
        return fenced.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _parse_structured_output(message: object, schema: type[BaseModel]) -> BaseModel:
    if isinstance(message, AIMessage) and message.tool_calls:
        first_args = message.tool_calls[0].get("args")
        if isinstance(first_args, Mapping):
            return schema.model_validate(first_args)
    raw = str(getattr(message, "content", message) or "")
    return schema.model_validate_json(_extract_json_payload(raw))


class LiteLLMRouterChatModel(BaseChatModel):
    """LangChain ``BaseChatModel`` routing through in-process ``litellm.Router``."""

    model_name: str
    temperature: float = 0.2
    streaming: bool = False
    stream_usage: bool = False
    request_timeout: float = 60.0
    max_tokens: int = 4096
    max_retries: int = 1
    default_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, object] = Field(default_factory=dict)
    model_kwargs: dict[str, object] = Field(default_factory=dict)

    _router_override: RouterProtocol | None = PrivateAttr(default=None)
    _cache_alias: str = PrivateAttr(default="")
    _cache_enabled: bool = PrivateAttr(default=True)
    _breaker_alias: str = PrivateAttr(default="")
    _spend_metadata_fn: Callable[[object], dict[str, object]] | None = PrivateAttr(default=None)
    _cache_messages_fn: Callable[[object], list[object] | None] | None = PrivateAttr(default=None)
    _breaker_apply_sync_fn: Callable[[dict[str, object]], dict[str, object]] | None = PrivateAttr(
        default=None
    )
    _breaker_apply_async_fn: Callable[[dict[str, object]], object] | None = PrivateAttr(
        default=None
    )
    _breaker_route_var: contextvars.ContextVar[tuple[int, str | None] | None] | None = PrivateAttr(
        default=None
    )

    @property
    def _llm_type(self) -> str:
        return "litellm-router"

    @property
    def _identifying_params(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "streaming": self.streaming,
        }

    def _get_router(self) -> RouterProtocol:
        if self._router_override is not None:
            return self._router_override
        return get_router()

    def _effective_retries(self) -> int:
        active_budget = get_retry_budget()
        if active_budget is None:
            return max(0, int(self.max_retries))
        return max(0, min(int(self.max_retries), int(active_budget.remaining)))

    def _build_request_payload(
        self,
        messages: Sequence[BaseMessage],
        *,
        stop: list[str] | None = None,
        stream: bool = False,
        **kwargs: object,
    ) -> dict[str, object]:
        merged_extra: dict[str, object] = dict(self.extra_body)
        caller_extra = kwargs.pop("extra_body", None)
        if isinstance(caller_extra, Mapping):
            merged_extra.update(caller_extra)
        if self._spend_metadata_fn is not None:
            merged_extra = self._spend_metadata_fn(merged_extra)

        call_model = str(kwargs.pop("model", None) or self.model_name)
        retries = _to_int(kwargs.pop("num_retries", self._effective_retries()))
        timeout = kwargs.pop("timeout", self.request_timeout)
        temperature = kwargs.pop("temperature", self.temperature)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)

        headers = dict(self.default_headers)
        extra_headers = kwargs.pop("extra_headers", None)
        if isinstance(extra_headers, Mapping):
            headers.update({str(k): str(v) for k, v in extra_headers.items()})

        payload: dict[str, object] = {
            **self.model_kwargs,
            "model": call_model,
            "messages": _messages_to_openai(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "num_retries": max(0, retries),
            "stream": stream,
        }
        if stream and self.stream_usage:
            payload.setdefault("stream_options", {"include_usage": True})
        if stop:
            payload["stop"] = list(stop)
        if headers:
            payload["extra_headers"] = headers
        metadata = merged_extra.get("metadata")
        if isinstance(metadata, Mapping):
            payload["metadata"] = dict(metadata)
        for key, value in kwargs.items():
            if value is not None:
                payload[key] = value
        return payload

    def _get_request_payload(
        self,
        input_: object,
        *,
        stop: list[str] | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        """Compatibility helper exposing the resolved outbound payload & spend metadata."""
        if isinstance(input_, list):
            messages: list[BaseMessage] = [
                m if isinstance(m, BaseMessage) else HumanMessage(content=str(m)) for m in input_
            ]
        elif isinstance(input_, str):
            messages = [HumanMessage(content=input_)]
        elif hasattr(input_, "to_messages"):
            messages = list(input_.to_messages())
        else:
            messages = [HumanMessage(content=str(input_))]
        payload = self._build_request_payload(messages, stop=stop, stream=False, **kwargs)
        merged_extra: dict[str, object] = dict(self.extra_body)
        if self._spend_metadata_fn is not None:
            merged_extra = self._spend_metadata_fn(merged_extra)
        payload["extra_body"] = merged_extra
        return payload

    def _charge_retry_budget(self, payload: Mapping[str, object]) -> None:
        retries = _to_int(payload.get("num_retries"))
        if retries > 0:
            try_consume_retry("llm")

    def _to_chat_result(self, response: object) -> ChatResult:
        raw_choices = _extract_attr(response, "choices", [])
        choices = list(raw_choices) if isinstance(raw_choices, Sequence) else []
        usage = _parse_usage(_extract_attr(response, "usage", None))
        info = _extract_hidden_info(response, self.model_name)
        if usage:
            info["token_usage"] = usage

        generations: list[ChatGeneration] = []
        for choice in choices:
            message = _extract_attr(choice, "message", {}) or {}
            content_obj = _extract_attr(message, "content", "")
            content = content_obj if isinstance(content_obj, str) else str(content_obj or "")
            tool_calls = _parse_tool_calls(_extract_attr(message, "tool_calls", None))
            finish_reason = _extract_attr(choice, "finish_reason", None)
            usage_meta: dict[str, int] | None = None
            if usage:
                usage_meta = {
                    "input_tokens": usage["prompt_tokens"],
                    "output_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                }
            ai_msg = AIMessage(
                content=content,
                tool_calls=tool_calls,
                response_metadata=dict(info),
                usage_metadata=cast(Any, usage_meta),
            )
            gen_info = dict(info)
            if finish_reason is not None:
                gen_info["finish_reason"] = finish_reason
            generations.append(ChatGeneration(message=ai_msg, generation_info=gen_info))

        return ChatResult(generations=generations, llm_output=dict(info))

    def _chunk_to_generation_chunk(self, chunk: object) -> ChatGenerationChunk | None:
        raw_choices = _extract_attr(chunk, "choices", [])
        choices = list(raw_choices) if isinstance(raw_choices, Sequence) else []
        usage = _parse_usage(_extract_attr(chunk, "usage", None))
        info = _extract_hidden_info(chunk, self.model_name)
        if usage:
            info["token_usage"] = usage

        if not choices:
            if not usage:
                return None
            return ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    response_metadata=dict(info),
                    usage_metadata=cast(
                        Any,
                        {
                            "input_tokens": usage["prompt_tokens"],
                            "output_tokens": usage["completion_tokens"],
                            "total_tokens": usage["total_tokens"],
                        },
                    ),
                ),
                generation_info=dict(info),
            )

        choice = choices[0]
        delta = _extract_attr(choice, "delta", {}) or {}
        content = str(_extract_attr(delta, "content", "") or "")
        raw_tc_deltas = _extract_attr(delta, "tool_calls", None)
        tc_chunks: list[ToolCallChunk] = []
        if isinstance(raw_tc_deltas, Sequence) and not isinstance(raw_tc_deltas, (str, bytes)):
            for tc_delta in raw_tc_deltas:
                fn = _extract_attr(tc_delta, "function", {}) or {}
                raw_name = _extract_attr(fn, "name", None)
                raw_args = _extract_attr(fn, "arguments", None)
                raw_id = _extract_attr(tc_delta, "id", None)
                raw_idx = _extract_attr(tc_delta, "index", None)
                tc_chunks.append(
                    ToolCallChunk(
                        name=str(raw_name) if raw_name is not None else None,
                        args=str(raw_args) if raw_args is not None else None,
                        id=str(raw_id) if raw_id is not None else None,
                        index=_to_int(raw_idx) if raw_idx is not None else None,
                    )
                )
        finish_reason = _extract_attr(choice, "finish_reason", None)
        gen_info = dict(info)
        if finish_reason is not None:
            gen_info["finish_reason"] = finish_reason
        usage_meta: dict[str, int] | None = None
        if usage:
            usage_meta = {
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
            }
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content=content,
                tool_call_chunks=tc_chunks,
                response_metadata=dict(info),
                usage_metadata=cast(Any, usage_meta),
            ),
            generation_info=gen_info,
        )

    def _merge_chunks(self, chunks: list[ChatGenerationChunk]) -> ChatResult:
        if not chunks:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])
        merged = chunks[0]
        for ch in chunks[1:]:
            merged = merged + ch
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=merged.message.content,
                        tool_calls=getattr(merged.message, "tool_calls", []),
                        response_metadata=dict(merged.message.response_metadata or {}),
                        usage_metadata=getattr(merged.message, "usage_metadata", None),
                    ),
                    generation_info=dict(merged.generation_info or {}),
                )
            ],
            llm_output=dict(merged.generation_info or {}),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        if self.streaming:
            return self._merge_chunks(
                list(self._stream(messages, stop=stop, run_manager=run_manager, **kwargs))
            )

        payload = self._build_request_payload(messages, stop=stop, stream=False, **kwargs)
        self._charge_retry_budget(payload)
        response = self._get_router().completion(**payload)
        return self._to_chat_result(response)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        if self.streaming:
            chunks: list[ChatGenerationChunk] = []
            async for chunk in self._astream(messages, stop=stop, run_manager=run_manager, **kwargs):
                chunks.append(chunk)
            return self._merge_chunks(chunks)

        payload = self._build_request_payload(messages, stop=stop, stream=False, **kwargs)
        self._charge_retry_budget(payload)
        response = await self._get_router().acompletion(**payload)
        return self._to_chat_result(response)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> Iterator[ChatGenerationChunk]:
        payload = self._build_request_payload(messages, stop=stop, stream=True, **kwargs)
        self._charge_retry_budget(payload)
        stream = cast(Iterator[object], self._get_router().completion(**payload))
        for raw_chunk in stream:
            gen_chunk = self._chunk_to_generation_chunk(raw_chunk)
            if gen_chunk is None:
                continue
            if run_manager is not None:
                run_manager.on_llm_new_token(
                    str(gen_chunk.message.content or ""),
                    chunk=gen_chunk,
                )
            yield gen_chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> AsyncIterator[ChatGenerationChunk]:
        payload = self._build_request_payload(messages, stop=stop, stream=True, **kwargs)
        self._charge_retry_budget(payload)
        stream = cast(AsyncIterator[object], await self._get_router().acompletion(**payload))
        async for raw_chunk in stream:
            gen_chunk = self._chunk_to_generation_chunk(raw_chunk)
            if gen_chunk is None:
                continue
            if run_manager is not None:
                await run_manager.on_llm_new_token(
                    str(gen_chunk.message.content or ""),
                    chunk=gen_chunk,
                )
            yield gen_chunk

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        bind_kwargs: dict[str, object] = {"tools": formatted_tools, **kwargs}
        if tool_choice is not None:
            bind_kwargs["tool_choice"] = tool_choice
        return cast(Runnable[LanguageModelInput, AIMessage], super().bind(**bind_kwargs))

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[Any],
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "json_schema",
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        is_pydantic = isinstance(schema, type) and issubclass(schema, BaseModel)
        if not is_pydantic:
            return super().with_structured_output(
                schema,
                method=method,
                include_raw=include_raw,
                **kwargs,
            )

        schema_cls = cast(type[BaseModel], schema)
        if method == "function_calling":
            tool = convert_to_openai_tool(schema_cls)
            fn_name = tool["function"]["name"]
            llm_runnable = self.bind(
                tools=[tool],
                tool_choice={"type": "function", "function": {"name": fn_name}},
                **kwargs,
            )
        else:
            json_schema = schema_cls.model_json_schema()
            response_format: dict[str, object] = (
                {"type": "json_object"}
                if method == "json_mode"
                else {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_cls.__name__,
                        "schema": json_schema,
                    },
                }
            )
            llm_runnable = self.bind(response_format=response_format, **kwargs)

        def _parse(msg: object) -> BaseModel:
            return _parse_structured_output(msg, schema_cls)

        parser_runnable = RunnableLambda(_parse)
        if include_raw:
            output_parser = PydanticOutputParser(pydantic_object=schema_cls)

            def _safe_parse(msg: object) -> dict[str, object]:
                try:
                    return {"raw": msg, "parsed": _parse(msg), "parsing_error": None}
                except Exception as exc:
                    try:
                        parsed = output_parser.parse(str(getattr(msg, "content", msg)))
                        return {"raw": msg, "parsed": parsed, "parsing_error": None}
                    except Exception:
                        return {"raw": msg, "parsed": None, "parsing_error": exc}

            return cast(
                Runnable[LanguageModelInput, dict[str, Any] | BaseModel],
                llm_runnable | RunnableLambda(_safe_parse),
            )

        chain: object = (
            RunnablePassthrough()
            | RunnableMap({"raw": llm_runnable})
            | RunnableLambda(itemgetter("raw"))
            | parser_runnable
        )
        return cast(Runnable[LanguageModelInput, dict[str, Any] | BaseModel], chain)


__all__ = ["LiteLLMRouterChatModel"]
