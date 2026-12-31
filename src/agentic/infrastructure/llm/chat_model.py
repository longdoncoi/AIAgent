"""Minimal strict-typed LangChain BaseChatModel adapter over litellm.Router (live streaming)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


def _to_openai_messages(messages: Sequence[BaseMessage]) -> list[dict[str, object]]:
    role_map = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
    out: list[dict[str, object]] = []
    for msg in messages:
        role = role_map.get(msg.type, "user")
        out.append({"role": role, "content": str(msg.content)})
    return out


class LiteLLMRouterChatModel(BaseChatModel):
    """Thin streaming BaseChatModel delegating directly to the managed litellm.Router."""

    model_alias: str
    router: Any
    temperature: float = 0.0
    max_tokens: int = 4096

    @property
    def _llm_type(self) -> str:
        return "litellm-router"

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
        response = await self.router.acompletion(
            model=self.model_alias,
            messages=_to_openai_messages(messages),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stop=stop,
        )
        text = str(response.choices[0].message.content or "")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        stream = await self.router.acompletion(
            model=self.model_alias,
            messages=_to_openai_messages(messages),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
            stop=stop,
        )
        async for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            piece = getattr(delta, "content", None) if delta is not None else None
            if piece:
                yield ChatGenerationChunk(message=AIMessageChunk(content=str(piece)))
