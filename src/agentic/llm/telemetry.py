"""Per-run OpenTelemetry / Langfuse v4 generation span tracking for the LLM gateway."""

from __future__ import annotations

import contextlib
import logging
import threading
from datetime import UTC, datetime

from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from opentelemetry import trace

from src.agentic.core.config import Settings, is_strict_env
from src.agentic.core.execution_context import get_tool_execution_context
from src.agentic.observability.genai_conventions import set_genai_span_attributes

logger = logging.getLogger(__name__)

_MAX_OPEN_RUN_SPANS = 256


def serialize_chat_messages(messages: list[list[BaseMessage]]) -> list[dict[str, str]]:
    """Convert LangChain chat batches into Langfuse role/content dicts."""
    serialized: list[dict[str, str]] = []
    for batch in messages:
        for msg in batch:
            role = str(getattr(msg, "type", "user") or "user")
            if role == "human":
                role = "user"
            elif role == "ai":
                role = "assistant"
            serialized.append({"role": role, "content": str(msg.content)[:4096]})
    return serialized


def serialize_completions(response: LLMResult) -> list[dict[str, str]]:
    """Convert ``LLMResult`` generations into role/content dicts (dev-only)."""
    outputs: list[dict[str, str]] = []
    for gen_list in response.generations or []:
        for gen in gen_list:
            text = getattr(gen, "text", "") or ""
            msg = getattr(gen, "message", None)
            if not text and msg is not None:
                text = str(getattr(msg, "content", "") or "")
            outputs.append({"role": "assistant", "content": str(text)[:4096]})
    return outputs


def _hide_llm_io(settings: Settings) -> bool:
    return bool(getattr(settings, "otel_hide_llm_io", True)) or is_strict_env(settings)


class LLMRunSpanTracker:
    """Thread-safe tracker emitting one ``llm.chat`` child span per LLM invocation."""

    def __init__(self, model_alias: str) -> None:
        self.model_alias = model_alias
        self._lock = threading.Lock()
        self._spans_by_run: dict[str, trace.Span] = {}
        self._completion_start_by_run: dict[str, str] = {}
        self._messages_by_run: dict[str, list[dict[str, str]]] = {}

    def start(
        self,
        run_id: object,
        settings: Settings,
        *,
        prompts: list[str] | None = None,
        messages: list[list[BaseMessage]] | None = None,
    ) -> None:
        """Open a child ``llm.chat`` span attached to the current parent span."""
        key = str(run_id or "default")
        hide_io = _hide_llm_io(settings)
        input_messages: list[dict[str, str]] | None = None
        if not hide_io:
            if messages is not None:
                input_messages = serialize_chat_messages(messages)
            elif prompts is not None:
                input_messages = [{"role": "user", "content": p[:4096]} for p in prompts]

        new_span: trace.Span | None = None
        try:
            tracer = trace.get_tracer("agentic-llm")
            candidate = tracer.start_span("llm.chat")
            if candidate.is_recording():
                candidate.set_attribute("langfuse.observation.type", "generation")
                candidate.set_attribute("gen_ai.operation.name", "chat")
                candidate.set_attribute("gen_ai.provider.name", "openai")
                candidate.set_attribute("gen_ai.system", "openai")
                candidate.set_attribute("gen_ai.request.model", self.model_alias)
                candidate.set_attribute("langsmith.span.kind", "llm")
                new_span = candidate
            else:
                candidate.end()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:  # pragma: no cover
            logger.debug("LLM child span creation skipped: %s", exc)

        evicted_span: trace.Span | None = None
        with self._lock:
            stale_span = self._spans_by_run.pop(key, None)
            self._completion_start_by_run.pop(key, None)
            self._messages_by_run.pop(key, None)
            if new_span is not None:
                if len(self._spans_by_run) >= _MAX_OPEN_RUN_SPANS:
                    oldest_key = next(iter(self._spans_by_run))
                    evicted_span = self._spans_by_run.pop(oldest_key, None)
                    self._completion_start_by_run.pop(oldest_key, None)
                    self._messages_by_run.pop(oldest_key, None)
                self._spans_by_run[key] = new_span
            if input_messages:
                self._messages_by_run[key] = input_messages
        for span_to_close in (stale_span, evicted_span):
            if span_to_close is not None:
                with contextlib.suppress(RuntimeError, ValueError):
                    span_to_close.end()

    def record_first_token(self, run_id: object) -> None:
        """Capture ISO-8601 UTC completion start timestamp for streaming TTFT."""
        key = str(run_id or "default")
        with self._lock:
            if key not in self._completion_start_by_run:
                self._completion_start_by_run[key] = (
                    datetime.now(UTC).isoformat().replace("+00:00", "Z")
                )

    def _pop(
        self, run_id: object
    ) -> tuple[trace.Span | None, str | None, list[dict[str, str]] | None]:
        key = str(run_id or "default")
        with self._lock:
            span = self._spans_by_run.pop(key, None)
            completion_start = self._completion_start_by_run.pop(key, None)
            messages = self._messages_by_run.pop(key, None)
        return span, completion_start, messages

    def finish_success(
        self,
        run_id: object,
        *,
        settings: Settings,
        response: LLMResult,
        observed_model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float | None,
        fallback_used: bool,
    ) -> None:
        """Attach GenAI/Langfuse attributes to the run span and end it."""
        run_span, completion_start_time, input_messages = self._pop(run_id)
        try:
            hide_io = _hide_llm_io(settings)
            target_span = run_span if run_span is not None else trace.get_current_span()
            exec_ctx = get_tool_execution_context()
            completions = serialize_completions(response) if not hide_io else None
            set_genai_span_attributes(
                target_span,
                operation="chat",
                provider="openai",
                request_model=self.model_alias,
                response_model=observed_model or self.model_alias,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cost_usd=cost_usd,
                fallback_used=fallback_used,
                agent_name=exec_ctx.agent_name if exec_ctx is not None else None,
                user_id=exec_ctx.owner_id if exec_ctx is not None else None,
                tenant_id=exec_ctx.tenant_id if exec_ctx is not None else None,
                run_kind="llm",
                completion_start_time=completion_start_time,
                prompts=input_messages if not hide_io else None,
                completions=completions,
                settings=settings,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:  # pragma: no cover
            logger.debug("GenAI span attribute enrichment skipped: %s", exc)
        finally:
            if run_span is not None:
                with contextlib.suppress(RuntimeError, ValueError):
                    run_span.end()

    def finish_error(self, run_id: object, error: BaseException) -> None:
        """Mark the run span as ERROR and close it so no span leaks on failure."""
        run_span, _, _ = self._pop(run_id)
        if run_span is None:
            return
        try:
            err_type = type(error).__name__
            run_span.set_attribute("error.type", err_type)
            run_span.set_attribute("langfuse.observation.level", "ERROR")
            run_span.set_attribute("langfuse.observation.status_message", err_type)
            run_span.set_status(trace.StatusCode.ERROR, err_type)
        except (RuntimeError, TypeError, ValueError) as exc:  # pragma: no cover
            logger.debug("LLM error span update skipped: %s", exc)
        finally:
            with contextlib.suppress(RuntimeError, ValueError):
                run_span.end()
