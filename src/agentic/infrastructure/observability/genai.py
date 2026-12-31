"""OpenTelemetry GenAI semantic conventions + Langfuse span processor."""

from __future__ import annotations

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from src.agentic.domain.config import ObservabilityConfig
from src.agentic.domain.context import get_execution_context


class GenAIContextSpanProcessor(SpanProcessor):
    """Attach tenant/user/request/turn metadata and enforce OTEL_HIDE_LLM_IO."""

    def __init__(self, config: ObservabilityConfig, *, strict: bool) -> None:
        self._hide_io = bool(config.otel_hide_llm_io or strict)
        self._langfuse_enabled = bool(config.langfuse_enabled)

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        ctx = get_execution_context()
        if ctx is None:
            return
        span.set_attribute("agentic.request_id", ctx.request_id)
        span.set_attribute("agentic.turn_id", ctx.turn_id)
        span.set_attribute("agentic.tenant_id", ctx.tenant_id)
        if self._langfuse_enabled:
            span.set_attribute("langfuse.user.id", ctx.owner_id)
            span.set_attribute("langfuse.session.id", ctx.thread_id)
            span.set_attribute("langfuse.trace.metadata.tenant_id", ctx.tenant_id)

    def on_end(self, span: ReadableSpan) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def shutdown(self) -> None:
        return None

    @property
    def hide_io(self) -> bool:
        return self._hide_io


def attach_genai_attributes(
    span: Span,
    *,
    operation: str,
    model_request: str,
    model_response: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float | None = None,
    fallback_used: bool = False,
    hide_io: bool = True,
    input_text: str | None = None,
    output_text: str | None = None,
) -> None:
    """Populate standard OTel GenAI & Langfuse v4 attributes on a span."""
    if not span.is_recording():
        return
    span.set_attribute("gen_ai.operation.name", operation)
    span.set_attribute("gen_ai.request.model", model_request)
    if model_response:
        span.set_attribute("gen_ai.response.model", model_response)
    if input_tokens:
        span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
    if output_tokens:
        span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
    if cost_usd is not None:
        span.set_attribute("langfuse.observation.cost_usd", float(cost_usd))
    if fallback_used:
        span.set_attribute("agentic.llm.fallback_used", True)
    if not hide_io:
        if input_text:
            span.set_attribute("gen_ai.input.messages", input_text[:4096])
        if output_text:
            span.set_attribute("gen_ai.output.messages", output_text[:4096])
