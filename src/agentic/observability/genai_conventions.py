"""Standardized OpenTelemetry GenAI, Langfuse, and LangSmith span attributes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token

from opentelemetry import trace
from opentelemetry.sdk.trace import Span, SpanProcessor

from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.observability.langsmith_tracer import redact_trace_payload

_SPAN_KIND_TO_LANGFUSE = {
    "llm": "generation",
    "embedding": "embedding",
    "retriever": "retriever",
    "tool": "tool",
    "agent": "agent",
    "chain": "chain",
    "guardrail": "guardrail",
    "evaluator": "evaluator",
    "prompt": "span",
    "parser": "span",
}

_VALID_LANGFUSE_OBS_TYPES = frozenset(_SPAN_KIND_TO_LANGFUSE.values()) | {"event", "span"}
_RESERVED_META_SEGMENTS = frozenset({"__proto__", "constructor", "prototype"})

_trace_attrs_var: ContextVar[dict[str, str | tuple[str, ...]] | None] = ContextVar(
    "langfuse_trace_attributes", default=None
)


def _safe_metadata_key(raw_key: str) -> str | None:
    """Return a Langfuse-safe metadata key or None if empty or reserved."""
    cleaned = str(raw_key or "").strip()
    if not cleaned:
        return None
    segments = {seg.strip() for seg in cleaned.split(".") if seg.strip()}
    if segments & _RESERVED_META_SEGMENTS:
        return None
    return cleaned


def _build_trace_context_attrs(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    tenant_id: str | None = None,
    department: str | None = None,
    agent_name: str | None = None,
    trace_name: str | None = None,
    tags: Sequence[str] | None = None,
) -> dict[str, str | tuple[str, ...]]:
    """Build PII-safe trace-level attributes suitable for every span in a trace."""
    attrs: dict[str, str | tuple[str, ...]] = {}
    user_hash = hash_identifier(user_id)
    if user_hash:
        attrs["langfuse.user.id"] = user_hash
    session_hash = hash_identifier(session_id)
    if session_hash:
        attrs["langfuse.session.id"] = session_hash
        attrs["gen_ai.conversation.id"] = session_hash
    tenant_hash = hash_identifier(tenant_id)
    if tenant_hash:
        attrs["tenant.id_hash"] = tenant_hash
        attrs["langfuse.trace.metadata.tenant_id_hash"] = tenant_hash
    if department and str(department).strip():
        attrs["langfuse.trace.metadata.department"] = str(department).strip()[:64]
    if agent_name and str(agent_name).strip():
        attrs["langfuse.trace.metadata.agent_name"] = str(agent_name).strip()[:64]
    if trace_name and str(trace_name).strip():
        attrs["langfuse.trace.name"] = str(trace_name).strip()[:128]
    if tags:
        clean_tags = tuple(str(tag).strip() for tag in tags if str(tag).strip())
        if clean_tags:
            attrs["langfuse.trace.tags"] = clean_tags
    return attrs


def apply_langfuse_context_to_span(span: trace.Span | None) -> None:
    """Stamp active process-local Langfuse trace attributes onto ``span``."""
    if span is None or not span.is_recording():
        return
    current = _trace_attrs_var.get()
    if not current:
        return
    for key, value in current.items():
        if isinstance(value, tuple):
            span.set_attribute(key, list(value))
        else:
            span.set_attribute(key, value)


@contextmanager
def langfuse_trace_context(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    tenant_id: str | None = None,
    department: str | None = None,
    agent_name: str | None = None,
    trace_name: str | None = None,
    tags: Sequence[str] | None = None,
    stamp_current_span: bool = True,
) -> Iterator[dict[str, str | tuple[str, ...]]]:
    """Propagate PII-safe Langfuse v4 trace attributes to every local span.

    Uses a process-local ``ContextVar`` instead of W3C Baggage so tenant/user
    attributes are never transmitted in outbound headers to third-party APIs.
    """
    existing = dict(_trace_attrs_var.get() or {})
    updates = _build_trace_context_attrs(
        user_id=user_id,
        session_id=session_id,
        tenant_id=tenant_id,
        department=department,
        agent_name=agent_name,
        trace_name=trace_name,
        tags=tags,
    )
    merged = {**existing, **updates}
    token: Token[dict[str, str | tuple[str, ...]] | None] = _trace_attrs_var.set(merged)
    try:
        if stamp_current_span:
            apply_langfuse_context_to_span(trace.get_current_span())
        yield merged
    finally:
        with suppress(ValueError, RuntimeError):
            _trace_attrs_var.reset(token)


class LangfuseContextSpanProcessor(SpanProcessor):
    """Copy active PII-safe Langfuse context and environment tags to every span."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    def on_start(self, span: Span, parent_context: object | None = None) -> None:
        if not span.is_recording():
            return
        cfg = self._settings or get_settings()
        env = str(getattr(cfg, "environment", "") or "").strip()
        version = str(getattr(cfg, "otel_service_version", "") or "").strip()
        if env:
            span.set_attribute("langfuse.environment", env)
        if version:
            span.set_attribute("langfuse.version", version)
        apply_langfuse_context_to_span(span)

    def on_end(self, span: object) -> None:  # pragma: no cover - no-op processor
        return

    def shutdown(self) -> None:  # pragma: no cover - no-op processor
        return

    def force_flush(self, timeout_millis: int = 30000) -> bool:  # pragma: no cover
        return True


def hash_identifier(value: str | None) -> str | None:
    """Return a deterministic short SHA-256 digest for PII-safe trace correlation."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def set_genai_span_attributes(
    span: trace.Span | None,
    *,
    operation: str = "chat",
    provider: str = "openai",
    request_model: str | None = None,
    response_model: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
    fallback_used: bool | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    agent_name: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    tenant_id: str | None = None,
    tags: Sequence[str] | None = None,
    run_kind: str = "llm",
    observation_type: str | None = None,
    completion_start_time: str | None = None,
    observation_metadata: Mapping[str, object] | None = None,
    prompts: object | None = None,
    completions: object | None = None,
    settings: Settings | None = None,
) -> None:
    """Attach vendor-neutral ``gen_ai.*`` plus Langfuse v4/LangSmith span attributes.

    User/session/tenant IDs are SHA-256 hashed so raw identifiers never leak to
    external SaaS backends. Prompt/completion payloads are suppressed whenever
    ``otel_hide_llm_io`` is enabled (always forced on in staging/production).
    """
    if span is None or not span.is_recording():
        return

    cfg = settings or get_settings()
    hide_io = bool(getattr(cfg, "otel_hide_llm_io", True)) or is_strict_env(cfg)

    apply_langfuse_context_to_span(span)

    normalized_kind = run_kind.strip().lower()
    resolved_obs_type = (
        observation_type.strip().lower()
        if observation_type and observation_type.strip().lower() in _VALID_LANGFUSE_OBS_TYPES
        else _SPAN_KIND_TO_LANGFUSE.get(normalized_kind, "span")
    )
    span.set_attribute("gen_ai.operation.name", operation)
    span.set_attribute("gen_ai.provider.name", provider)
    span.set_attribute("gen_ai.system", provider)
    span.set_attribute("langsmith.span.kind", normalized_kind)
    span.set_attribute("langfuse.observation.type", resolved_obs_type)

    env = str(getattr(cfg, "environment", "") or "").strip()
    version = str(getattr(cfg, "otel_service_version", "") or "").strip()
    if env:
        span.set_attribute("langfuse.environment", env)
    if version:
        span.set_attribute("langfuse.version", version)

    if request_model:
        span.set_attribute("gen_ai.request.model", request_model)
    if response_model:
        span.set_attribute("gen_ai.response.model", response_model)
    if input_tokens is not None and input_tokens >= 0:
        span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
    if output_tokens is not None and output_tokens >= 0:
        span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
    if cost_usd is not None and cost_usd >= 0.0:
        cost_val = float(cost_usd)
        span.set_attribute("gen_ai.usage.cost_usd", cost_val)
        span.set_attribute("gen_ai.usage.cost", cost_val)
    if fallback_used is not None:
        span.set_attribute("llm.fallback_used", bool(fallback_used))
        span.set_attribute(
            "langfuse.observation.metadata.fallback_used",
            "true" if fallback_used else "false",
        )
    if agent_name:
        clean_agent = str(agent_name)
        span.set_attribute("agent.name", clean_agent)
        span.set_attribute("langfuse.observation.metadata.agent_name", clean_agent[:64])
    if completion_start_time:
        span.set_attribute(
            "langfuse.observation.completion_start_time", str(completion_start_time)
        )

    invocation_params: dict[str, float | int] = {}
    if temperature is not None:
        span.set_attribute("gen_ai.request.temperature", float(temperature))
        invocation_params["temperature"] = float(temperature)
    if max_tokens is not None:
        span.set_attribute("gen_ai.request.max_tokens", int(max_tokens))
        invocation_params["max_tokens"] = int(max_tokens)
    if invocation_params:
        span.set_attribute("llm.invocation_parameters", json.dumps(invocation_params))

    user_hash = hash_identifier(user_id)
    if user_hash:
        span.set_attribute("langfuse.user.id", user_hash)
    session_hash = hash_identifier(session_id)
    if session_hash:
        span.set_attribute("langfuse.session.id", session_hash)
        span.set_attribute("gen_ai.conversation.id", session_hash)
    tenant_hash = hash_identifier(tenant_id)
    if tenant_hash:
        span.set_attribute("tenant.id_hash", tenant_hash)
        span.set_attribute("langfuse.trace.metadata.tenant_id_hash", tenant_hash)

    if tags:
        clean_tags = [str(tag).strip() for tag in tags if str(tag).strip()]
        if clean_tags:
            span.set_attribute("langfuse.trace.tags", clean_tags)

    if observation_metadata:
        for raw_key, raw_val in observation_metadata.items():
            safe_key = _safe_metadata_key(raw_key)
            if safe_key is None or raw_val is None:
                continue
            cleaned_val = redact_trace_payload(str(raw_val))
            span.set_attribute(
                f"langfuse.observation.metadata.{safe_key}",
                str(cleaned_val)[:512],
            )

    if not hide_io:
        if prompts is not None:
            safe_prompts = redact_trace_payload(prompts)
            span.set_attribute(
                "gen_ai.input.messages",
                json.dumps(safe_prompts, ensure_ascii=False, default=str)[:4096],
            )
        if completions is not None:
            safe_completions = redact_trace_payload(completions)
            span.set_attribute(
                "gen_ai.output.messages",
                json.dumps(safe_completions, ensure_ascii=False, default=str)[:4096],
            )
