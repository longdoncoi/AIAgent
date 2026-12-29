"""Standardized OpenTelemetry GenAI, Langfuse, and LangSmith span attributes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from opentelemetry import trace

from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.observability.langsmith_tracer import redact_trace_payload

_SPAN_KIND_TO_LANGFUSE = {
    "llm": "generation",
    "embedding": "generation",
    "retriever": "retriever",
    "tool": "tool",
    "agent": "agent",
    "chain": "chain",
    "prompt": "span",
    "parser": "span",
}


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
    prompts: Any | None = None,
    completions: Any | None = None,
    settings: Settings | None = None,
) -> None:
    """Attach vendor-neutral ``gen_ai.*`` plus Langfuse/LangSmith span attributes.

    User/session/tenant IDs are SHA-256 hashed so raw identifiers never leak to
    external SaaS backends. Prompt/completion payloads are suppressed whenever
    ``otel_hide_llm_io`` is enabled (always forced on in staging/production).
    """
    if span is None or not span.is_recording():
        return

    cfg = settings or get_settings()
    hide_io = bool(getattr(cfg, "otel_hide_llm_io", True)) or is_strict_env(cfg)

    normalized_kind = run_kind.strip().lower()
    span.set_attribute("gen_ai.operation.name", operation)
    span.set_attribute("gen_ai.provider.name", provider)
    span.set_attribute("gen_ai.system", provider)
    span.set_attribute("langsmith.span.kind", normalized_kind)
    span.set_attribute(
        "langfuse.observation.type",
        _SPAN_KIND_TO_LANGFUSE.get(normalized_kind, "span"),
    )

    if request_model:
        span.set_attribute("gen_ai.request.model", request_model)
    if response_model:
        span.set_attribute("gen_ai.response.model", response_model)
    if input_tokens is not None and input_tokens >= 0:
        span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
    if output_tokens is not None and output_tokens >= 0:
        span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
    if cost_usd is not None and cost_usd >= 0.0:
        span.set_attribute("gen_ai.usage.cost_usd", float(cost_usd))
    if fallback_used is not None:
        span.set_attribute("llm.fallback_used", bool(fallback_used))
    if agent_name:
        span.set_attribute("agent.name", str(agent_name))

    invocation_params: dict[str, Any] = {}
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

    if tags:
        span.set_attribute("langfuse.tags", [str(tag) for tag in tags if str(tag).strip()])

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
