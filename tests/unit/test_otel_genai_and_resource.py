"""Unit tests for OTel resource building, GenAI/Langfuse/LangSmith conventions,
and structured JSON log enrichment."""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock

import pytest

from src.agentic.core.config import Settings
from src.agentic.observability.genai_conventions import (
    hash_identifier,
    set_genai_span_attributes,
)
from src.agentic.observability.logging import JsonLogFormatter
from src.agentic.observability.tracing import build_otel_resource


def test_build_otel_resource_uses_env_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(environment="test", otel_service_name="fallback-svc", otel_service_version="2.3.4")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "agentic-rag-agent")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "cloud.region=ap-southeast-1,team=platform")
    resource = build_otel_resource(cfg)
    attrs = dict(resource.attributes)
    assert attrs["service.name"] == "agentic-rag-agent"
    assert attrs["service.namespace"] == "agentic-platform"
    assert attrs["service.version"] == "2.3.4"
    assert attrs["deployment.environment.name"] == "test"
    assert attrs["cloud.region"] == "ap-southeast-1"
    assert attrs["team"] == "platform"
    assert attrs["service.instance.id"]


def test_set_genai_span_attributes_hides_io_and_hashes_ids() -> None:
    span = MagicMock()
    span.is_recording.return_value = True
    captured: dict[str, object] = {}
    span.set_attribute.side_effect = lambda k, v: captured.__setitem__(k, v)

    strict_like_cfg = Settings(environment="test", otel_hide_llm_io=True)
    set_genai_span_attributes(
        span,
        operation="chat",
        provider="openai",
        request_model="reasoning-llm",
        response_model="Qwen2.5-72B-Instruct",
        input_tokens=120,
        output_tokens=45,
        cost_usd=0.0025,
        fallback_used=True,
        temperature=0.2,
        max_tokens=512,
        agent_name="rag_agent",
        user_id="alice@company.com",
        session_id="thread-secret-99",
        tenant_id="tenant-acme",
        tags=["rag", "prod"],
        run_kind="llm",
        prompts=[{"role": "user", "content": "secret SSN 123-45-6789"}],
        completions=[{"role": "assistant", "content": "private output"}],
        settings=strict_like_cfg,
    )

    assert captured["gen_ai.operation.name"] == "chat"
    assert captured["gen_ai.provider.name"] == "openai"
    assert captured["gen_ai.system"] == "openai"
    assert captured["gen_ai.request.model"] == "reasoning-llm"
    assert captured["gen_ai.response.model"] == "Qwen2.5-72B-Instruct"
    assert captured["gen_ai.usage.input_tokens"] == 120
    assert captured["gen_ai.usage.output_tokens"] == 45
    assert captured["gen_ai.usage.cost_usd"] == 0.0025
    assert captured["llm.fallback_used"] is True
    assert captured["agent.name"] == "rag_agent"
    assert captured["langfuse.observation.type"] == "generation"
    assert captured["langsmith.span.kind"] == "llm"
    assert captured["langfuse.user.id"] == hash_identifier("alice@company.com")
    assert "alice@company.com" not in str(captured["langfuse.user.id"])
    assert captured["langfuse.session.id"] == hash_identifier("thread-secret-99")
    assert captured["tenant.id_hash"] == hash_identifier("tenant-acme")
    assert captured["langfuse.tags"] == ["rag", "prod"]
    assert "gen_ai.input.messages" not in captured
    assert "gen_ai.output.messages" not in captured


def test_set_genai_span_attributes_redacts_when_io_enabled() -> None:
    span = MagicMock()
    span.is_recording.return_value = True
    captured: dict[str, object] = {}
    span.set_attribute.side_effect = lambda k, v: captured.__setitem__(k, v)

    dev_cfg = Settings(environment="development", otel_hide_llm_io=False)
    set_genai_span_attributes(
        span,
        prompts=[{"content": "contact alice@example.com", "api_key": "sk-secret"}],
        completions=[{"content": "ok"}],
        settings=dev_cfg,
    )
    assert "gen_ai.input.messages" in captured
    assert "sk-secret" not in str(captured["gen_ai.input.messages"])
    assert "alice@example.com" not in str(captured["gen_ai.input.messages"])
    assert "gen_ai.output.messages" in captured


def test_set_genai_span_attributes_noop_when_not_recording() -> None:
    span = MagicMock()
    span.is_recording.return_value = False
    set_genai_span_attributes(span, request_model="fast-llm")
    span.set_attribute.assert_not_called()


def test_json_log_formatter_includes_service_and_severity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "agentic-api")
    monkeypatch.setenv("ENVIRONMENT", "staging")
    record = logging.LogRecord(
        name="test.logger",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="boom",
        args=(),
        exc_info=None,
    )
    payload = json.loads(JsonLogFormatter().format(record))
    assert payload["service_name"] == "agentic-api"
    assert payload["environment"] == "staging"
    assert payload["severity_text"] == "ERROR"
    assert payload["severity_number"] == 17
    assert payload["level"] == "ERROR"
    assert payload["message"] == "boom"
    assert "request_id" in payload
    assert "trace_id" in payload
    assert "span_id" in payload
