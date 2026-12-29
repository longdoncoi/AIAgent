"""Unit tests for OTel resource building, GenAI/Langfuse/LangSmith conventions,
and structured JSON log enrichment."""

from __future__ import annotations

import json
import logging
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from src.agentic.core.config import Settings
from src.agentic.observability import tracing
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


def test_parse_resource_attributes_skips_malformed_and_blank_pairs() -> None:
    parsed = tracing._parse_resource_attributes("bad,empty=,=noval, ,team=platform")
    assert parsed == {"team": "platform"}


def test_configure_and_shutdown_otlp_logs_and_metrics_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = logging.getLogger()
    existing_handlers = list(root.handlers)
    monkeypatch.setattr(tracing, "_otlp_logger_provider", None)
    monkeypatch.setattr(tracing, "_otlp_log_handler", None)
    monkeypatch.setattr(tracing, "_otlp_meter_provider", None)

    resource = build_otel_resource(Settings(environment="test"))
    no_endpoint = Settings(
        environment="test",
        otel_logs_exporter_enabled=True,
        otel_metrics_exporter_enabled=True,
        otel_exporter_otlp_endpoint="",
    )
    tracing._configure_otlp_logs(no_endpoint, resource)
    tracing._configure_otlp_metrics(no_endpoint, resource)
    assert tracing._otlp_logger_provider is None
    assert tracing._otlp_meter_provider is None

    enabled_cfg = Settings(
        environment="test",
        otel_logs_exporter_enabled=True,
        otel_metrics_exporter_enabled=True,
        otel_exporter_otlp_endpoint="http://otel-collector-svc:4317",
    )

    fake_log_provider = MagicMock()
    fake_log_handler = logging.NullHandler()
    fake_logs_mod = types.ModuleType("opentelemetry._logs")
    fake_logs_mod.set_logger_provider = MagicMock()  # type: ignore[attr-defined]
    fake_log_exp_mod = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc._log_exporter")
    fake_log_exp_mod.OTLPLogExporter = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    fake_sdk_logs_mod = types.ModuleType("opentelemetry.sdk._logs")
    fake_sdk_logs_mod.LoggerProvider = MagicMock(return_value=fake_log_provider)  # type: ignore[attr-defined]
    fake_sdk_logs_mod.LoggingHandler = MagicMock(return_value=fake_log_handler)  # type: ignore[attr-defined]
    fake_sdk_logs_exp_mod = types.ModuleType("opentelemetry.sdk._logs.export")
    fake_sdk_logs_exp_mod.BatchLogRecordProcessor = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

    fake_meter_provider = MagicMock()
    fake_metrics_mod = types.ModuleType("opentelemetry.metrics")
    fake_metrics_mod.set_meter_provider = MagicMock()  # type: ignore[attr-defined]
    fake_metric_exp_mod = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.metric_exporter")
    fake_metric_exp_mod.OTLPMetricExporter = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    fake_sdk_metrics_mod = types.ModuleType("opentelemetry.sdk.metrics")
    fake_sdk_metrics_mod.MeterProvider = MagicMock(return_value=fake_meter_provider)  # type: ignore[attr-defined]
    fake_sdk_metrics_exp_mod = types.ModuleType("opentelemetry.sdk.metrics.export")
    fake_sdk_metrics_exp_mod.PeriodicExportingMetricReader = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

    for name, mod in (
        ("opentelemetry._logs", fake_logs_mod),
        ("opentelemetry.exporter.otlp.proto.grpc._log_exporter", fake_log_exp_mod),
        ("opentelemetry.sdk._logs", fake_sdk_logs_mod),
        ("opentelemetry.sdk._logs.export", fake_sdk_logs_exp_mod),
        ("opentelemetry.metrics", fake_metrics_mod),
        ("opentelemetry.exporter.otlp.proto.grpc.metric_exporter", fake_metric_exp_mod),
        ("opentelemetry.sdk.metrics", fake_sdk_metrics_mod),
        ("opentelemetry.sdk.metrics.export", fake_sdk_metrics_exp_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    try:
        tracing._configure_otlp_logs(enabled_cfg, resource)
        tracing._configure_otlp_metrics(enabled_cfg, resource)
        assert tracing._otlp_logger_provider is fake_log_provider
        assert tracing._otlp_log_handler is fake_log_handler
        assert tracing._otlp_meter_provider is fake_meter_provider
        assert fake_log_handler in root.handlers

        with patch.object(tracing.trace, "get_tracer_provider", return_value=object()):
            assert tracing.shutdown_tracing() is False
        assert fake_log_handler not in root.handlers
        fake_log_provider.force_flush.assert_called_once()
        fake_log_provider.shutdown.assert_called_once()
        fake_meter_provider.force_flush.assert_called_once()
        fake_meter_provider.shutdown.assert_called_once()
        assert tracing._otlp_logger_provider is None
        assert tracing._otlp_log_handler is None
        assert tracing._otlp_meter_provider is None
    finally:
        root.handlers[:] = existing_handlers


def test_otlp_logs_metrics_errors_and_strict_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resource = build_otel_resource(Settings(environment="test"))
    cfg = Settings(
        environment="test",
        otel_logs_exporter_enabled=True,
        otel_metrics_exporter_enabled=True,
        otel_exporter_otlp_endpoint="http://otel-collector-svc:4317",
    )
    monkeypatch.setattr(tracing, "_otlp_logger_provider", None)
    monkeypatch.setattr(tracing, "_otlp_log_handler", None)
    monkeypatch.setattr(tracing, "_otlp_meter_provider", None)

    broken_log_exp = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc._log_exporter")
    broken_log_exp.OTLPLogExporter = MagicMock(side_effect=RuntimeError("log boom"))  # type: ignore[attr-defined]
    broken_metric_exp = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.metric_exporter")
    broken_metric_exp.OTLPMetricExporter = MagicMock(side_effect=RuntimeError("metric boom"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.grpc._log_exporter", broken_log_exp)
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.grpc.metric_exporter", broken_metric_exp)

    tracing._configure_otlp_logs(cfg, resource)
    tracing._configure_otlp_metrics(cfg, resource)
    assert tracing._otlp_logger_provider is None
    assert tracing._otlp_meter_provider is None

    failing_logger = MagicMock()
    failing_logger.force_flush.side_effect = RuntimeError("flush log fail")
    failing_meter = MagicMock()
    failing_meter.force_flush.side_effect = RuntimeError("flush meter fail")
    monkeypatch.setattr(tracing, "_otlp_logger_provider", failing_logger)
    monkeypatch.setattr(tracing, "_otlp_meter_provider", failing_meter)
    with patch.object(tracing.trace, "get_tracer_provider", return_value=object()):
        assert tracing.shutdown_tracing() is False
    assert tracing._otlp_logger_provider is None
    assert tracing._otlp_meter_provider is None


def test_configure_tracing_strict_uses_tuned_batch_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        environment="test",
        enable_tracing=True,
        otel_exporter_otlp_endpoint="http://otel-collector-svc:4317",
    )
    fake_trace_exp = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")
    fake_trace_exp.OTLPSpanExporter = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.grpc.trace_exporter", fake_trace_exp)
    batch_mock = MagicMock(return_value=MagicMock())

    with (
        patch.object(tracing, "is_strict_env", return_value=True),
        patch.object(tracing, "BatchSpanProcessor", batch_mock),
        patch.object(tracing.trace, "get_tracer_provider", return_value=object()),
        patch.object(tracing.trace, "set_tracer_provider"),
    ):
        provider = tracing.configure_tracing(cfg)
        assert provider is not None
        _, kwargs = batch_mock.call_args
        assert kwargs["max_queue_size"] == 4096
        assert kwargs["max_export_batch_size"] == 512
