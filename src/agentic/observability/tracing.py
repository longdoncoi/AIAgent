"""Distributed Tracing, OTLP Logs, and OTLP Metrics integration with OpenTelemetry and LangSmith."""

import functools
import logging
import os
import socket
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, Protocol

from langgraph.errors import GraphInterrupt
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.observability.genai_conventions import LangfuseContextSpanProcessor
from src.agentic.observability.langsmith_tracer import setup_langsmith
from src.agentic.observability.metrics import OBSERVABILITY_ERRORS_TOTAL

logger = logging.getLogger(__name__)

class _FlushableProvider(Protocol):
    def force_flush(self) -> bool: ...
    def shutdown(self) -> None: ...


_otlp_logger_provider: _FlushableProvider | None = None
_otlp_log_handler: logging.Handler | None = None
_otlp_meter_provider: _FlushableProvider | None = None


def _parse_resource_attributes(raw: str) -> dict[str, str]:
    """Parse W3C/OTel comma-separated ``key=value`` resource attributes."""
    attrs: dict[str, str] = {}
    for pair in (raw or "").split(","):
        item = pair.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip()
        if clean_key and clean_val:
            attrs[clean_key] = clean_val
    return attrs


def build_otel_resource(settings: Settings | None = None) -> Resource:
    """Build a production OpenTelemetry Resource identifying the workload."""
    cfg = settings or get_settings()
    attrs: dict[str, str] = {
        "service.namespace": "agentic-platform",
        "service.version": str(getattr(cfg, "otel_service_version", "0.1.0")),
        "deployment.environment.name": str(getattr(cfg, "environment", "development")),
        "service.instance.id": os.getenv("HOSTNAME") or socket.gethostname(),
    }
    attrs.update(_parse_resource_attributes(str(getattr(cfg, "otel_resource_attributes", ""))))
    attrs.update(_parse_resource_attributes(os.getenv("OTEL_RESOURCE_ATTRIBUTES", "")))
    service_name = (
        os.getenv("OTEL_SERVICE_NAME", "").strip()
        or str(getattr(cfg, "otel_service_name", "") or "").strip()
        or "agentic-platform"
    )
    attrs["service.name"] = service_name
    return Resource.create(attrs)


def _configure_otlp_logs(cfg: Settings, resource: Resource) -> None:
    """Optionally attach an OTLP log handler to the root logger (for Loki via Collector)."""
    global _otlp_logger_provider, _otlp_log_handler
    if not getattr(cfg, "otel_logs_exporter_enabled", False):
        return
    if not cfg.otel_exporter_otlp_endpoint or _otlp_logger_provider is not None:
        return
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        provider = LoggerProvider(resource=resource)
        exporter = OTLPLogExporter(
            endpoint=cfg.otel_exporter_otlp_endpoint,
            insecure=cfg.otel_exporter_insecure,
        )
        provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
        set_logger_provider(provider)
        handler = LoggingHandler(level=logging.INFO, logger_provider=provider)
        logging.getLogger().addHandler(handler)
        _otlp_logger_provider = provider
        _otlp_log_handler = handler
        logger.info("Initialized OTLPLogExporter to %s", cfg.otel_exporter_otlp_endpoint)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        OBSERVABILITY_ERRORS_TOTAL.labels(component="otel_logs").inc()
        logger.warning("OTLPLogExporter unavailable: %s", exc)


def _configure_otlp_metrics(cfg: Settings, resource: Resource) -> None:
    """Optionally push OTel metrics via OTLP gRPC to the Collector."""
    global _otlp_meter_provider
    if not getattr(cfg, "otel_metrics_exporter_enabled", False):
        return
    if not cfg.otel_exporter_otlp_endpoint or _otlp_meter_provider is not None:
        return
    try:
        from opentelemetry import metrics
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        exporter = OTLPMetricExporter(
            endpoint=cfg.otel_exporter_otlp_endpoint,
            insecure=cfg.otel_exporter_insecure,
        )
        reader = PeriodicExportingMetricReader(exporter, export_interval_millis=15000)
        provider = MeterProvider(resource=resource, metric_readers=[reader])
        metrics.set_meter_provider(provider)
        _otlp_meter_provider = provider
        logger.info("Initialized OTLPMetricExporter to %s", cfg.otel_exporter_otlp_endpoint)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        OBSERVABILITY_ERRORS_TOTAL.labels(component="otel_metrics").inc()
        logger.warning("OTLPMetricExporter unavailable: %s", exc)


def configure_tracing(settings: Settings | None = None) -> TracerProvider | None:
    """Configure the process tracer once and fail closed in strict environments."""
    cfg = settings or get_settings()
    # LangSmith setup is independent of who configured the OTel provider.
    setup_langsmith(cfg)
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return None

    resource = build_otel_resource(cfg)
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(LangfuseContextSpanProcessor(cfg))
    if cfg.enable_tracing:
        # OTLP always wins over the debug console. In production an endpoint is
        # mandatory; console export must never silently replace a real backend.
        if cfg.otel_exporter_otlp_endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter,
                )

                otlp_exporter = OTLPSpanExporter(
                    endpoint=cfg.otel_exporter_otlp_endpoint,
                    insecure=cfg.otel_exporter_insecure,
                )
                if is_strict_env(cfg):
                    processor = BatchSpanProcessor(
                        otlp_exporter,
                        max_queue_size=4096,
                        max_export_batch_size=512,
                        schedule_delay_millis=2000,
                        export_timeout_millis=10000,
                    )
                else:
                    processor = BatchSpanProcessor(otlp_exporter)
                provider.add_span_processor(processor)
                logger.info("Initialized OTLPSpanExporter to %s", cfg.otel_exporter_otlp_endpoint)
            except Exception as exc:
                OBSERVABILITY_ERRORS_TOTAL.labels(component="otel_otlp").inc()
                logger.error("OTLPSpanExporter unavailable: %s", exc)
                if is_strict_env(cfg):
                    raise RuntimeError(
                        "Production tracing requires a working OTLP exporter: "
                        "install opentelemetry-exporter-otlp and verify the collector."
                    ) from exc
        elif cfg.debug and not is_strict_env(cfg):
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
            logger.warning("Using ConsoleSpanExporter; traces are NOT sent to a backend")
        elif is_strict_env(cfg):
            OBSERVABILITY_ERRORS_TOTAL.labels(component="otel_no_exporter").inc()
            logger.error("Production tracing has no exporter configured")
            raise RuntimeError("Production tracing requires an OTLP exporter endpoint.")
    trace.set_tracer_provider(provider)
    _configure_otlp_logs(cfg, resource)
    _configure_otlp_metrics(cfg, resource)
    return provider


def shutdown_tracing() -> bool:
    """Flush and shut down active OTel trace, log, and metric providers on shutdown."""
    global _otlp_logger_provider, _otlp_log_handler, _otlp_meter_provider
    if _otlp_log_handler is not None:
        logging.getLogger().removeHandler(_otlp_log_handler)
        _otlp_log_handler = None
    if _otlp_logger_provider is not None:
        try:
            _otlp_logger_provider.force_flush()
            _otlp_logger_provider.shutdown()
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Error shutting down OTLP LoggerProvider: %s", exc)
        _otlp_logger_provider = None
    if _otlp_meter_provider is not None:
        try:
            _otlp_meter_provider.force_flush()
            _otlp_meter_provider.shutdown()
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Error shutting down OTLP MeterProvider: %s", exc)
        _otlp_meter_provider = None

    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        return False
    provider.force_flush()
    provider.shutdown()
    return True


def get_tracer(name: str = "agentic-platform") -> trace.Tracer:
    """Return an OpenTelemetry tracer, lazily configuring an unset provider.

    Import-time side effects remain avoided, while library callers that obtain
    a tracer before an application lifespan starts still get recording spans.
    Strict environments retain the normal fail-closed exporter validation.
    """
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        configure_tracing()
    return trace.get_tracer(name)


def _infer_observation_type(span_name: str, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    if span_name.startswith("orchestrator."):
        return "chain"
    if span_name.startswith("a2a.agent."):
        return "agent"
    if span_name.startswith("mcp.tool."):
        return "tool"
    if span_name.startswith("rag."):
        return "retriever"
    return None


@asynccontextmanager
async def trace_span(
    name: str,
    attributes: Mapping[str, object] | None = None,
    *,
    observation_type: str | None = None,
) -> AsyncIterator[trace.Span]:
    """Async context manager for tracing a specific code block."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        obs_type = _infer_observation_type(name, observation_type)
        if obs_type:
            span.set_attribute("langfuse.observation.type", obs_type)
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, str(value))
        yield span


def traced_operation(
    span_name: str,
    *,
    observation_type: str | None = None,
) -> Callable[..., Any]:
    """Decorator to automatically wrap async functions with an OpenTelemetry span."""

    obs_type = _infer_observation_type(span_name, observation_type)

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            # Handle exception recording explicitly so expected control-flow
            # signals (LangGraph's GraphInterrupt for HITL pauses) do not turn
            # a successful pause into an ERROR span.
            with tracer.start_as_current_span(
                span_name,
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                span.set_attribute("function.name", func.__name__)
                if obs_type:
                    span.set_attribute("langfuse.observation.type", obs_type)
                try:
                    return await func(*args, **kwargs)
                except GraphInterrupt:
                    span.set_attribute("graph.interrupt", True)
                    span.set_attribute("langfuse.observation.metadata.graph_interrupt", "true")
                    span.set_attribute("langfuse.observation.level", "DEFAULT")
                    raise
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_status(trace.StatusCode.ERROR, str(exc))
                    span.set_attribute("langfuse.observation.level", "ERROR")
                    raise

        return wrapper

    return decorator


def inject_trace_context(carrier: dict[str, str]) -> None:
    """Injects current active span traceparent into carrier dictionary."""
    current_span = trace.get_current_span()
    if current_span.is_recording():
        TraceContextTextMapPropagator().inject(carrier)


def extract_trace_context(carrier: Mapping[str, str]) -> object:
    """Extracts OpenTelemetry context from request headers/carrier."""
    return TraceContextTextMapPropagator().extract(carrier=carrier)
