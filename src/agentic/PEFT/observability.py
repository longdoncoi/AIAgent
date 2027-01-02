"""Structured logging, bounded-cardinality Prometheus metrics, and optional OTel lifecycle."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from src.agentic.PEFT.config import ObservabilitySettings

REQUEST_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("peft_request_id", default="-")
TENANT_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("peft_tenant_id", default="-")
JOB_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("peft_job_id", default="-")


class JsonLogFormatter(logging.Formatter):
    """Compact structured JSON log formatter carrying trace/job context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": REQUEST_ID_VAR.get(),
            "tenant_id": TENANT_ID_VAR.get(),
            "job_id": JOB_ID_VAR.get(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Configure JSON structured logging for both PEFT service and Uvicorn loggers."""
    target_level = level.upper()
    formatter = JsonLogFormatter()
    for name in ("src.agentic.PEFT", "uvicorn", "uvicorn.error", "uvicorn.access"):
        log = logging.getLogger(name)
        log.setLevel(target_level)
        if not log.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(formatter)
            log.addHandler(handler)
        log.propagate = False


def maybe_configure_otel(cfg: ObservabilitySettings) -> Any | None:
    """Optionally initialize OpenTelemetry tracing and return the TracerProvider for clean shutdown."""
    if not cfg.enable_otel:
        return None
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logging.getLogger(__name__).warning(
            "OpenTelemetry enabled but packages are not installed; skipping tracer setup."
        )
        return None

    resource = Resource.create(
        {
            "service.name": cfg.service_name,
            "service.version": cfg.service_version,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=cfg.otel_endpoint, insecure=cfg.otel_insecure)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def maybe_instrument_fastapi(app: Any, cfg: ObservabilitySettings) -> None:
    """Optionally instrument FastAPI with OpenTelemetry if installed."""
    if not cfg.enable_otel:
        return
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
    except ImportError:
        logging.getLogger(__name__).debug(
            "opentelemetry-instrumentation-fastapi not installed; skipping HTTP auto-instrumentation."
        )


def shutdown_otel(provider: Any | None) -> None:
    if provider is not None and hasattr(provider, "shutdown"):
        try:
            provider.shutdown()
        except Exception:
            logging.getLogger(__name__).warning("Failed to flush OpenTelemetry provider on shutdown.")


def get_tracer(name: str = "src.agentic.PEFT") -> Any | None:
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except ImportError:
        return None


class PEFTMetrics:
    """Isolated Prometheus metric registry with strictly bounded label dimensions."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.http_request_duration = Histogram(
            "peft_http_request_duration_seconds",
            "HTTP request latency in seconds",
            labelnames=("method", "route", "status"),
            registry=self.registry,
        )
        self.jobs_submitted = Counter(
            "peft_jobs_submitted_total",
            "Fine-tuning jobs submitted",
            labelnames=("method", "objective", "simulated"),
            registry=self.registry,
        )
        self.jobs_completed = Counter(
            "peft_jobs_completed_total",
            "Fine-tuning jobs finished by terminal status",
            labelnames=("method", "status"),
            registry=self.registry,
        )
        self.jobs_active = Gauge(
            "peft_jobs_active",
            "Currently executing fine-tuning jobs",
            registry=self.registry,
        )
        self.jobs_queued = Gauge(
            "peft_jobs_queued",
            "Fine-tuning jobs waiting in execution queue",
            registry=self.registry,
        )
        self.queue_rejections = Counter(
            "peft_queue_rejections_total",
            "Jobs rejected due to queue capacity or per-tenant quota",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.auth_failures = Counter(
            "peft_auth_failures_total",
            "Authentication or authorization failures",
            labelnames=("kind",),
            registry=self.registry,
        )
        self.rate_limit_rejections = Counter(
            "peft_rate_limit_rejections_total",
            "Requests rejected by sliding-window rate limiter",
            registry=self.registry,
        )
        self.job_duration = Histogram(
            "peft_job_duration_seconds",
            "Wall-clock duration of fine-tuning jobs",
            labelnames=("method", "status"),
            buckets=(5, 30, 60, 300, 900, 1800, 3600, 14400),
            registry=self.registry,
        )
        self.latest_train_loss = Gauge(
            "peft_latest_train_loss",
            "Most recently reported training loss per PEFT method",
            labelnames=("method",),
            registry=self.registry,
        )
        self.peak_vram_gb = Gauge(
            "peft_peak_vram_gb",
            "Most recently reported peak CUDA VRAM in GiB per PEFT method",
            labelnames=("method",),
            registry=self.registry,
        )
        self.adapters_registered = Counter(
            "peft_adapters_registered_total",
            "Adapters registered in the artifact registry",
            labelnames=("method",),
            registry=self.registry,
        )
        self.adapter_promotions = Counter(
            "peft_adapter_promotions_total",
            "Adapter stage transitions",
            labelnames=("stage",),
            registry=self.registry,
        )
        self.merges_total = Counter(
            "peft_merges_total",
            "Multi-adapter merge operations",
            labelnames=("combination_type", "status"),
            registry=self.registry,
        )
        self.exports_total = Counter(
            "peft_exports_total",
            "Base+adapter merge_and_unload exports",
            labelnames=("status",),
            registry=self.registry,
        )
