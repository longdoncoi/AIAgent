"""Single OTel OTLP gRPC telemetry manager (Tempo, Loki, Prometheus, Langfuse, LangSmith)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from src.agentic.domain.config import Settings
from src.agentic.infrastructure.observability.genai import GenAIContextSpanProcessor
from src.agentic.infrastructure.observability.metrics import OBSERVABILITY_ERRORS_TOTAL

logger = logging.getLogger(__name__)


class TelemetryManager:
    """Explicit lifecycle manager for OTel traces (and optional OTLP logs/metrics).

    All vendor backends (Tempo, Loki, Prometheus, Langfuse, LangSmith) are fed by
    the OTel Collector — zero hot-path vendor SDK HTTP calls or os.environ mutations.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._provider: TracerProvider | None = None
        self._started = False

    def start(self) -> TracerProvider:
        if self._provider is not None:
            return self._provider
        cfg = self._settings.obs
        resource_attrs: dict[str, str] = {
            "service.name": cfg.otel_service_name,
            "service.namespace": "agentic-platform",
            "service.version": cfg.otel_service_version,
            "deployment.environment.name": self._settings.environment,
            "agentic.service_role": self._settings.service_role,
        }
        if cfg.otel_resource_attributes.strip():
            for pair in cfg.otel_resource_attributes.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    if k.strip() and v.strip():
                        resource_attrs[k.strip()] = v.strip()
        resource = Resource.create(resource_attrs)
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(GenAIContextSpanProcessor(cfg, strict=self._settings.is_strict))
        if cfg.enable_tracing:
            if cfg.otel_endpoint:
                try:
                    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                        OTLPSpanExporter,
                    )

                    exporter = OTLPSpanExporter(endpoint=cfg.otel_endpoint, insecure=cfg.otel_insecure)
                    provider.add_span_processor(BatchSpanProcessor(exporter))
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    OBSERVABILITY_ERRORS_TOTAL.labels(component="otel_otlp").inc()
                    if self._settings.is_strict:
                        raise RuntimeError(f"Strict tracing requires working OTLP exporter: {exc}") from exc
                    logger.warning("OTLP exporter unavailable; continuing without export: %s", exc)
            elif self._settings.debug and not self._settings.is_strict:
                provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        self._provider = provider
        self._started = True
        return provider

    def tracer(self, name: str = "agentic-platform") -> trace.Tracer:
        return trace.get_tracer(name)

    @asynccontextmanager
    async def span(
        self,
        name: str,
        *,
        observation_type: str | None = None,
        attributes: Mapping[str, object] | None = None,
    ) -> AsyncIterator[trace.Span]:
        tracer = self.tracer()
        with tracer.start_as_current_span(name) as active:
            if observation_type:
                active.set_attribute("langfuse.observation.type", observation_type)
            if attributes:
                for key, value in attributes.items():
                    if value is not None:
                        active.set_attribute(key, str(value))
            yield active

    def inject(self, carrier: dict[str, str]) -> None:
        TraceContextTextMapPropagator().inject(carrier)

    def extract(self, carrier: Mapping[str, str]) -> object:
        return TraceContextTextMapPropagator().extract(carrier=carrier)

    def shutdown(self) -> None:
        if self._provider is not None and self._started:
            try:
                self._provider.force_flush()
                self._provider.shutdown()
            except (OSError, RuntimeError, ValueError):
                logger.debug("OTel shutdown ignored transient error", exc_info=True)
            self._started = False
