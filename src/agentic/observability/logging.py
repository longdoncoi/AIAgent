"""Structured JSON logging with request_id, service metadata, and OpenTelemetry trace_id."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from src.agentic.core.context import get_request_id

_LEVEL_TO_OTEL_SEVERITY = {
    logging.DEBUG: 5,
    logging.INFO: 9,
    logging.WARNING: 13,
    logging.ERROR: 17,
    logging.CRITICAL: 21,
}


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON with correlation identifiers."""

    def __init__(self, *, service_name: str | None = None, environment: str | None = None) -> None:
        super().__init__()
        self._service_name = service_name
        self._environment = environment

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span is not None else None
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx is not None and span_ctx.is_valid
            else None
        )
        span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx is not None and span_ctx.is_valid
            else None
        )
        service_name = (
            self._service_name
            or os.getenv("OTEL_SERVICE_NAME", "").strip()
            or "agentic-platform"
        )
        environment = self._environment or os.getenv("ENVIRONMENT", "").strip() or "unknown"
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "severity_text": record.levelname,
            "severity_number": _LEVEL_TO_OTEL_SEVERITY.get(record.levelno, 9),
            "service_name": service_name,
            "environment": environment,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or get_request_id(),
            "trace_id": trace_id,
            "span_id": span_id,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    """Install JsonLogFormatter on the root logger handlers."""
    root = logging.getLogger()
    root.setLevel(level)
    formatter = JsonLogFormatter()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    else:
        for existing_handler in root.handlers:
            existing_handler.setFormatter(formatter)
