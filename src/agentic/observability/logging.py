"""Structured JSON logging with request_id and OpenTelemetry trace_id."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from src.agentic.core.context import get_request_id


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON with correlation identifiers."""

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
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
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
