"""Structured JSON logging with request/turn correlation IDs (no import-time side effect)."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime

REQUEST_ID_VAR: ContextVar[str] = ContextVar("agentic_request_id", default="-")
TENANT_ID_VAR: ContextVar[str] = ContextVar("agentic_tenant_id", default="-")


class JsonLogFormatter(logging.Formatter):
    """Render log records as single-line JSON compatible with Loki / OTel collectors."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": REQUEST_ID_VAR.get(),
            "tenant_id": TENANT_ID_VAR.get(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_json_logging(level: str = "INFO") -> None:
    """Explicitly configure root logger with JSON formatting once during startup."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root.handlers = [handler]
