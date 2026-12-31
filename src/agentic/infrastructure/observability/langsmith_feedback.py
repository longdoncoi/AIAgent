"""Thin LangSmith SDK adapter ONLY for dataset sync & evaluation feedback.

Live request tracing flows through OTel Collector -> LANGSMITH_OTEL_ENDPOINT,
avoiding duplicate trace billing, os.environ mutations, and hot-path HTTP calls.
"""

from __future__ import annotations

import logging
from typing import Any

from src.agentic.domain.config import ObservabilityConfig

logger = logging.getLogger(__name__)


class LangSmithFeedbackAdapter:
    """Lazy wrapper around langsmith.Client for offline eval/dataset operations."""

    def __init__(self, config: ObservabilityConfig) -> None:
        self._config = config
        self._client: Any | None = None

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        secret = self._config.langsmith_api_key
        if secret is None or not secret.get_secret_value().strip():
            return None
        try:
            from langsmith import Client

            self._client = Client(
                api_key=secret.get_secret_value().strip(),
                api_url=self._config.langsmith_endpoint,
            )
            return self._client
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("LangSmith client unavailable: %s", exc)
            return None

    def log_feedback(self, *, run_id: str, key: str, score: float, comment: str = "") -> bool:
        client = self._get_client()
        if client is None or not run_id:
            return False
        try:
            client.create_feedback(run_id=run_id, key=key, score=score, comment=comment or None)
            return True
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("LangSmith feedback failed: %s", exc)
            return False

    def sync_dataset(self, *, name: str, examples: list[dict[str, object]]) -> str | None:
        client = self._get_client()
        if client is None:
            return None
        try:
            if client.has_dataset(dataset_name=name):
                dataset = client.read_dataset(dataset_name=name)
            else:
                dataset = client.create_dataset(dataset_name=name)
            for item in examples:
                inputs = {k: v for k, v in item.items() if k in {"query", "question", "input"}}
                outputs = {k: v for k, v in item.items() if k in {"expected_agent", "ground_truth", "output"}}
                client.create_example(inputs=inputs, outputs=outputs, dataset_id=dataset.id)
            return str(dataset.id)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("LangSmith dataset sync failed: %s", exc)
            return None
