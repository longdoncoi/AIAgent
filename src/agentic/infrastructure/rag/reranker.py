"""Pinned multilingual cross-encoder reranker (BAAI/bge-reranker-v2-m3@SHA)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from src.agentic.domain.citations import lexical_terms
from src.agentic.infrastructure.observability.metrics import (
    RAG_RERANKER_FALLBACK_TOTAL,
    RAG_RETRIEVAL_DEGRADED_TOTAL,
)

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Offline-ready multilingual reranker with honest lexical fallback in non-strict dev."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        required: bool = False,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._required = required
        self._model: Any | None = None
        self._mode = "uninitialized"

    @property
    def mode(self) -> str:
        return self._mode

    def warmup(self) -> str:
        if self._model is not None:
            return self._mode
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name, revision=self._revision)
            self._mode = "neural"
        except Exception as exc:
            if self._required:
                raise RuntimeError(
                    f"Required neural reranker {self._model_name}@{self._revision} failed to load: {exc}"
                ) from exc
            logger.warning("Neural reranker unavailable; using lexical_heuristic dev mode: %s", exc)
            RAG_RERANKER_FALLBACK_TOTAL.inc()
            RAG_RETRIEVAL_DEGRADED_TOTAL.labels(reason="reranker_fallback").inc()
            self._mode = "lexical_heuristic"
        return self._mode

    async def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        if self._mode == "uninitialized":
            await asyncio.to_thread(self.warmup)
        if self._model is not None:
            pairs = [(query, doc) for doc in documents]
            scores = await asyncio.to_thread(self._model.predict, pairs)
            return [float(s) for s in scores]
        q_terms = set(lexical_terms(query))
        if not q_terms:
            return [0.0] * len(documents)
        out: list[float] = []
        for doc in documents:
            d_terms = set(lexical_terms(doc))
            out.append(len(q_terms & d_terms) / len(q_terms))
        return out
