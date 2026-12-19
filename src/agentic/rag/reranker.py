"""Cross-Encoder reranker to refine relevance scores of retrieved chunks.

The primary path is a locally loaded neural cross-encoder (``sentence-
transformers``). It is loaded lazily through a lock-protected process-wide
cache: RAG tool cache misses must not reload a multi-GB neural model each time
(``BAAI/bge-reranker-v2-m3`` is ~2.27 GB / 568M parameters; ``bge-reranker-base``
is ~1.1 GB).

FALLBACK (heuristic): when ``sentence_transformers`` or the model weights are
unavailable, scoring degrades to a *statistical heuristic* (term frequency with
BM25-style saturation + positional boost blended with the dense score). This is
NOT a neural cross-encoder and its scores are only roughly calibrated. The
fallback is logged at WARNING, exported through
``agent_rag_reranker_mode{mode="heuristic"}`` and counted by
``agent_rag_reranker_fallback_total`` so production can alert on it.

When ``settings.require_neural_reranker`` is True (forced in production), any
inability to load or run the neural model is a hard error: the reranker fails
closed instead of silently serving heuristic scores as if they were neural.
"""

import dataclasses
import logging
import math
import threading
from typing import Any, cast

from llama_index.core.schema import NodeWithScore

from src.agentic.core.config import get_settings
from src.agentic.core.lexical import lexical_terms
from src.agentic.observability.metrics import RAG_RERANKER_MODE
from src.agentic.rag.metrics import RAG_RERANKER_FALLBACK_TOTAL

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
# Pinned commit SHAs guarantee the offline image and runtime load identical
# weights. Multilingual v2-m3 replaces the English-centric bge-reranker-base
# default, which ranked Vietnamese two-character words poorly.
_MODEL_REVISIONS: dict[str, str] = {
    "BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
}
DEFAULT_MODEL_REVISION = _MODEL_REVISIONS[DEFAULT_MODEL]
_model_lock = threading.Lock()
_model_cache: dict[str, Any] = {}
_heuristic_warned = False


def _require_neural() -> bool:
    """Fail-closed flag read lazily so config reloads are honoured."""
    return bool(getattr(get_settings(), "require_neural_reranker", False))


def _set_reranker_mode(mode: str) -> None:
    """Publish the mode actually in use (shared metric, info-style counter)."""
    for known_mode in ("neural", "heuristic"):
        RAG_RERANKER_MODE.labels(mode=known_mode).set(0)
    RAG_RERANKER_MODE.labels(mode=mode).set(1)


def _record_fallback(reason: str) -> None:
    """Count every fallback so 'neural' is never reported after a silent failure."""
    RAG_RERANKER_FALLBACK_TOTAL.labels(reason=reason).inc()
    _set_reranker_mode("heuristic")


def _fail_closed(reason: str, exc: BaseException | None = None) -> None:
    """Raise when a neural reranker is mandatory; otherwise record the fallback."""
    if _require_neural():
        raise RuntimeError(
            "Neural cross-encoder is required (require_neural_reranker=True) but "
            f"could not be used ({reason})."
        ) from exc


def _warn_heuristic_once(model_name: str, exc: BaseException | None) -> None:
    global _heuristic_warned
    if not _heuristic_warned:
        logger.warning(
            "Neural cross-encoder '%s' unavailable%s; using HEURISTIC reranking. "
            "Relevance scores are approximate; install sentence_transformers and "
            "the model weights for production ranking quality.",
            model_name,
            f" ({exc})" if exc is not None else "",
        )
        _heuristic_warned = True


def _ensure_python315_dataclasses_compat() -> None:
    """Restore dataclasses._MISSING_TYPE when omitted on Python 3.15+ for huggingface_hub."""
    if not hasattr(dataclasses, "_MISSING_TYPE"):
        cast(Any, dataclasses)._MISSING_TYPE = type(dataclasses.MISSING)


def _get_cross_encoder(model_name: str) -> Any | None:
    """Return the shared lazily-initialized cross-encoder, or None if unavailable.

    A failed load is NOT cached as ``None``: a later call may retry once the
    weights or dependencies become available.
    """
    with _model_lock:
        cached = _model_cache.get(model_name)
        if cached is not None:
            return cached

        try:
            _ensure_python315_dataclasses_compat()
            from sentence_transformers import CrossEncoder

            revision = _MODEL_REVISIONS.get(model_name)
            model: object = (
                CrossEncoder(model_name, revision=revision)
                if revision is not None
                else CrossEncoder(model_name)
            )
            _model_cache[model_name] = model
            _set_reranker_mode("neural")
            logger.info("Loaded neural CrossEncoder model: %s", model_name)
            return model
        except Exception as exc:
            _fail_closed("model_load_failed", exc)
            _record_fallback("model_load_failed")
            _warn_heuristic_once(model_name, exc)
            return None


def is_reranker_ready(model_name: str = DEFAULT_MODEL) -> bool:
    """Return readiness without loading a large model in a health probe."""
    return is_reranker_loaded(model_name)


def is_reranker_loaded(model_name: str = DEFAULT_MODEL) -> bool:
    """Return whether the process-local neural model is already resident."""
    try:
        with _model_lock:
            return _model_cache.get(model_name) is not None
    except RuntimeError:
        return False


def warm_up_reranker(model_name: str = DEFAULT_MODEL) -> None:
    """Load the mandatory neural model during service startup."""
    if _require_neural() and _get_cross_encoder(model_name) is None:
        raise RuntimeError("Mandatory neural reranker did not load during startup")


class CrossEncoderReranker:
    """Reranks candidates with a shared neural cross-encoder, heuristic as fallback."""

    def __init__(
        self,
        model_name: str | None = None,
        top_n: int = 3,
        *,
        use_neural: bool = True,
    ) -> None:
        self.model_name = (
            model_name
            or getattr(get_settings(), "rag_reranker_model", None)
            or DEFAULT_MODEL
        )
        self.top_n = top_n
        self.use_neural = use_neural
        self.mode = "unknown"

    @property
    def _cross_encoder(self) -> Any | None:
        """Lazily resolve the process-wide model (also keeps legacy callers working)."""
        if not self.use_neural:
            _fail_closed("explicit_heuristic_mode")
            self.mode = "heuristic"
            return None
        return _get_cross_encoder(self.model_name)

    @classmethod
    def register_model(cls, model_name: str, model: Any | None) -> None:
        """Register or evict a preloaded cross-encoder model in the process cache."""
        with _model_lock:
            if model is None:
                # Explicit registration of None evicts without poisoning the cache.
                _model_cache.pop(model_name, None)
            else:
                _model_cache[model_name] = model

    def _fallback_score(self, query: str, text: str, base_score: float) -> float:
        """Heuristic TF + position-weighted scoring (BM25-style saturation, no IDF)."""
        query_terms = lexical_terms(query)
        if not query_terms:
            return base_score

        text_lower = text.lower()
        doc_words = text_lower.split()
        doc_len = max(1, len(doc_words))

        # BM25-style saturation parameters (no corpus IDF -- this is a heuristic).
        k1 = 1.5
        b = 0.75
        avg_doc_len = 120.0
        norm_len = (1.0 - b) + b * (doc_len / avg_doc_len)

        score = 0.0
        for term in query_terms:
            tf = doc_words.count(term)
            if tf > 0:
                tf_norm = (tf * (k1 + 1.0)) / (tf + k1 * norm_len)
                first_pos = text_lower.find(term)
                pos_boost = (
                    1.0 + (0.2 * max(0.0, 1.0 - (first_pos / 500.0))) if first_pos != -1 else 1.0
                )
                score += tf_norm * pos_boost

        raw_combined = (base_score * 0.5) + (score * 0.5)
        sigmoid_score = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, raw_combined))))
        return round(sigmoid_score, 4)

    def rerank(self, query: str, nodes: list[NodeWithScore]) -> list[NodeWithScore]:
        """Reranks candidate nodes and returns the top_n highest scoring items."""
        if not nodes:
            self.mode = "neural" if _require_neural() else "no-op"
            return []

        encoder = self._cross_encoder
        if encoder is not None:
            try:
                pairs = [
                    [
                        query,
                        item.node.get_content()
                        if hasattr(item.node, "get_content")
                        else getattr(item.node, "text", ""),
                    ]
                    for item in nodes
                ]
                scores = encoder.predict(pairs)
                for item, score in zip(nodes, scores, strict=False):
                    item.score = float(score)
                nodes.sort(key=lambda x: x.score or 0.0, reverse=True)
                self.mode = "neural"
                return nodes[: self.top_n]
            except Exception as exc:
                logger.warning(
                    "Neural cross-encoder inference failed (%s). Falling back to heuristic.",
                    exc,
                )
                _fail_closed("inference_failed", exc)
                _record_fallback("inference_failed")

        self.mode = "heuristic"
        scored: list[tuple[NodeWithScore, float]] = []
        for item in nodes:
            base = item.score or 0.0
            node_text = (
                item.node.get_content()
                if hasattr(item.node, "get_content")
                else getattr(item.node, "text", "")
            )
            computed = self._fallback_score(query, node_text, base)
            scored.append((item, computed))

        scored.sort(key=lambda x: x[1], reverse=True)
        reranked_nodes: list[NodeWithScore] = []
        for item, final_score in scored[: self.top_n]:
            item.score = final_score
            reranked_nodes.append(item)
        return reranked_nodes
