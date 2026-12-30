"""Shared, fail-closed embedding-service resolution via the LiteLLM SDK Router.

Both :mod:`src.agentic.rag.retriever` and :mod:`src.agentic.rag.ingestion` use
:func:`configure_embedding_model` so there is exactly one source of truth for
the embedding endpoint. Production rule: when ``settings.require_embedding_service``
is True, an unreachable/invalid embedding service raises ``RuntimeError``
instead of silently degrading to ``MockEmbedding``.
"""

from __future__ import annotations

import logging
import socket
import threading
from typing import cast
from urllib.parse import urlparse

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field

from src.agentic.core.config import Settings, get_settings
from src.agentic.core.providers import register_embedding_provider
from src.agentic.llm.router import EMBEDDING_ALIAS, get_configured_endpoints, get_router
from src.agentic.observability.metrics import RAG_EMBED_PROVIDER
from src.agentic.rag.metrics import RAG_EMBED_PROBE_ERRORS_TOTAL

logger = logging.getLogger(__name__)


def _set_embed_provider(provider: str) -> None:
    """Publish the selected provider (shared metric, info-style counter)."""
    for known_provider in ("real", "mock"):
        RAG_EMBED_PROVIDER.labels(type=known_provider).set(0)
    RAG_EMBED_PROVIDER.labels(type=provider).set(1)


_EMBEDDING_LOCK = threading.Lock()
_configured_provider: str | None = None

_PROBE_TEXT = "embedding dimension probe"


def _extract_embedding_vector(response: object) -> list[float]:
    data = response.get("data") if isinstance(response, dict) else getattr(response, "data", None)
    if not data:
        raise RuntimeError("LiteLLM embedding response returned empty data.")
    first = data[0]
    vector = first.get("embedding") if isinstance(first, dict) else getattr(first, "embedding", None)
    if not isinstance(vector, list) or not vector:
        raise RuntimeError("LiteLLM embedding response returned an invalid vector.")
    return [float(x) for x in vector]


def _extract_embedding_batch(response: object) -> list[list[float]]:
    data = response.get("data") if isinstance(response, dict) else getattr(response, "data", None)
    if not data:
        raise RuntimeError("LiteLLM embedding response returned empty data.")
    ordered = sorted(
        data,
        key=lambda item: item.get("index", 0) if isinstance(item, dict) else getattr(item, "index", 0),
    )
    vectors: list[list[float]] = []
    for item in ordered:
        vec = item.get("embedding") if isinstance(item, dict) else getattr(item, "embedding", None)
        if not isinstance(vec, list) or not vec:
            raise RuntimeError("LiteLLM embedding batch contained an invalid vector.")
        vectors.append([float(x) for x in vec])
    return vectors


class LiteLLMRouterEmbedding(BaseEmbedding):
    """LlamaIndex ``BaseEmbedding`` backed by the in-process ``litellm.Router``."""

    model_name: str = Field(default=EMBEDDING_ALIAS)
    timeout: float = Field(default=10.0)
    max_retries: int = Field(default=2)

    def _call_router(self, inputs: list[str]) -> object:
        router = get_router()
        return router.embedding(
            model=self.model_name,
            input=inputs,
            timeout=self.timeout,
            num_retries=self.max_retries,
        )

    async def _acall_router(self, inputs: list[str]) -> object:
        router = get_router()
        return await router.aembedding(
            model=self.model_name,
            input=inputs,
            timeout=self.timeout,
            num_retries=self.max_retries,
        )

    def _get_query_embedding(self, query: str) -> list[float]:
        return _extract_embedding_vector(self._call_router([query]))

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return _extract_embedding_vector(await self._acall_router([query]))

    def _get_text_embedding(self, text: str) -> list[float]:
        return _extract_embedding_vector(self._call_router([text]))

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return _extract_embedding_vector(await self._acall_router([text]))

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return _extract_embedding_batch(self._call_router(texts))

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return _extract_embedding_batch(await self._acall_router(texts))


def _resolve_embedding_base_url(settings: Settings) -> str:
    """Resolve the active embedding service base URL from router config or settings."""
    try:
        for endpoint in get_configured_endpoints(settings):
            if endpoint.role == "embedding":
                return endpoint.url
    except RuntimeError:
        pass
    return settings.embedding_api_base or settings.llama_embed_base_url or settings.litellm_base_url


def resolve_embed_endpoint(base_url: str, settings: Settings | None = None) -> tuple[str, int]:
    """Parse (host, port) from the configured embedding endpoint URL."""
    effective_settings = settings or get_settings()
    url = base_url or _resolve_embedding_base_url(effective_settings)
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise RuntimeError(
            "Invalid embedding endpoint URL: no hostname could be parsed from "
            f"{url!r}; refusing to guess an embedding endpoint."
        )
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return host, port


def is_embedding_service_reachable(base_url: str, timeout: float = 0.3) -> bool:
    """TCP-probe the *configured* embedding endpoint (cheap, bounded timeout)."""
    host, port = resolve_embed_endpoint(base_url)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError as exc:
        logger.warning("Embedding service at %s:%s is unreachable: %s", host, port, exc)
        return False


def probe_embedding_model(embedding_model: object, settings: Settings, provider: str) -> int:
    """Run a one-text probe and return the observed embedding dimension."""
    try:
        vector = cast(BaseEmbedding, embedding_model).get_text_embedding(_PROBE_TEXT)
    except Exception as exc:
        RAG_EMBED_PROBE_ERRORS_TOTAL.labels(reason="probe_failed").inc()
        raise RuntimeError(
            f"Embedding model probe failed ({exc}); refusing to use an unverified provider."
        ) from exc

    dimension = len(vector) if isinstance(vector, (list, tuple)) else 0
    expected = int(settings.default_embedding_dim)
    if provider == "mock":
        if dimension < 1:
            RAG_EMBED_PROBE_ERRORS_TOTAL.labels(reason="empty_mock_vector").inc()
            raise RuntimeError("Embedding model probe returned an empty vector.")
        logger.warning(
            "Using mock embedder (dimension=%s); retrieval results are NOT meaningful.",
            dimension,
        )
        return dimension

    if dimension != expected:
        RAG_EMBED_PROBE_ERRORS_TOTAL.labels(reason="dimension_mismatch").inc()
        raise RuntimeError(
            f"Embedding model returned dimension {dimension}, expected {expected}. "
            "Check default_embedding_model / default_embedding_dim configuration."
        )
    return dimension


def get_configured_embedding_provider() -> str | None:
    """Return the provider selected by the last :func:`configure_embedding_model` call."""
    with _EMBEDDING_LOCK:
        return _configured_provider


def invalidate_embedding_provider_cache() -> None:
    """Forget the cached provider so a config reload / index rebuild re-resolves it."""
    global _configured_provider
    with _EMBEDDING_LOCK:
        _configured_provider = None


def configure_embedding_model(*, force: bool = False) -> str:
    """Configure LlamaIndex's global embedding model via the LiteLLM SDK Router."""
    global _configured_provider
    settings = get_settings()

    with _EMBEDDING_LOCK:
        if _configured_provider is not None and not force:
            return _configured_provider

        base_url = _resolve_embedding_base_url(settings)
        host, port = resolve_embed_endpoint(base_url, settings)
        timeout = float(settings.embedding_request_timeout_seconds)
        max_retries = int(settings.embedding_max_retries)

        if is_embedding_service_reachable(base_url):
            embedding_model: BaseEmbedding = LiteLLMRouterEmbedding(
                model_name=settings.default_embedding_model,
                timeout=timeout,
                max_retries=max_retries,
            )
            provider = "real"
            logger.info(
                "Using LiteLLM SDK Router embedding endpoint %s:%s (model=%s).",
                host,
                port,
                settings.default_embedding_model,
            )
        elif settings.require_embedding_service:
            raise RuntimeError(
                f"Embedding service at {host}:{port} is unreachable but "
                "require_embedding_service=True; refusing to fall back to "
                "MockEmbedding. Check EMBEDDING_API_BASE / embedding service health."
            )
        else:
            from llama_index.core.embeddings.mock_embed_model import MockEmbedding

            embedding_model = MockEmbedding(embed_dim=settings.default_embedding_dim)
            provider = "mock"
            logger.warning(
                "Embedding service at %s:%s is unreachable; using MockEmbedding. "
                "Retrieval results are NOT meaningful in this mode (development only).",
                host,
                port,
            )

        probe_embedding_model(embedding_model, settings, provider)

        from llama_index.core import Settings as LlamaSettings

        LlamaSettings.embed_model = embedding_model
        if provider == "real":
            try:
                from src.agentic.cache.rag_cache import get_rag_cache

                get_rag_cache().set_embed_fn(
                    lambda text, model=embedding_model: model.get_text_embedding(text)
                )
            except Exception as exc:  # pragma: no cover - best-effort sync
                logger.debug("Could not update RAGCache embed_fn: %s", exc)
        _set_embed_provider(provider)
        _configured_provider = provider
        return provider


register_embedding_provider(get_configured_embedding_provider)
