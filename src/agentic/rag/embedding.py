"""Shared, fail-closed embedding-service resolution for RAG ingestion and retrieval.

Both :mod:`src.agentic.rag.retriever` and :mod:`src.agentic.rag.ingestion` use
:func:`configure_embedding_model` so there is exactly one source of truth for
the embedding endpoint. The old code probed a hardcoded ``localhost:8081`` and
silently fell back to ``MockEmbedding``; mock embeddings return a constant
vector, making every cosine similarity exactly 1.0 -- i.e. silently broken
retrieval in production.

Production rule: when ``settings.require_embedding_service`` is True (the
production default), an unreachable/invalid embedding service raises
``RuntimeError`` instead of degrading to mock. The active provider is exported
via the ``agent_rag_embed_provider{type="real|mock"}`` gauge. A one-text probe
validates the model actually returns vectors of the configured dimension.
"""

from __future__ import annotations

import logging
import socket
import threading
from typing import Any
from urllib.parse import urlparse

from src.agentic.core.config import Settings, get_settings
from src.agentic.core.providers import register_embedding_provider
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
_DEFAULT_EMBED_TIMEOUT = 10.0
_DEFAULT_EMBED_MAX_RETRIES = 2


def resolve_embed_endpoint(base_url: str, settings: Settings | None = None) -> tuple[str, int]:
    """Parse (host, port) from the configured LiteLLM embedding gateway URL.

    Never probe a hardcoded host: the configured URL is authoritative, including
    in Kubernetes where it points at an internal service DNS name.
    """
    effective_settings = settings or get_settings()
    url = base_url or effective_settings.litellm_base_url
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise RuntimeError(
            "Invalid litellm_base_url: no hostname could be parsed from "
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


def probe_embedding_model(embedding_model: Any, settings: Settings, provider: str) -> int:
    """Run a one-text probe and return the observed embedding dimension.

    A real provider must return exactly ``settings.default_embedding_dim``
    values; a mismatch raises (and increments a metric) because the vector
    store was created with that dimension and queries would silently fail.
    Mock embedders are only accepted when explicitly allowed by the caller.
    """
    try:
        vector = embedding_model.get_text_embedding(_PROBE_TEXT)
    except Exception as exc:
        RAG_EMBED_PROBE_ERRORS_TOTAL.labels(reason="probe_failed").inc()
        raise RuntimeError(
            f"Embedding model probe failed ({exc}); refusing to use an unverified provider."
        ) from exc

    dimension = len(vector) if isinstance(vector, (list, tuple)) else 0
    expected = int(settings.default_embedding_dim)
    if provider == "mock":
        # MockEmbedding is explicitly allowed only outside production; its
        # constant vectors have no meaningful dimension guarantee, but a valid
        # non-empty vector is still required.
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
    """Configure LlamaIndex's global embedding model exactly once.

    Returns ``"real"`` (configured llama.cpp/OpenAI-compatible embedding
    service) or ``"mock"`` (explicit development-only degradation).

    Raises:
        RuntimeError: If the service is required (production) but unreachable,
            if the configured URL is invalid, or if the one-text probe fails.
            There is intentionally no silent fallback in this case.
    """
    global _configured_provider
    settings = get_settings()

    with _EMBEDDING_LOCK:
        if _configured_provider is not None and not force:
            return _configured_provider

        # Application embedding traffic is routed through LiteLLM. The
        # downstream provider credential remains owned by the gateway.
        base_url = settings.litellm_base_url
        host, port = resolve_embed_endpoint(base_url, settings)
        timeout = float(getattr(settings, "embedding_request_timeout_seconds", _DEFAULT_EMBED_TIMEOUT))
        max_retries = int(getattr(settings, "embedding_max_retries", _DEFAULT_EMBED_MAX_RETRIES))

        if is_embedding_service_reachable(base_url):
            from llama_index.embeddings.openai import OpenAIEmbedding

            embedding_model: Any = OpenAIEmbedding(
                api_base=base_url,
                api_key=settings.litellm_api_key,
                model_name=settings.default_embedding_model,
                timeout=timeout,
                max_retries=max_retries,
            )
            provider = "real"
            logger.info(
                "Using LiteLLM embedding gateway at %s:%s (model=%s).",
                host,
                port,
                settings.default_embedding_model,
            )
        elif settings.require_embedding_service:
            # Fail closed: a mock embedder makes cosine similarity == 1.0 for
            # every document, which silently destroys retrieval quality.
            raise RuntimeError(
                f"LiteLLM embedding gateway at {host}:{port} is unreachable but "
                "require_embedding_service=True; refusing to fall back to "
                "MockEmbedding. Check litellm_base_url / gateway health."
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
