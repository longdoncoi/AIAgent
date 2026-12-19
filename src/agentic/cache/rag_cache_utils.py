"""Thin domain/embedding delegates mixed into :class:`cache.rag_cache.RAGCache`.

The implementations live in ``rag_cache_support`` so the cache itself stays a
coordination unit rather than a grab-bag of lexical helpers.
"""

from __future__ import annotations

from typing import Any

from src.agentic.cache.rag_cache_support import (
    compute_similarity,
    domain_threshold,
    entity_tokens,
    generate_text_vector,
    is_sensitive_domain,
    maybe_redact,
    quantifier_tokens,
    resolve_default_embed_fn,
    tenant_key_from_entry,
)
from src.agentic.core.config import Settings


class RAGCacheUtilsMixin:
    """Domain thresholds and lexical/embedding fallbacks used by the cache."""

    settings: Settings

    def get_domain_threshold(self, domain: str = "general") -> float:
        """Retrieve the domain-adaptive cosine similarity threshold."""
        return domain_threshold(self.settings, domain)

    def _is_sensitive_domain(self, domain: str) -> bool:
        """Whether a domain has a dedicated high-assurance similarity threshold."""
        return is_sensitive_domain(self.settings, domain)

    @staticmethod
    def _compute_similarity(vec1: list[float], vec2: list[float]) -> float:
        """Delegate cosine similarity to the stateless support module."""
        return compute_similarity(vec1, vec2)

    def _generate_text_vector(self, text: str, dim: int = 128) -> list[float]:
        """Delegate lexical vector generation to the stateless support module."""
        return generate_text_vector(text, dim)

    def _resolve_default_embed_fn(self) -> Any | None:
        """Delegate embedding-provider discovery to the stateless support module."""
        return resolve_default_embed_fn()

    def _maybe_redact(self, text: str) -> str:
        """Delegate citation-safe redaction to the stateless support module."""
        return maybe_redact(self.settings, text)

    @staticmethod
    def _tenant_key_from_entry(metadata: object, scope: object = None) -> str | None:
        """Delegate tenant resolution for cache entries to the support module."""
        return tenant_key_from_entry(metadata, scope)

    @staticmethod
    def _quantifier_tokens(text: str) -> tuple[str, ...]:
        """Delegate quantifier extraction to the stateless support module."""
        return quantifier_tokens(text)

    @staticmethod
    def _entity_tokens(text: str) -> tuple[str, ...]:
        """Delegate entity extraction to the stateless support module."""
        return entity_tokens(text)
