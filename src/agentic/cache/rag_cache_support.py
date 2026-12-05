"""Stateless helpers for the multi-tier RAG cache.

Key derivation, redaction, lexical vector generation, and similarity scoring
are pure functions. Keeping them outside ``RAGCache`` makes the cache class
smaller and lets each rule be tested without constructing a Redis-backed
cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import Any

from src.agentic.core.config import Settings
from src.agentic.core.redaction import redact_pii

logger = logging.getLogger(__name__)

RAG_CACHE_KEY_PREFIX = "rag_cache:"
RAG_INVALIDATION_CHANNEL = "rag_cache:invalidation"
RAG_INVALIDATION_GENERATION_KEY = "rag_cache:invalidation:generation"
RAG_INVALIDATION_LATEST_KEY = "rag_cache:invalidation:latest"
RAG_LOCK_PREFIX = "lock:rag:"


def normalize_query(query: str) -> str:
    """Normalize query text for deterministic hashing."""
    return " ".join(query.strip().lower().split())


def as_text(value: Any) -> str:
    """Decode Redis values regardless of the client's decode_responses setting."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def is_value_key(key: Any) -> bool:
    """True for a cached-value key, excluding invalidation metadata keys."""
    text = as_text(key)
    return text.startswith(RAG_CACHE_KEY_PREFIX) and "invalidation:" not in text


def hash_key(query: str, top_k: int, **kwargs: Any) -> str:
    """Build a tenant/domain-scoped cache key from a query and its parameters."""
    norm = normalize_query(query)
    meaningful = {key: value for key, value in kwargs.items() if value not in (None, "")}
    # ``domain`` is part of the key: a "general"/chat entry must never be
    # served for legal/finance/security queries. The full set of kwargs
    # (notably ``scope``, which carries the authoritative tenant) is folded in
    # as well, so identical text for two tenants never collides.
    extra = f":k={top_k}:" + ":".join(
        f"{key}={value}" for key, value in sorted(meaningful.items())
    )
    return hashlib.sha256((norm + extra).encode("utf-8")).hexdigest()


def redact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Redact free-form result/document text before any L2 write."""
    redacted = dict(payload)
    if isinstance(redacted.get("result"), str):
        redacted["result"] = redact_pii(redacted["result"])
    if isinstance(redacted.get("query"), str):
        redacted["query"] = redact_pii(redacted["query"])
    return redacted


def domain_threshold(settings: Settings, domain: str = "general") -> float:
    """Return the domain-adaptive cosine similarity threshold."""
    domain_clean = domain.lower().strip()
    return settings.semantic_cache_domain_thresholds.get(
        domain_clean,
        settings.semantic_cache_default_threshold,
    )


def is_sensitive_domain(settings: Settings, domain: str) -> bool:
    """Whether a domain has a dedicated high-assurance similarity threshold."""
    clean = domain.lower().strip()
    if clean in ("general", "chat"):
        return False
    return domain_threshold(settings, clean) >= 0.93


def compute_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    dot = sum(a * b for a, b in zip(vec1, vec2, strict=False))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    # Clamp to the mathematical range: float error can otherwise yield
    # 1.0000000000000002 and make exact equality checks flaky.
    return max(-1.0, min(1.0, dot / (norm1 * norm2)))


def generate_text_vector(text: str, dim: int = 128) -> list[float]:
    """Generate a deterministic pseudo-dense vector for lexical comparison."""
    vec = [0.0] * dim
    words = text.lower().split()
    if not words:
        return vec
    for w in words:
        grams = [w[i : i + 3] for i in range(max(1, len(w) - 2))]
        for g in grams:
            idx = int(
                hashlib.md5(g.encode("utf-8"), usedforsecurity=False).hexdigest()[:8],
                16,
            ) % dim
            vec[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        vec = [x / norm for x in vec]
    return vec


def resolve_default_embed_fn() -> Any | None:
    """Discover an active neural embedding provider if one is initialized."""
    try:
        from llama_index.core import Settings as LlamaSettings

        if hasattr(LlamaSettings, "embed_model") and LlamaSettings.embed_model is not None:
            embed_model = LlamaSettings.embed_model
            class_name = embed_model.__class__.__name__.lower()
            embed_name = str(getattr(embed_model, "model_name", "")).lower()
            if (
                "mock" not in class_name
                and "mock" not in embed_name
                and embed_name not in ("", "unknown")
                and not type(embed_model).__module__.startswith("unittest.mock")
            ):
                return lambda t: embed_model.get_text_embedding(t)
    except Exception:
        pass
    return None


def maybe_redact(settings: Settings, text: str) -> str:
    """Apply citation-safe PII redaction uniformly when redaction is enabled."""
    if getattr(settings, "pii_redaction_enabled", True):
        return redact_pii(text)
    return text


def quantifier_tokens(text: str) -> tuple[str, ...]:
    """Extract numeric, version, date, and percentage tokens for cache safety."""
    return tuple(
        sorted(
            re.findall(
                # ``(?!\w)`` rather than ``\b`` after an optional ``%``: a
                # trailing boundary would backtrack and drop the percent sign,
                # making "15%" and "15" indistinguishable for cache safety.
                r"\b\d+(?:[.,:/-]\d+)*%?(?!\w)|\bv\d+(?:\.\d+)+\b",
                text.lower(),
            )
        )
    )


def entity_tokens(text: str) -> tuple[str, ...]:
    """Preserve named-entity distinctions that embeddings may blur."""
    return tuple(
        sorted(
            {
                token.lower()
                for token in re.findall(r"\b[A-Z][A-Za-z0-9_.-]{2,}\b", text)
                if token.lower()
                not in {
                    "what",
                    "when",
                    "where",
                    "which",
                    "how",
                    "the",
                    "explain",
                    "describe",
                    "compare",
                    "show",
                }
            }
        )
    )


def source_matches(
    norm_source: str, metadata: Any, result: Any, query: Any = "", scope: Any = ""
) -> bool:
    """True when an L1/semantic entry references the given source."""
    if not norm_source:
        return False
    try:
        meta_text = json.dumps(metadata or {}, ensure_ascii=False, default=str).lower()
    except Exception:
        meta_text = str(metadata).lower()
    return (
        norm_source in meta_text
        or norm_source in str(result).lower()
        or norm_source in str(query).lower()
        or norm_source in str(scope).lower()
    )
