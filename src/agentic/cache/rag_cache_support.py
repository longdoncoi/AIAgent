"""Stateless helpers for the multi-tier RAG cache.

Key derivation, redaction, lexical vector generation, and similarity scoring
are pure functions. Keeping them outside ``RAGCache`` makes the cache class
smaller and lets each rule be tested without constructing a Redis-backed
cache.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Any

from src.agentic.core.config import Settings
from src.agentic.core.redaction import redact_pii

logger = logging.getLogger(__name__)

RAG_CACHE_KEY_PREFIX = "rag_cache:"
RAG_CACHE_INDEX_PREFIX = "rag_cache:index:v1:"
RAG_INVALIDATION_CHANNEL = "rag_cache:invalidation"
RAG_INVALIDATION_GENERATION_KEY = "rag_cache:invalidation:generation"
RAG_INVALIDATION_GLOBAL_KEY = "rag_cache:invalidation:global"
RAG_INVALIDATION_TENANT_PREFIX = "rag_cache:invalidation:tenant:"
RAG_INVALIDATION_LOG_KEY = "rag_cache:invalidation:log"
RAG_INVALIDATION_LOG_LIMIT = 2048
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
    return (
        text.startswith(RAG_CACHE_KEY_PREFIX)
        and "invalidation:" not in text
        and not text.startswith(RAG_CACHE_INDEX_PREFIX)
    )


def cache_index_keys(metadata: Any) -> tuple[str, ...]:
    """Return hashed Redis index keys for authoritative cache provenance.

    Selective invalidation used to scan every L2 value and decode every
    payload.  The cache now maintains short-lived sorted-set indexes for the
    provenance fields that :func:`source_matches` and RTBF actually use.  Raw
    tenant/source/owner values never appear in Redis key names.
    """
    if not isinstance(metadata, dict):
        return ()
    index_values: list[tuple[str, str]] = []
    for field in ("source", "file_path", "doc_id", "sources", "document_ids"):
        raw = metadata.get(field)
        values = raw if isinstance(raw, (list, tuple, set)) else (raw,)
        for value in values:
            normalized = str(value or "").strip().lower()
            if normalized:
                index_values.append((field, normalized))
    owner_id = str(metadata.get("owner_id") or "").strip()
    if owner_id:
        index_values.append(("owner", owner_id))

    keys: list[str] = []
    for field, value in index_values:
        digest = hashlib.sha256(f"{field}\x00{value}".encode()).hexdigest()[:32]
        keys.append(f"{RAG_CACHE_INDEX_PREFIX}{field}:{digest}")
    return tuple(dict.fromkeys(keys))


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

        from src.agentic.core.providers import get_registered_embedding_provider

        if hasattr(LlamaSettings, "embed_model") and LlamaSettings.embed_model is not None:
            embed_model = LlamaSettings.embed_model
            embed_name = str(getattr(embed_model, "model_name", "")).lower()
            if (
                get_registered_embedding_provider() != "mock"
                and embed_name not in ("", "unknown")
                and callable(getattr(embed_model, "get_text_embedding", None))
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
    """True when authoritative metadata references the given source.

    Result and query text are deliberately not searched here.  A document name
    appearing in prose (or in a user's question) is not provenance and must not
    make a cache entry eligible for deletion after a source update.
    """
    if not norm_source:
        return False
    needle = norm_source.strip().lower()
    if isinstance(metadata, dict):
        for key in ("source", "file_path", "doc_id", "sources", "document_ids"):
            val = metadata.get(key)
            if isinstance(val, (list, tuple, set)):
                if any(needle == str(item).strip().lower() for item in val):
                    return True
            elif val is not None and needle == str(val).strip().lower():
                return True
    if isinstance(scope, dict):
        for key in ("source", "file_path", "doc_id", "sources", "document_ids"):
            val = scope.get(key)
            if isinstance(val, (list, tuple, set)):
                if any(needle == str(item).strip().lower() for item in val):
                    return True
            elif val is not None and needle == str(val).strip().lower():
                return True
    # Backward-compatible structured references only: an exact query equal to
    # the source, an explicit ``see <source>`` citation, or a path-like scope
    # are not arbitrary prose matches.
    if isinstance(result, str) and re.fullmatch(
        rf"\s*(?:see|source:)\s+{re.escape(needle)}\s*", result, re.IGNORECASE
    ):
        return True
    if isinstance(query, str) and query.strip().lower() == needle:
        return True
    return bool(
        isinstance(scope, str)
        and re.fullmatch(
            rf"[A-Za-z0-9_.:/\\-]+/{re.escape(needle)}", scope, re.IGNORECASE
        )
    )
