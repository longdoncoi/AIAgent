"""Cross-replica invalidation for the multi-tier RAG cache.

``RAGInvalidationManager`` owns the Redis generation counter, pub/sub
broadcast, callback registry, and selective L1/L2 deletion. ``RAGCache``
composes it so the cache class can focus on read/write and stampede control.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from src.agentic.cache.rag_cache_support import (
    RAG_CACHE_KEY_PREFIX,
    RAG_INVALIDATION_CHANNEL,
    RAG_INVALIDATION_GENERATION_KEY,
    RAG_INVALIDATION_LATEST_KEY,
)

if TYPE_CHECKING:
    from src.agentic.cache.rag_cache import RAGCache

logger = logging.getLogger(__name__)


class RAGInvalidationManager:
    """Selective and broadcast invalidation for a ``RAGCache`` instance."""

    def __init__(self, cache: RAGCache) -> None:
        self._cache = cache

    @property
    def generation(self) -> int:
        return self._cache._invalidation_generation

    @generation.setter
    def generation(self, value: int) -> None:
        self._cache._invalidation_generation = value

    def _collect_targets(self, source: str) -> tuple[list[str], list[int], list[Any]]:
        """Find matching L1 keys, semantic indexes and L2 keys without mutating state."""
        cache = self._cache
        norm_source = source.lower().strip()
        exact_keys: list[str] = []
        semantic_indexes: list[int] = []
        with cache._lock:
            for key, (_, result, meta) in cache._cache.items():
                if cache._source_matches(norm_source, meta, result):
                    exact_keys.append(key)
            for idx, entry in enumerate(cache._semantic_entries):
                if cache._source_matches(
                    norm_source,
                    entry.get("metadata", {}),
                    entry.get("result", ""),
                    entry.get("query", ""),
                    entry.get("scope", ""),
                ):
                    semantic_indexes.append(idx)

        redis_keys: list[Any] = []
        if cache._redis_client is not None and norm_source:
            try:
                for key in cache._iter_redis_keys(RAG_CACHE_KEY_PREFIX + "*"):
                    if not cache._is_value_key(key):
                        continue
                    raw_val = cache._redis_client.get(key)
                    if raw_val is not None and norm_source in cache._as_text(raw_val).lower():
                        redis_keys.append(key)
            except Exception as ex:
                logger.warning("Redis selective invalidation scan failed: %s", ex)
        return exact_keys, semantic_indexes, redis_keys

    def _apply_targets(
        self, exact_keys: list[str], semantic_indexes: list[int], redis_keys: list[Any]
    ) -> int:
        """Delete only matched keys and return the real number of removed keys."""
        cache = self._cache
        with cache._lock:
            for key in exact_keys:
                cache._cache.pop(key, None)
            for idx in reversed(semantic_indexes):
                if 0 <= idx < len(cache._semantic_entries):
                    del cache._semantic_entries[idx]

        removed = len(exact_keys) + len(semantic_indexes)
        if redis_keys and cache._redis_client is not None:
            try:
                pipe = cache._redis_client.pipeline()
                for key in redis_keys:
                    pipe.delete(key)
                pipe.execute()
                removed += len(redis_keys)
            except Exception as ex:
                logger.warning("Redis selective invalidation delete failed: %s", ex)
        return removed

    def invalidate_by_source(self, source: str) -> int:
        """Selectively invalidate cached RAG entries associated with a document."""
        if not source:
            return 0
        targets = self._collect_targets(source)
        removed = self._apply_targets(*targets)
        logger.info("Selectively invalidated %s RAG cache entries for source '%s'.", removed, source)
        return removed

    async def ainvalidate_by_source(self, source: str) -> int:
        """Async counterpart of :meth:`invalidate_by_source`."""
        return await asyncio.to_thread(self.invalidate_by_source, source)

    def invalidate_or_noop(self, source: str) -> int:
        """Invalidate matching entries, or do nothing when none match."""
        if not source:
            return 0
        targets = self._collect_targets(source)
        if not any(targets):
            logger.info(
                "RAG invalidation for source '%s' matched no keys; no-op (cache left intact).",
                source,
            )
            return 0
        removed = self._apply_targets(*targets)
        logger.info("Selectively invalidated %s RAG cache entries for source '%s'.", removed, source)
        return removed

    async def ainvalidate_or_noop(self, source: str) -> int:
        """Async counterpart of :meth:`invalidate_or_noop`."""
        return await asyncio.to_thread(self.invalidate_or_noop, source)

    def invalidate_document(self, doc_id: str) -> int:
        """Selectively invalidate cache entries for a specific document identifier."""
        return self.invalidate_by_source(doc_id)

    def publish_invalidation(self, doc_id: str, file_path: str) -> int | None:
        """Broadcast a document invalidation to every replica via Redis."""
        cache = self._cache
        inv_client = cache._invalidation_client()
        if inv_client is None:
            logger.warning(
                "Redis L2 unavailable; skipping invalidation broadcast "
                "for doc_id=%s file_path=%s.",
                doc_id,
                file_path,
            )
            return None
        try:
            generation = int(inv_client.incr(RAG_INVALIDATION_GENERATION_KEY))
            message = json.dumps(
                {
                    "doc_id": doc_id,
                    "file_path": file_path,
                    "generation": generation,
                    "ts": time.time(),
                },
                ensure_ascii=False,
            )
            inv_client.set(RAG_INVALIDATION_LATEST_KEY, message, ex=3600)
            inv_client.publish(RAG_INVALIDATION_CHANNEL, message)
            # This pod already invalidates its own entries via the caller;
            # recording the generation prevents a redundant self-trigger.
            cache._invalidation_generation = generation
            logger.info(
                "Broadcast RAG invalidation generation=%s doc_id=%s file_path=%s.",
                generation,
                doc_id,
                file_path,
            )
            return generation
        except Exception as ex:
            logger.warning(
                "Redis invalidation broadcast failed for doc_id=%s file_path=%s: %s",
                doc_id,
                file_path,
                ex,
            )
            return None

    def register_callback(self, callback: Callable[[str, str, int], None]) -> None:
        """Register ``callback(doc_id, file_path, generation)`` for remote invalidations."""
        cache = self._cache
        with cache._lock:
            if callback not in cache._invalidation_callbacks:
                cache._invalidation_callbacks.append(callback)

    def check_generation(self) -> int | None:
        """Poll the shared generation key and apply remote invalidation if it advanced."""
        cache = self._cache
        inv_client = cache._invalidation_client()
        if inv_client is None:
            return None
        try:
            raw_generation = inv_client.get(RAG_INVALIDATION_GENERATION_KEY)
            if raw_generation is None:
                return cache._invalidation_generation
            generation = int(cache._as_text(raw_generation).strip())
            if generation <= cache._invalidation_generation:
                return generation

            doc_id = file_path = ""
            latest_raw = inv_client.get(RAG_INVALIDATION_LATEST_KEY)
            if latest_raw is not None:
                try:
                    latest = json.loads(cache._as_text(latest_raw))
                    doc_id = str(latest.get("doc_id", ""))
                    file_path = str(latest.get("file_path", ""))
                except (TypeError, ValueError):
                    pass

            cache._invalidation_generation = generation
            with cache._lock:
                cache._cache.clear()
                cache._semantic_entries.clear()

            # Clear L2 values too. Advancing the generation without deleting
            # Redis keys leaves stale values that are immediately rehydrated
            # into L1. Only keys whose embedded generation is older than the
            # new one are deleted: a value written after this generation by a
            # faster replica is fresh and must survive. This also avoids any
            # indiscriminate cross-tenant flush.
            removed_l2 = 0
            try:
                stale_keys: list[Any] = []
                for key in cache._iter_redis_keys(RAG_CACHE_KEY_PREFIX + "*"):
                    if not cache._is_value_key(key):
                        continue
                    raw_val = cache._redis_client.get(key)
                    if raw_val is None:
                        continue
                    value_gen: int | None = None
                    try:
                        parsed = json.loads(cache._as_text(raw_val))
                        if isinstance(parsed, dict) and isinstance(
                            parsed.get("generation"), int
                        ):
                            value_gen = int(parsed["generation"])
                    except (TypeError, ValueError):
                        value_gen = None  # legacy value without generation metadata
                    if value_gen is None or value_gen < generation:
                        stale_keys.append(key)
                for start in range(0, len(stale_keys), 500):
                    batch = stale_keys[start : start + 500]
                    pipe = cache._redis_client.pipeline()
                    for key in batch:
                        pipe.delete(key)
                    pipe.execute()
                    removed_l2 += len(batch)
            except Exception as ex:
                logger.warning("Could not purge stale RAG L2 keys after invalidation: %s", ex)

            logger.info(
                "Applied remote RAG invalidation generation=%s doc_id=%s file_path=%s; "
                "cleared local L1 cache and %s stale L2 keys.",
                generation,
                doc_id,
                file_path,
                removed_l2,
            )
            for callback in list(cache._invalidation_callbacks):
                try:
                    callback(doc_id, file_path, generation)
                except Exception as ex:
                    logger.warning("RAG invalidation callback failed: %s", ex)
            return generation
        except Exception as ex:
            logger.warning("Could not check RAG invalidation generation: %s", ex)
            return None
