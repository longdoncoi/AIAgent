"""Cross-replica invalidation for the multi-tier RAG cache.

``RAGInvalidationManager`` owns the Redis generation counter, pub/sub
broadcast, callback registry, and selective L1/L2 deletion. ``RAGCache``
composes it so the cache class can focus on read/write and stampede control.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

from src.agentic.cache.rag_cache_support import (
    RAG_CACHE_KEY_PREFIX,
    RAG_INVALIDATION_CHANNEL,
    RAG_INVALIDATION_GENERATION_KEY,
    RAG_INVALIDATION_LATEST_KEY,
    cache_index_keys,
)

if TYPE_CHECKING:
    from src.agentic.cache.rag_cache import RAGCache

logger = logging.getLogger(__name__)


async def poll_rag_invalidation(stop: asyncio.Event, *, interval: float = 5.0) -> None:
    """Poll the shared generation key without duplicating lifecycle code."""
    from src.agentic.cache.rag_cache import get_rag_cache

    cache = get_rag_cache()
    while not stop.is_set():
        try:
            await asyncio.to_thread(cache.check_invalidation_generation)
        except Exception as exc:  # observability must never crash the poller
            logger.warning("RAG invalidation poll failed: %s", exc)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval)


def _clear_legacy_l2_values(cache: RAGCache, generation: int) -> int:
    """Clean old unindexed values for Redis clients predating the index schema."""
    redis_client = cache._redis_client
    if redis_client is None:
        return 0
    stale: list[object] = []
    for key in cache._iter_redis_keys(RAG_CACHE_KEY_PREFIX + "*"):
        if not cache._is_value_key(key):
            continue
        raw_value = redis_client.get(key)
        try:
            payload = json.loads(cache._as_text(raw_value))
            value_generation = int(payload.get("generation", 0))
        except (TypeError, ValueError, json.JSONDecodeError):
            value_generation = 0
        if value_generation <= generation:
            stale.append(key)
    if stale:
        redis_client.delete(*stale)
    return len(stale)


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

    def _collect_targets(
        self, source: str, tenant_id: str | None = None
    ) -> tuple[list[str], list[int], list[object]]:
        """Find matching L1 keys, semantic indexes and L2 keys without mutating state."""
        cache = self._cache
        norm_source = source.lower().strip()
        exact_keys: list[str] = []
        semantic_indexes: list[int] = []
        with cache._lock:
            for key, (_, result, meta) in cache._cache.items():
                if tenant_id and str(meta.get("tenant_id") or "").strip().lower() != tenant_id:
                    continue
                if cache._source_matches(norm_source, meta, result):
                    exact_keys.append(key)
            for idx, entry in enumerate(cache._semantic_entries):
                entry_metadata = entry.get("metadata", {})
                if tenant_id and str(entry_metadata.get("tenant_id") or "").strip().lower() != tenant_id:
                    continue
                if cache._source_matches(
                    norm_source,
                    entry_metadata,
                    entry.get("result", ""),
                    entry.get("query", ""),
                    entry.get("scope", ""),
                ):
                    semantic_indexes.append(idx)

        redis_keys: list[object] = []
        if cache._redis_client is not None and norm_source:
            try:
                index_keys: set[str] = set()
                for field in ("source", "file_path", "doc_id", "sources", "document_ids"):
                    index_keys.update(cache_index_keys({field: norm_source}))
                indexed_keys = cache._l2_index_candidates(tuple(index_keys), time.time())
                candidate_keys = (
                    sorted(indexed_keys)
                    if indexed_keys is not None
                    else [
                        key
                        for key in cache._iter_redis_keys(RAG_CACHE_KEY_PREFIX + "*")
                        if cache._is_value_key(key)
                    ]
                )
                for start in range(0, len(candidate_keys), 500):
                    batch = candidate_keys[start : start + 500]
                    raw_values = self._batch_get(batch)
                    for key, raw_val in zip(batch, raw_values, strict=False):
                        if raw_val is None:
                            continue
                        raw_text = cache._as_text(raw_val)
                        if tenant_id:
                            try:
                                payload = json.loads(raw_text)
                                metadata = payload.get("metadata", {})
                                if str(metadata.get("tenant_id") or "").strip().lower() != tenant_id:
                                    continue
                            except (TypeError, ValueError):
                                continue
                        if norm_source in raw_text.lower():
                            redis_keys.append(key)
            except Exception as ex:
                logger.warning("Redis selective invalidation scan failed: %s", ex)
        return exact_keys, semantic_indexes, redis_keys

    def _batch_get(self, keys: Sequence[object]) -> list[object]:
        """Fetch a batch of Redis keys, using mget/pipeline with a get fallback."""
        client = self._cache._redis_client
        if client is None or not keys:
            return []
        mget = getattr(client, "mget", None)
        if callable(mget):
            return list(mget(keys))
        try:
            pipe = client.pipeline()
            if callable(getattr(pipe, "get", None)):
                for key in keys:
                    pipe.get(key)
                return list(pipe.execute())
        except Exception:
            pass
        return [client.get(key) for key in keys]

    def _apply_targets(
        self, exact_keys: list[str], semantic_indexes: list[int], redis_keys: list[object]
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
                for redis_key in redis_keys:
                    pipe.delete(cast(str | bytes, redis_key))
                pipe.execute()
                removed += len(redis_keys)
            except Exception as ex:
                logger.warning("Redis selective invalidation delete failed: %s", ex)
        return removed

    def invalidate_by_source(self, source: str, tenant_id: str | None = None) -> int:
        """Selectively invalidate cached RAG entries associated with a document."""
        if not source:
            return 0
        normalized_tenant = tenant_id.strip().lower() if tenant_id else None
        targets = self._collect_targets(source, normalized_tenant)
        removed = self._apply_targets(*targets)
        logger.info("Selectively invalidated %s RAG cache entries for source '%s'.", removed, source)
        return removed

    async def ainvalidate_by_source(self, source: str, tenant_id: str | None = None) -> int:
        """Async counterpart of :meth:`invalidate_by_source`."""
        return await asyncio.to_thread(self.invalidate_by_source, source, tenant_id)

    def invalidate_or_noop(self, source: str, tenant_id: str | None = None) -> int:
        """Invalidate matching entries, or do nothing when none match."""
        if not source:
            return 0
        targets = self._collect_targets(source, tenant_id)
        if not any(targets):
            logger.info(
                "RAG invalidation for source '%s' matched no keys; no-op (cache left intact).",
                source,
            )
            return 0
        removed = self._apply_targets(*targets)
        logger.info("Selectively invalidated %s RAG cache entries for source '%s'.", removed, source)
        return removed

    async def ainvalidate_or_noop(self, source: str, tenant_id: str | None = None) -> int:
        """Async counterpart of :meth:`invalidate_or_noop`."""
        return await asyncio.to_thread(self.invalidate_or_noop, source, tenant_id)

    def invalidate_document(self, doc_id: str, tenant_id: str | None = None) -> int:
        """Selectively invalidate cache entries for a specific document identifier."""
        return self.invalidate_by_source(doc_id, tenant_id)

    def invalidate_by_owner(self, owner_id: str, tenant_id: str | None = None) -> int:
        """Remove only cache entries carrying the requested owner/tenant metadata."""
        if not owner_id:
            return 0
        cache = self._cache
        exact_keys: list[str] = []
        semantic_indexes: list[int] = []
        normalized_tenant = tenant_id.strip().lower() if tenant_id else None
        with cache._lock:
            for key, (_, _result, metadata) in cache._cache.items():
                if str(metadata.get("owner_id") or "") != owner_id:
                    continue
                if normalized_tenant and str(metadata.get("tenant_id") or "").lower() != normalized_tenant:
                    continue
                exact_keys.append(key)
            for idx, entry in enumerate(cache._semantic_entries):
                metadata = entry.get("metadata", {})
                if str(metadata.get("owner_id") or "") != owner_id:
                    continue
                if normalized_tenant and str(metadata.get("tenant_id") or "").lower() != normalized_tenant:
                    continue
                semantic_indexes.append(idx)
        redis_keys: list[object] = []
        if cache._redis_client is not None:
            try:
                indexed_keys = cache._l2_index_candidates(
                    cache_index_keys({"owner_id": owner_id}), time.time()
                )
                keys = (
                    sorted(indexed_keys)
                    if indexed_keys is not None
                    else [
                        key for key in cache._iter_redis_keys(RAG_CACHE_KEY_PREFIX + "*")
                        if cache._is_value_key(key)
                    ]
                )
                for start in range(0, len(keys), 500):
                    for key, raw in zip(keys[start : start + 500], self._batch_get(keys[start : start + 500]), strict=False):
                        if raw is None:
                            continue
                        try:
                            payload = json.loads(cache._as_text(raw))
                            metadata = payload.get("metadata", {})
                        except (TypeError, ValueError):
                            continue
                        if str(metadata.get("owner_id") or "") != owner_id:
                            continue
                        if normalized_tenant and str(metadata.get("tenant_id") or "").lower() != normalized_tenant:
                            continue
                        redis_keys.append(key)
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("Redis owner-scoped invalidation scan failed: %s", exc)
        return self._apply_targets(exact_keys, semantic_indexes, redis_keys)

    def publish_invalidation(
        self,
        doc_id: str,
        file_path: str,
        tenant_id: str | None = None,
        owner_id: str | None = None,
    ) -> int | None:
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
            payload_dict: dict[str, object] = {
                "doc_id": doc_id,
                "file_path": file_path,
                "generation": generation,
                "ts": time.time(),
            }
            if tenant_id:
                payload_dict["tenant_id"] = tenant_id.strip().lower()
            if owner_id:
                payload_dict["owner_id"] = owner_id.strip()
            message = json.dumps(payload_dict, ensure_ascii=False)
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

            doc_id = file_path = target_tenant = target_owner = ""
            latest_raw = inv_client.get(RAG_INVALIDATION_LATEST_KEY)
            if latest_raw is not None:
                try:
                    latest = json.loads(cache._as_text(latest_raw))
                    doc_id = str(latest.get("doc_id", ""))
                    file_path = str(latest.get("file_path", ""))
                    target_tenant = str(latest.get("tenant_id", ""))
                    target_owner = str(latest.get("owner_id", ""))
                except (TypeError, ValueError):
                    pass

            cache._invalidation_generation = generation
            # When an owner_id or tenant_id is attached to the invalidation
            # event, only evict matching entries so other tenants' warm caches
            # stay intact.
            if target_owner:
                removed = self.invalidate_by_owner(
                    target_owner, tenant_id=target_tenant or None
                )
                logger.info(
                    "Applied owner-scoped remote RAG invalidation generation=%s "
                    "tenant_id=%s owner_id=%s; removed %s entries.",
                    generation,
                    target_tenant or None,
                    target_owner,
                    removed,
                )
            elif target_tenant:
                removed = self.invalidate_by_source(doc_id, tenant_id=target_tenant)
                if file_path and file_path != doc_id:
                    removed += self.invalidate_by_source(file_path, tenant_id=target_tenant)
                logger.info(
                    "Applied tenant-scoped remote RAG invalidation generation=%s "
                    "tenant_id=%s doc_id=%s file_path=%s; removed %s entries.",
                    generation,
                    target_tenant,
                    doc_id,
                    file_path,
                    removed,
                )
            else:
                with cache._lock:
                    cache._cache.clear()
                    cache._semantic_entries.clear()
                # New Redis deployments use provenance sorted-set indexes and
                # therefore fence global L2 invalidation without scanning. A
                # minimal/legacy Redis client has no index primitives; retain a
                # compatibility cleanup for that explicitly unsupported case.
                if not all(
                    callable(getattr(inv_client, method, None))
                    for method in ("zadd", "zrangebyscore", "zremrangebyscore")
                ):
                    _clear_legacy_l2_values(cache, generation)
                logger.info(
                    "Applied remote RAG invalidation generation=%s doc_id=%s file_path=%s; "
                    "cleared local L1 cache; L2 values are fenced lazily by generation "
                    "without an O(N) scan.",
                    generation,
                    doc_id,
                    file_path,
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
