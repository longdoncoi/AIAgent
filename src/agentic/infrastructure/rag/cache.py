"""Tenant-generation-aware multi-tier RAG cache (L1 LRU + L2 cache Redis, state Redis gen)."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence

from redis.asyncio import Redis

from src.agentic.infrastructure.observability.metrics import (
    CACHE_OPERATIONS_TOTAL,
    RAG_CACHE_HITS_TOTAL,
    RAG_CACHE_MISSES_TOTAL,
    RAG_CACHE_TIER_HITS_TOTAL,
)
from src.agentic.ports.rag import RetrievedChunk


class RAGRetrievalCache:
    """L1/L2 cache with durable tenant generation counter on noeviction state Redis."""

    def __init__(
        self,
        *,
        cache_redis: Redis | None = None,
        state_redis: Redis | None = None,
        max_entries: int = 2048,
        ttl_seconds: int = 3600,
    ) -> None:
        self._cache_redis = cache_redis
        self._state_redis = state_redis
        self._max_entries = max(16, max_entries)
        self._ttl = max(10, ttl_seconds)
        self._l1: OrderedDict[str, tuple[float, int, list[RetrievedChunk]]] = OrderedDict()
        self._local_gen: dict[str, int] = {}
        self._callbacks: list[Callable[[str, str], None]] = []

    def register_invalidation_callback(self, cb: Callable[[str, str], None]) -> None:
        self._callbacks.append(cb)

    async def _current_gen(self, tenant_id: str) -> int:
        if self._state_redis is not None:
            raw = await self._state_redis.get(f"rag:gen:{tenant_id}")
            return int(raw) if raw is not None else 0
        return self._local_gen.get(tenant_id, 0)

    def _l2_key(self, tenant_id: str, gen: int, key: str) -> str:
        return f"rag:cache:{tenant_id}:g{gen}:{key}"

    async def get(self, key: str, *, tenant_id: str) -> list[RetrievedChunk] | None:
        gen = await self._current_gen(tenant_id)
        now = time.monotonic()
        item = self._l1.get(key)
        if item is not None:
            exp, cached_gen, chunks = item
            if exp > now and cached_gen == gen:
                self._l1.move_to_end(key)
                CACHE_OPERATIONS_TOTAL.labels(cache="rag", tier="l1", outcome="hit").inc()
                RAG_CACHE_HITS_TOTAL.inc()
                RAG_CACHE_TIER_HITS_TOTAL.labels(tier="l1").inc()
                return chunks
            self._l1.pop(key, None)
        if self._cache_redis is not None:
            raw = await self._cache_redis.get(self._l2_key(tenant_id, gen, key))
            if raw is not None:
                data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                chunks = [RetrievedChunk(**entry) for entry in data]
                self._store_l1(key, gen, chunks)
                CACHE_OPERATIONS_TOTAL.labels(cache="rag", tier="l2", outcome="hit").inc()
                RAG_CACHE_HITS_TOTAL.inc()
                RAG_CACHE_TIER_HITS_TOTAL.labels(tier="l2").inc()
                return chunks
        CACHE_OPERATIONS_TOTAL.labels(cache="rag", tier="all", outcome="miss").inc()
        RAG_CACHE_MISSES_TOTAL.inc()
        return None

    async def set(self, key: str, *, tenant_id: str, chunks: Sequence[RetrievedChunk]) -> None:
        gen = await self._current_gen(tenant_id)
        chunk_list = list(chunks)
        self._store_l1(key, gen, chunk_list)
        if self._cache_redis is not None:
            payload = json.dumps(
                [
                    {
                        "node_id": c.node_id,
                        "text": c.text,
                        "score": c.score,
                        "source": c.source,
                        "doc_id": c.doc_id,
                        "metadata": c.metadata,
                    }
                    for c in chunk_list
                ],
                ensure_ascii=False,
            )
            await self._cache_redis.set(self._l2_key(tenant_id, gen, key), payload, ex=self._ttl)

    async def invalidate_tenant(self, tenant_id: str, *, source_key: str = "") -> int:
        if self._state_redis is not None:
            new_gen = int(await self._state_redis.incr(f"rag:gen:{tenant_id}"))
        else:
            new_gen = self._local_gen.get(tenant_id, 0) + 1
            self._local_gen[tenant_id] = new_gen
        removed = 0
        for key in list(self._l1.keys()):
            if key.startswith(f"{tenant_id}:"):
                self._l1.pop(key, None)
                removed += 1
        # Fixed v1 bug: trigger callbacks so any lexical/BM25 cache clears cleanly!
        for cb in self._callbacks:
            cb(tenant_id, source_key)
        return removed or new_gen

    def _store_l1(self, key: str, gen: int, chunks: list[RetrievedChunk]) -> None:
        self._l1[key] = (time.monotonic() + self._ttl, gen, chunks)
        self._l1.move_to_end(key)
        while len(self._l1) > self._max_entries:
            self._l1.popitem(last=False)

    async def aclose(self) -> None:
        return None
