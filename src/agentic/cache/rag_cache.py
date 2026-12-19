"""RAG Query and Semantic Retrieval Cache with Multi-Tier (L1 In-Memory + L2 Distributed Redis) Architecture.
``publish_invalidation(doc_id, file_path)`` atomically bumps a shared Redis
generation key and publishes the event on a pub/sub channel. It never raises:
when Redis is unavailable it logs a warning and returns ``None``.

Other replicas can react in either of two ways:

* Poll ``check_invalidation_generation()`` (e.g. from a background task). It
  clears that pod's L1 cache and invokes callbacks registered with
  ``register_invalidation_callback()`` so a process-local retriever can be
  rebuilt.
* Subscribe directly to ``RAG_INVALIDATION_CHANNEL`` with redis pub/sub.

The caller in the same process should use ``invalidate_by_source`` /
``invalidate_or_noop`` (never ``clear``) for its own L1/L2 entries.
"""

import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import Any

from src.agentic.cache.locking import (
    acquire_owned_lock,
    adesynchronize_waiters,
    desynchronize_waiters,
    release_owned_lock,
)
from src.agentic.cache.rag_cache_support import (
    RAG_CACHE_KEY_PREFIX,
    RAG_INVALIDATION_CHANNEL,
    RAG_INVALIDATION_GENERATION_KEY,
    RAG_INVALIDATION_LATEST_KEY,
    RAG_LOCK_PREFIX,
    as_text,
    attach_result_provenance,
    clear_l2_cache,
    filter_fresh_semantic_entries,
    hash_key,
    index_l2_value,
    is_value_key,
    l2_index_candidates,
    redact_payload,
    source_matches,
)
from src.agentic.cache.rag_cache_utils import RAGCacheUtilsMixin
from src.agentic.cache.rag_invalidation import RAGInvalidationManager
from src.agentic.cache.rag_redis_backend import RAGRedisBackend, RedisClient
from src.agentic.cache.semantic_index import append_entry, find_best_match, purge_expired
from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.providers import (
    register_rag_cache_provider as _register_rag_cache_provider,
)
from src.agentic.observability.metrics import (
    RAG_CACHE_HITS_TOTAL,
    RAG_CACHE_MISSES_TOTAL,
    RAG_CACHE_TIER_HITS_TOTAL,
)

logger = logging.getLogger(__name__)
__all__ = [
    "RAG_CACHE_KEY_PREFIX",
    "RAG_INVALIDATION_CHANNEL",
    "RAG_INVALIDATION_GENERATION_KEY",
    "RAG_INVALIDATION_LATEST_KEY",
    "RAG_LOCK_PREFIX",
    "RAGCache",
    "get_rag_cache",
]


class RAGCache(RAGCacheUtilsMixin):
    """Thread-safe Multi-Tier TTL/LRU Cache for RAG retrieval results.

    Tier 1 (L1): Local in-memory LRU cache for ultra-fast pod-local hit.
    Tier 2 (L2): Distributed Redis cache shared across multi-replica Kubernetes clusters.
    """

    def __init__(
        self,
        max_entries: int = 2048,
        default_ttl: int = 3600,
        redis_url: str | None = None,
        enable_redis: bool = False,
        embed_fn: Any | None = None,
        state_redis_url: str | None = None,
    ) -> None:
        self.settings = get_settings()
        self.max_entries = max_entries
        self.default_ttl = default_ttl
        self._cache: OrderedDict[str, tuple[float, str, dict[str, Any]]] = OrderedDict()
        # Generation pair (global, tenant) captured when the L1 value was
        # written. An invalidation for another tenant must not evict this pod's
        # warm entries.
        self._cache_generations: dict[str, tuple[int, int]] = {}
        self._generation_state_cache: dict[str, tuple[float, int, int]] = {}
        self._semantic_entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._inflight_locks: set[str] = set()
        self._hits = 0
        self._misses = 0
        self._semantic_hits = 0
        self._explicit_embed_fn: Any = embed_fn
        self._embed_fn: Any = embed_fn or self._resolve_default_embed_fn()
        self._invalidation_generation = 0
        self._invalidation_callbacks: list[Callable[[str, str, int], None]] = []
        self._invalidation = RAGInvalidationManager(self)
        self._lock_tokens: dict[str, str] = {}

        # Cache values live on an evictable Redis; the invalidation generation
        # is durable security state and must live on the noeviction instance.
        use_redis = bool(
            enable_redis
            or self.settings.enable_redis_cache
            or self.settings.enable_redis_rate_limit
        )
        self._redis_backend = RAGRedisBackend(
            cache_url=redis_url or self.settings.redis_url,
            state_url=state_redis_url or self.settings.redis_state_url,
            enabled=use_redis,
        )

        inv_client = self._invalidation_client()
        # A restarted replica must inherit the shared generation so values
        # written by an older process are recognized as stale immediately.
        if inv_client is not None:
            try:
                raw_generation = inv_client.get(RAG_INVALIDATION_GENERATION_KEY)
                if raw_generation is not None:
                    self._invalidation_generation = int(self._as_text(raw_generation).strip())
            except Exception as ex:  # pragma: no cover - best effort
                logger.debug("Could not read initial RAG invalidation generation: %s", ex)
    @property
    def _redis_client(self) -> RedisClient:
        """Evictable L2 client; a property so tests can inject doubles."""
        return self._redis_backend.cache_client

    @_redis_client.setter
    def _redis_client(self, client: RedisClient) -> None:
        self._redis_backend.cache_client = client

    @property
    def _redis_reconnect_interval(self) -> float:
        """Seconds between failed Redis reconnect attempts."""
        return self._redis_backend.reconnect_interval

    @_redis_reconnect_interval.setter
    def _redis_reconnect_interval(self, value: float) -> None:
        self._redis_backend.reconnect_interval = value

    def _ensure_cache_redis(self) -> RedisClient:
        """Return the L2 client, retrying a failed connection with backoff."""
        return self._redis_backend.ensure_cache()

    def _invalidation_client(self) -> RedisClient:
        """Return the non-evicting state Redis used for invalidation metadata."""
        return self._redis_backend.invalidation_client()

    @staticmethod
    def _as_text(value: object) -> str:
        """Delegate Redis value decoding to the stateless support module."""
        return as_text(value)
    def _iter_redis_keys(self, pattern: str) -> Iterator[str]:
        """Non-blocking SCAN_ITER over L2 keys; never issue KEYS on the hot path."""
        client = self._ensure_cache_redis()
        if client is None:
            return
        scan_iter = getattr(client, "scan_iter", None)
        if callable(scan_iter):
            yield from scan_iter(match=pattern, count=500)
        else:  # pragma: no cover - only legacy/minimal Redis clients
            yield from client.keys(pattern)

    @staticmethod
    def _is_value_key(key: str) -> bool:
        """Delegate value-key classification to the stateless support module."""
        return is_value_key(key)

    def _index_l2_value(
        self, redis_client: RedisClient, redis_key: str, metadata: dict[str, Any], expire_at: float
    ) -> None:
        """Index one L2 value for bounded source/owner invalidation lookups."""
        index_l2_value(redis_client, redis_key, metadata, expire_at, logger)

    def _l2_index_candidates(self, index_keys: tuple[str, ...], now: float) -> set[str] | None:
        """Resolve live L2 keys from sorted-set indexes, or ``None`` if unsupported."""
        return l2_index_candidates(self._redis_client, index_keys, now, logger)

    def _hash_key(self, query: str, top_k: int, **kwargs: Any) -> str:
        """Delegate tenant/domain-scoped key derivation to the support module."""
        return hash_key(query, top_k, **kwargs)

    def _current_generation(self) -> int:
        """Read the shared generation from L2, falling back to the local value."""
        inv_client = self._invalidation_client()
        if inv_client is not None:
            try:
                raw = inv_client.get(RAG_INVALIDATION_GENERATION_KEY)
                if raw is not None:
                    return int(self._as_text(raw).strip())
            except Exception as ex:  # pragma: no cover - best effort
                logger.debug("Could not read RAG invalidation generation: %s", ex)
        return self._invalidation_generation

    def _read_generation_state(
        self, tenant_id: str | None = None, *, force: bool = False
    ) -> tuple[int, int]:
        """Return ``(global, tenant)`` generations, cached briefly for L1 hits.

        A shared Redis read on every L1 hit would erase the latency benefit of
        the local tier; a short TTL bounds cross-pod staleness to ~1 second
        while still preventing a stale local copy from being served after an
        invalidation.
        """
        cache_key = str(tenant_id or "").strip().lower()
        now = time.time()
        if not force:
            cached = self._generation_state_cache.get(cache_key)
            if cached is not None and now - cached[0] < 1.0:
                return cached[1], cached[2]
        state = self._invalidation.generation_state(cache_key or None)
        self._generation_state_cache[cache_key] = (now, state[0], state[1])
        return state

    def get(self, query: str, top_k: int = 5, **kwargs: Any) -> str | None:
        """Retrieves cached result if still valid (checking L1 memory then L2 Redis)."""
        if not self.settings.enable_rag_cache:
            return None

        kwargs.setdefault("domain", "general")
        key = self._hash_key(query, top_k, **kwargs)
        now = time.time()

        # 1. Check L1 In-Memory Cache (never perform Redis I/O while holding self._lock)
        l1_candidate: tuple[float, str, dict[str, object], tuple[int, int]] | None = None
        with self._lock:
            if key in self._cache:
                expire_at, value, meta = self._cache[key]
                if now < expire_at:
                    l1_candidate = (
                        expire_at, value, meta, self._cache_generations.get(key, (0, 0))
                    )
                else:
                    del self._cache[key]
                    self._cache_generations.pop(key, None)

        if l1_candidate is not None:
            _expire_at, value, meta, (written_global, written_tenant) = l1_candidate
            required_global, required_tenant = self._read_generation_state(
                str(meta.get("tenant_id") or "") or None)
            if written_global >= required_global and written_tenant >= required_tenant:
                with self._lock:
                    if key in self._cache:
                        self._cache.move_to_end(key)
                    self._hits += 1
                RAG_CACHE_HITS_TOTAL.inc()
                RAG_CACHE_TIER_HITS_TOTAL.labels(tier="l1").inc()
                logger.debug("RAG Cache L1 HIT (key=%s)", key[:8])
                return value
            # A remote invalidation advanced this tenant's fence while
            # no poll had run yet. Drop the local copy immediately.
            with self._lock:
                self._cache.pop(key, None)
                self._cache_generations.pop(key, None)
        # 2. Check L2 Distributed Redis Cache
        redis_client = self._ensure_cache_redis()
        if redis_client is not None:
            try:
                redis_key = RAG_CACHE_KEY_PREFIX + key
                cached_data = redis_client.get(redis_key)
                if cached_data is not None:
                    # Deserialize and populate back into L1
                    text_data = self._as_text(cached_data)
                    payload = (
                        json.loads(text_data)
                        if text_data.startswith("{")
                        else {"result": text_data}
                    )
                    # Generation embedded in the value is the authoritative
                    # freshness check: if a remote invalidation advanced the
                    # generation after this value was written, ignore it even
                    # when its key survived a partial deletion.
                    meta_raw = payload.get("metadata", {})
                    meta_val = meta_raw if isinstance(meta_raw, dict) else {}
                    required_global, required_tenant = self._read_generation_state(
                        str(meta_val.get("tenant_id") or "") or None
                    )
                    cached_global = payload.get("global_generation", 0)
                    cached_tenant = payload.get("tenant_generation", 0)
                    stale = not (
                        isinstance(cached_global, int)
                        and isinstance(cached_tenant, int)
                        and cached_global >= required_global
                        and cached_tenant >= required_tenant
                    )
                    if not stale:
                        # Legacy values predate per-tenant fencing; fall back
                        # to the event-sequence generation for them.
                        cached_generation = payload.get("generation")
                        if (
                            isinstance(cached_generation, int)
                            and payload.get("global_generation") is None
                            and payload.get("tenant_generation") is None
                            and cached_generation < self._current_generation()
                        ):
                            stale = True
                    if stale:
                        redis_client.delete(redis_key)
                    else:
                        result_val = str(payload.get("result", text_data))
                        ttl_left = max(60, int(redis_client.ttl(redis_key)))
                        with self._lock:
                            if len(self._cache) >= self.max_entries:
                                evicted, _ = self._cache.popitem(last=False)
                                self._cache_generations.pop(evicted, None)
                            self._cache[key] = (now + ttl_left, result_val, meta_val)
                            self._cache_generations[key] = (int(cached_global), int(cached_tenant))
                        self._hits += 1
                        RAG_CACHE_HITS_TOTAL.inc()
                        RAG_CACHE_TIER_HITS_TOTAL.labels(tier="l2").inc()
                        logger.debug("RAG Cache L2 (Redis) HIT (key=%s)", key[:8])
                        return str(result_val)
            except Exception as ex:
                logger.debug("Redis L2 read exception in RAGCache: %s", ex)

        with self._lock:
            self._misses += 1
        RAG_CACHE_MISSES_TOTAL.inc()
        return None

    def set(
        self,
        query: str,
        result: str,
        top_k: int = 5,
        ttl: int | None = None,
        metadata: dict[str, Any] | None = None,
        expected_generation: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> None:
        """Stores retrieval result in both L1 memory and L2 distributed Redis."""
        if not self.settings.enable_rag_cache:
            return

        kwargs.setdefault("domain", "general")
        key = self._hash_key(query, top_k, **kwargs)
        effective_ttl = ttl if ttl is not None else self.settings.rag_cache_ttl_seconds
        expire_at = time.time() + effective_ttl

        effective_metadata = dict(metadata or {})
        # Store the authoritative scope alongside the value so RTBF can
        # selectively erase every cache record belonging to one tenant.
        effective_metadata["_scope"] = str(kwargs.get("scope", ""))

        effective_result = self._maybe_redact(result)
        generation_global, generation_tenant = self._read_generation_state(
            self._tenant_key_from_entry(effective_metadata, kwargs.get("scope", "")),
            force=True,
        )
        if expected_generation is not None and (
            generation_global,
            generation_tenant,
        ) != expected_generation:
            logger.debug(
                "Skipping RAG cache write (key=%s): generation changed during retrieval (%s -> %s).",
                key[:8],
                expected_generation,
                (generation_global, generation_tenant),
            )
            return

        # 1. Set in L1 In-Memory Cache (same redaction invariant as L2)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            elif len(self._cache) >= self.max_entries:
                evicted, _ = self._cache.popitem(last=False)
                self._cache_generations.pop(evicted, None)
            self._cache[key] = (expire_at, effective_result, effective_metadata)
            self._cache_generations[key] = (
                generation_global,
                generation_tenant,
            )
        # 2. Set in L2 Distributed Redis Cache. Never persist raw retrieved
        #    document text or PII into the shared Redis instance.
        redis_client = self._ensure_cache_redis()
        if redis_client is not None:
            try:
                redis_key = RAG_CACHE_KEY_PREFIX + key
                payload = redact_payload(
                    {
                        "result": effective_result,
                        "metadata": effective_metadata,
                        "generation": self._current_generation(),
                        "global_generation": generation_global,
                        "tenant_generation": generation_tenant,
                    }
                )
                redis_client.set(
                    redis_key, json.dumps(payload, ensure_ascii=False, default=str),
                    ex=effective_ttl,
                )
                self._index_l2_value(redis_client, redis_key, effective_metadata, expire_at)
                logger.debug("RAG Cache L2 (Redis) SET (key=%s, TTL=%ss)", key[:8], effective_ttl)
            except Exception as ex:
                logger.debug("Redis L2 write exception in RAGCache: %s", ex)

    def _active_embed_fn(self) -> tuple[Any | None, str]:
        """Resolve active embedding callable lazily so late embedder init takes effect."""
        if self._explicit_embed_fn is not None:
            return self._explicit_embed_fn, "explicit"
        if self._embed_fn is not None:
            return self._embed_fn, "neural"
        resolved = self._resolve_default_embed_fn()
        if resolved is not None:
            self._embed_fn = resolved
            return resolved, "neural"
        return None, "trigram"

    def set_embed_fn(self, embed_fn: Any) -> None:
        """Sets or updates the dense embedding function used for semantic vector extraction."""
        self._explicit_embed_fn = embed_fn
        self._embed_fn = embed_fn

    def _get_embedding_with_kind(self, text: str) -> tuple[list[float], str]:
        embed_fn, kind = self._active_embed_fn()
        if embed_fn is not None:
            try:
                vec = embed_fn(text)
                if isinstance(vec, (list, tuple)) and len(vec) > 0:
                    return list(vec), kind
            except Exception as e:
                logger.debug(
                    f"Custom embed_fn call failed ({e}). Falling back to pseudo-dense vector."
                )
        return self._generate_text_vector(text), "trigram"

    def get_embedding(self, text: str) -> list[float]:
        """Generates embedding vector for query comparison.

        Uses registered neural embed_fn (resolved lazily if initialized after
        cache creation) when available, otherwise falls back to n-gram vectors.
        """
        vec, _ = self._get_embedding_with_kind(text)
        return vec
    async def _aget_embedding_with_kind(self, text: str) -> tuple[list[float], str]:
        embed_fn, kind = self._active_embed_fn()
        if embed_fn is not None:
            try:
                import inspect

                if inspect.iscoroutinefunction(embed_fn):
                    vec = await embed_fn(text)
                else:
                    vec = await asyncio.to_thread(embed_fn, text)
                if isinstance(vec, (list, tuple)) and len(vec) > 0:
                    return list(vec), kind
            except Exception as e:
                logger.debug(
                    f"Custom async embed_fn call failed ({e}). Falling back to pseudo-dense vector."
                )
        return self._generate_text_vector(text), "trigram"

    async def aget_embedding(self, text: str) -> list[float]:
        """Asynchronously generates embedding vector for query comparison."""
        vec, _ = await self._aget_embedding_with_kind(text)
        return vec

    def get_semantic(
        self,
        query: str,
        domain: str = "general",
        top_k: int = 5,
        query_vector: list[float] | None = None,
        embed_kind: str | None = None,
        **kwargs: Any,
    ) -> str | None:
        """Retrieves cached result matching semantic similarity >= domain threshold."""
        if not self.settings.enable_rag_cache:
            return None

        # 1. Exact match check first (domain is part of the key).
        exact_hit = self.get(query, top_k=top_k, domain=domain, **kwargs)
        if exact_hit is not None:
            return exact_hit

        if not self.settings.enable_semantic_cache:
            return None

        now = time.time()
        threshold = self.get_domain_threshold(domain)
        if query_vector is not None:
            target_vec = query_vector
            target_kind = embed_kind or ("explicit" if query_vector else "trigram")
        else:
            target_vec, target_kind = self._get_embedding_with_kind(query)
        strict_embed = is_strict_env(self.settings) or bool(
            getattr(self.settings, "require_embedding_service", False)
        )
        if strict_embed and target_kind == "trigram":
            # In staging/production or when embeddings are required, never serve
            # paraphrased matches computed solely from lexical trigram hashes.
            return None

        with self._lock:
            self._semantic_entries = purge_expired(self._semantic_entries, now)
            entries_snapshot = list(self._semantic_entries)
        if entries_snapshot:
            fresh_entries, stale_entry_ids = filter_fresh_semantic_entries(
                entries_snapshot,
                lambda tenant: self._read_generation_state(tenant, force=True),
            )
            if stale_entry_ids:
                with self._lock:
                    self._semantic_entries = [
                        entry
                        for entry in self._semantic_entries
                        if id(entry) not in stale_entry_ids
                    ]
            entries_snapshot = fresh_entries
        match = find_best_match(
            entries_snapshot,
            query=query,
            target_vec=target_vec,
            target_kind=target_kind,
            domain=domain,
            top_k=top_k,
            scope=str(kwargs.get("scope", "")),
            threshold=threshold,
            quantifier_tokens=self._quantifier_tokens,
            entity_tokens=self._entity_tokens,
            is_sensitive_domain=self._is_sensitive_domain,
            similarity=self._compute_similarity,
        )
        if match is not None:
            best_candidate, best_score = match
            with self._lock:
                self._hits += 1
                self._semantic_hits += 1
            RAG_CACHE_HITS_TOTAL.inc()
            RAG_CACHE_TIER_HITS_TOTAL.labels(tier="semantic").inc()
            logger.debug(
                f"RAG Cache Semantic HIT for domain='{domain}' "
                f"(score={best_score:.4f} >= threshold={threshold:.2f})"
            )
            return str(best_candidate["result"])

        return None

    def set_semantic(
        self,
        query: str,
        result: str,
        domain: str = "general",
        top_k: int = 5,
        query_vector: list[float] | None = None,
        ttl: int | None = None,
        metadata: dict[str, Any] | None = None,
        scope: str = "",
        embed_kind: str | None = None,
        expected_generation: tuple[int, int] | None = None,
    ) -> None:
        """Stores query result in both exact match cache and semantic entry list."""
        effective_result = self._maybe_redact(result)
        effective_metadata = attach_result_provenance(metadata, effective_result)
        self.set(
            query,
            effective_result,
            top_k=top_k,
            ttl=ttl,
            metadata=effective_metadata,
            expected_generation=expected_generation,
            scope=scope,
            domain=domain,
        )
        if not self.settings.enable_semantic_cache:
            return

        effective_ttl = ttl if ttl is not None else self.settings.rag_cache_ttl_seconds
        expire_at = time.time() + effective_ttl
        if query_vector is not None:
            target_vec = query_vector
            target_kind = embed_kind or "explicit"
        else:
            target_vec, target_kind = self._get_embedding_with_kind(query)
        entry_tenant = self._tenant_key_from_entry(effective_metadata, scope)
        generation_global, generation_tenant = self._read_generation_state(
            entry_tenant, force=True
        )
        if expected_generation is not None and (
            generation_global,
            generation_tenant,
        ) != expected_generation:
            return

        entry = {
            # The semantic index is pod-local but still part of RTBF scope:
            # never retain the raw query text when it may carry PII.
            "query": str(self._maybe_redact(query)),
            "vector": target_vec,
            "embed_kind": target_kind,
            "quantifiers": self._quantifier_tokens(query),
            "entities": self._entity_tokens(query),
            "domain": domain.lower().strip(),
            "result": effective_result,
            "top_k": top_k,
            "expire_at": expire_at,
            "metadata": effective_metadata,
            "scope": scope,
            "global_generation": generation_global,
            "tenant_generation": generation_tenant,
        }

        with self._lock:
            append_entry(self._semantic_entries, entry, self.max_entries)
    def acquire_lock(self, key: str, timeout: float = 5.0) -> bool:
        """Acquires a distributed Redis or in-memory lock for a key to prevent cache stampede.

        The Redis lock carries a unique ownership token so a slow computation
        that outlives its TTL can never delete another request's lock.
        """
        token = acquire_owned_lock(
            self._ensure_cache_redis(),
            RAG_LOCK_PREFIX,
            key,
            timeout,
            self._inflight_locks,
            self._lock,
        )
        if token is None:
            return False
        with self._lock:
            self._lock_tokens[key] = token
        return True

    def release_lock(self, key: str) -> None:
        """Releases the stampede lock for a key (only if still owned by us)."""
        with self._lock:
            token = self._lock_tokens.pop(key, None)
        release_owned_lock(
            self._redis_client,
            RAG_LOCK_PREFIX,
            key,
            token,
            self._inflight_locks,
            self._lock,
        )

    async def get_or_compute_async(
        self,
        query: str,
        compute_fn: Any,
        top_k: int = 5,
        ttl: int | None = None,
        timeout: float = 5.0,
        domain: str = "general",
        query_vector: list[float] | None = None,
        scope: str = "",
        cache_scope_fn: Callable[[], str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Stampede-guarded async retrieval with adaptive semantic caching."""
        target_vec = query_vector
        target_kind = "explicit" if query_vector is not None else None
        if target_vec is None:
            target_vec, target_kind = await self._aget_embedding_with_kind(query)

        cached = await asyncio.to_thread(
            self.get_semantic,
            query,
            domain,
            top_k,
            target_vec,
            target_kind,
            scope=scope,
        )
        if cached is not None:
            return cached

        key = self._hash_key(query, top_k, scope=scope)
        has_lock = await asyncio.to_thread(self.acquire_lock, key, timeout)

        if has_lock:
            try:
                import inspect

                snapshot_tenant = self._tenant_key_from_entry(metadata, scope)
                expected_generation = await asyncio.to_thread(
                    self._read_generation_state, snapshot_tenant, force=True
                )
                if inspect.iscoroutinefunction(compute_fn):
                    computed = await compute_fn()
                else:
                    computed = await asyncio.to_thread(compute_fn)
                effective_computed = self._maybe_redact(str(computed))
                write_scope = cache_scope_fn() if cache_scope_fn is not None else scope
                await asyncio.to_thread(
                    self.set_semantic,
                    query,
                    effective_computed,
                    domain,
                    top_k,
                    target_vec,
                    ttl,
                    metadata,
                    write_scope,
                    target_kind,
                    expected_generation,
                )
                return effective_computed
            finally:
                await asyncio.to_thread(self.release_lock, key)
        else:
            start_wait = time.time()
            while time.time() - start_wait < timeout:
                await asyncio.sleep(0.05)
                cached = await asyncio.to_thread(
                    self.get_semantic,
                    query,
                    domain,
                    top_k,
                    target_vec,
                    target_kind,
                    scope=scope,
                )
                if cached is not None:
                    return cached
            # Jitter prevents every timed-out waiter from recomputing in lockstep.
            await adesynchronize_waiters()
            import inspect

            if inspect.iscoroutinefunction(compute_fn):
                return self._maybe_redact(str(await compute_fn()))
            return self._maybe_redact(str(await asyncio.to_thread(compute_fn)))

    def get_or_compute(
        self,
        query: str,
        compute_fn: Any,
        top_k: int = 5,
        ttl: int | None = None,
        timeout: float = 5.0,
        domain: str = "general",
        query_vector: list[float] | None = None,
        scope: str = "",
        cache_scope_fn: Callable[[], str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Synchronous stampede-guarded retrieval with adaptive semantic caching."""
        target_vec = query_vector
        target_kind = "explicit" if query_vector is not None else None
        if target_vec is None:
            target_vec, target_kind = self._get_embedding_with_kind(query)

        cached = self.get_semantic(
            query,
            domain=domain,
            top_k=top_k,
            query_vector=target_vec,
            embed_kind=target_kind,
            scope=scope,
        )
        if cached is not None:
            return cached

        key = self._hash_key(query, top_k, scope=scope)
        has_lock = self.acquire_lock(key, timeout=timeout)

        if has_lock:
            try:
                snapshot_tenant = self._tenant_key_from_entry(metadata, scope)
                expected_generation = self._read_generation_state(
                    snapshot_tenant, force=True
                )
                computed = self._maybe_redact(str(compute_fn()))
                write_scope = cache_scope_fn() if cache_scope_fn is not None else scope
                self.set_semantic(
                    query,
                    computed,
                    domain=domain,
                    top_k=top_k,
                    query_vector=target_vec,
                    ttl=ttl,
                    metadata=metadata,
                    scope=write_scope,
                    embed_kind=target_kind,
                    expected_generation=expected_generation,
                )
                return computed
            finally:
                self.release_lock(key)
        else:
            start_wait = time.time()
            while time.time() - start_wait < timeout:
                time.sleep(0.05)
                cached = self.get_semantic(
                    query,
                    domain=domain,
                    top_k=top_k,
                    query_vector=target_vec,
                    embed_kind=target_kind,
                    scope=scope,
                )
                if cached is not None:
                    return cached
            desynchronize_waiters()
            return self._maybe_redact(str(compute_fn()))

    @staticmethod
    def _source_matches(
        norm_source: str,
        metadata: object,
        result: object,
        query: object = "",
        scope: object = "",
    ) -> bool:
        """Delegate source matching to the stateless support module."""
        return source_matches(norm_source, metadata, result, query, scope)
    def invalidate_by_source(self, source: str, tenant_id: str | None = None) -> int:
        """Selectively invalidate cached RAG entries associated with a document."""
        return self._invalidation.invalidate_by_source(source, tenant_id=tenant_id)

    async def ainvalidate_by_source(self, source: str, tenant_id: str | None = None) -> int:
        """Async counterpart of :meth:`invalidate_by_source`."""
        return await self._invalidation.ainvalidate_by_source(source, tenant_id=tenant_id)

    def invalidate_or_noop(self, source: str, tenant_id: str | None = None) -> int:
        """Invalidate matching entries, or do nothing when none match."""
        return self._invalidation.invalidate_or_noop(source, tenant_id=tenant_id)

    async def ainvalidate_or_noop(self, source: str, tenant_id: str | None = None) -> int:
        """Async counterpart of :meth:`invalidate_or_noop`."""
        return await self._invalidation.ainvalidate_or_noop(source, tenant_id=tenant_id)

    def invalidate_document(self, doc_id: str, tenant_id: str | None = None) -> int:
        """Selectively invalidate cache entries for a specific document identifier."""
        return self._invalidation.invalidate_document(doc_id, tenant_id=tenant_id)

    def invalidate_by_owner(self, owner_id: str, tenant_id: str | None = None) -> int:
        """Selectively invalidate cache entries owned by ``owner_id``."""
        return self._invalidation.invalidate_by_owner(owner_id, tenant_id=tenant_id)

    def publish_invalidation(
        self,
        doc_id: str,
        file_path: str,
        tenant_id: str | None = None,
        owner_id: str | None = None,
    ) -> int | None:
        """Broadcast a document invalidation to every replica via Redis."""
        return self._invalidation.publish_invalidation(
            doc_id, file_path, tenant_id=tenant_id, owner_id=owner_id
        )

    def register_invalidation_callback(
        self, callback: Callable[[str, str, int], None]
    ) -> None:
        """Register ``callback(doc_id, file_path, generation)`` for remote invalidations."""
        self._invalidation.register_callback(callback)

    def check_invalidation_generation(self) -> int | None:
        """Poll the shared generation key and apply remote invalidation if it advanced."""
        return self._invalidation.check_generation()

    @property
    def invalidation_generation(self) -> int:
        """Last observed cross-replica invalidation generation."""
        return self._invalidation.generation

    def clear(self) -> None:
        """Flushes all cached entries from L1 and L2 (maintenance use only)."""
        with self._lock:
            self._cache.clear()
            self._cache_generations.clear()
            self._generation_state_cache.clear()
            self._semantic_entries.clear()
        redis_client = self._ensure_cache_redis()
        if redis_client is not None:
            clear_l2_cache(
                redis_client,
                self._iter_redis_keys(RAG_CACHE_KEY_PREFIX + "*"),
                logger,
            )

    async def aclear(self) -> None:
        """Async counterpart of :meth:`clear`."""
        await asyncio.to_thread(self.clear)

    @property
    def stats(self) -> dict[str, object]:
        """Returns cache metrics."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return {
                "size": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(hit_rate, 4),
                "has_redis_backend": self._redis_client is not None,
                "semantic_entries": len(self._semantic_entries),
                "semantic_hits": self._semantic_hits,
                "invalidation_generation": self._invalidation_generation,
            }


_rag_cache_instance: RAGCache | None = None


def get_rag_cache() -> RAGCache:
    """Returns singleton RAGCache instance."""
    global _rag_cache_instance
    if _rag_cache_instance is None:
        settings = get_settings()
        _rag_cache_instance = RAGCache(
            max_entries=settings.cache_max_entries,
            default_ttl=settings.rag_cache_ttl_seconds,
            redis_url=settings.redis_url,
            state_redis_url=settings.redis_state_url,
            enable_redis=settings.enable_redis_cache,
        )
    return _rag_cache_instance


_register_rag_cache_provider(get_rag_cache)
