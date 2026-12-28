"""Redis client lifecycle for the multi-tier RAG cache.

Cache values belong on an evictable Redis instance; the invalidation
generation is durable security metadata and belongs on the dedicated
``noeviction`` state instance. Keeping the two clients and their lazy
reconnect policy here keeps :class:`~src.agentic.cache.rag_cache.RAGCache`
focused on cache semantics and prevents an evictable instance from silently
hosting the generation counter.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from src.agentic.core.redaction import redact_credentials

if TYPE_CHECKING:
    from redis import Redis as RedisClient

logger = logging.getLogger(__name__)

_RECONNECT_INTERVAL_SECONDS = 30.0


class RAGRedisBackend:
    """Owns the optional L2 and state Redis clients for one cache instance."""

    def __init__(
        self,
        *,
        cache_url: str | None,
        state_url: str | None,
        enabled: bool,
        reconnect_interval: float = _RECONNECT_INTERVAL_SECONDS,
    ) -> None:
        self.cache_url = cache_url
        self.state_url = state_url
        self.enabled = enabled
        self.reconnect_interval = reconnect_interval
        self.cache_client: RedisClient | None = None
        self.state_client: RedisClient | None = None
        self._lock = threading.Lock()
        self._last_cache_attempt = 0.0
        self._last_state_attempt = 0.0

        if enabled and cache_url:
            self._last_cache_attempt = time.monotonic()
            self.cache_client = self._connect(cache_url, label="L2")
        if self.has_distinct_state and state_url:
            self._last_state_attempt = time.monotonic()
            self.state_client = self._connect(state_url, label="state")

    @property
    def has_distinct_state(self) -> bool:
        """True when invalidation metadata must live on its own Redis."""
        return bool(self.enabled and self.state_url and self.state_url != self.cache_url)

    def _connect(self, url: str, *, label: str) -> RedisClient | None:
        """Build and ping one Redis client; never raise to the caller."""
        try:
            # Imported lazily so tests can patch the factory and so an unused
            # Redis dependency never loads during import of the cache package.
            from src.agentic.core.redis import get_redis_client

            client = get_redis_client(url)
            if client is None:
                import redis

                client = redis.Redis.from_url(url, socket_timeout=0.5, decode_responses=True)
            client.ping()
            logger.info(
                "Initialized Redis %s backend for RAGCache at %s",
                label,
                redact_credentials(url),
            )
            return client
        except Exception as e:
            log = logger.warning if label == "L2" else logger.debug
            log(
                "Redis %s backend not reachable for RAGCache (%s); will retry lazily.",
                label,
                redact_credentials(str(e)),
            )
            return None

    def ensure_cache(self) -> RedisClient | None:
        """Return the L2 client, retrying a failed connection with backoff.

        A pod that started while Redis was down must not stay L1-only forever:
        approval invalidation and cross-replica cache coherence depend on L2.
        """
        if self.cache_client is not None:
            return self.cache_client
        if not self.enabled or not self.cache_url:
            return None
        now = time.monotonic()
        with self._lock:
            if self.cache_client is not None:
                return self.cache_client
            if now - self._last_cache_attempt < self.reconnect_interval:
                return None
            self._last_cache_attempt = now
            self.cache_client = self._connect(self.cache_url, label="L2")
            return self.cache_client

    def ensure_state(self) -> RedisClient | None:
        """Return the dedicated state client, reconnecting lazily."""
        if self.state_client is not None:
            return self.state_client
        state_url = self.state_url
        if not self.has_distinct_state or not state_url:
            return None
        now = time.monotonic()
        with self._lock:
            if self.state_client is not None:
                return self.state_client
            if now - self._last_state_attempt < self.reconnect_interval:
                return None
            self._last_state_attempt = now
            self.state_client = self._connect(state_url, label="state")
            return self.state_client

    def invalidation_client(self) -> RedisClient | None:
        """Return the client that owns the generation counter.

        No fallback to the evictable L2 client is allowed when a distinct state
        URL is configured: an evictable counter would let a flushed Redis
        restart the generation and make stale cache entries immortal.
        """
        if self.has_distinct_state:
            return self.ensure_state()
        return self.ensure_cache()
