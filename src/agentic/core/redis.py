"""Centralized Redis connection pools keyed by URL and encoding mode.

Pools are shared per ``(url, max_connections, decode_responses)`` tuple. Keying
by URL is mandatory in production: the cache Redis (``REDIS_URL``) and the
durable state Redis (``REDIS_STATE_URL``) have different durability policies
(``allkeys-lru`` vs ``noeviction``). A process-wide pool that ignored the URL
would silently write HITL nonces, JWT revocations, and A2A task state into the
evictable cache instance.
"""

import logging
import threading
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from src.agentic.core.config import get_settings

logger = logging.getLogger(__name__)

# Key: (resolved redis URL, max_connections, decode_responses)
_PoolKey = tuple[str, int, bool]
_sync_pools: dict[_PoolKey, Any] = {}
_async_pools: dict[_PoolKey, Any] = {}
_pool_lock = threading.Lock()


def _resolved_url(redis_url: str | None) -> str:
    """Return the explicit URL, falling back to the configured cache Redis."""
    settings = get_settings()
    return str(redis_url or settings.redis_url).strip()


def _pool_key(redis_url: str | None, max_connections: int, decode_responses: bool) -> _PoolKey:
    return (_resolved_url(redis_url), int(max_connections), bool(decode_responses))


def _safe_redis_url(url: str) -> str:
    """Redact credentials before logging a Redis URL."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<invalid redis url>"
    if parts.password is None:
        return url
    netloc = parts.netloc.replace(f":{parts.password}@", ":***@", 1)
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def get_redis_connection_pool(
    redis_url: str | None = None,
    max_connections: int = 100,
    *,
    decode_responses: bool = True,
) -> Any:
    """Return a shared synchronous ``redis.ConnectionPool`` for the given URL.

    ``decode_responses=False`` selects a dedicated binary-safe pool. This is
    required for raw pickle/HMAC payloads (LangGraph checkpoints); otherwise
    redis-py attempts UTF-8 decoding of arbitrary bytes and corrupts them.

    Distinct URLs always produce distinct pools. Constructing the pool does
    not open a network connection; connection failures surface on first use.
    """
    key = _pool_key(redis_url, max_connections, decode_responses)
    with _pool_lock:
        current = _sync_pools.get(key)
        if current is not None:
            return current

        target_url = key[0]
        try:
            import redis

            current = redis.ConnectionPool.from_url(
                target_url,
                max_connections=max_connections,
                socket_timeout=0.5,
                socket_connect_timeout=1.0,
                decode_responses=decode_responses,
                health_check_interval=30,
            )
            logger.info(
                "Initialized sync Redis ConnectionPool "
                "(max_connections=%s, decode_responses=%s) at %s",
                max_connections,
                decode_responses,
                _safe_redis_url(target_url),
            )
        except Exception as exc:
            logger.debug("Could not initialize sync Redis ConnectionPool (%s)", exc)
            return None

        if current is not None:
            _sync_pools[key] = current
        return current


def get_async_redis_connection_pool(
    redis_url: str | None = None,
    max_connections: int = 100,
    *,
    decode_responses: bool = True,
) -> Any:
    """Return a shared asynchronous ``redis.asyncio.ConnectionPool`` per URL.

    As with the sync pool, ``decode_responses=False`` selects a dedicated
    binary-safe pool so checkpoint blobs are never UTF-8 decoded.
    """
    key = _pool_key(redis_url, max_connections, decode_responses)
    with _pool_lock:
        current = _async_pools.get(key)
        if current is not None:
            return current

        target_url = key[0]
        try:
            import redis.asyncio as aioredis

            current = aioredis.ConnectionPool.from_url(
                target_url,
                max_connections=max_connections,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=decode_responses,
                health_check_interval=30,
            )
            logger.info(
                "Initialized async Redis ConnectionPool "
                "(max_connections=%s, decode_responses=%s) at %s",
                max_connections,
                decode_responses,
                _safe_redis_url(target_url),
            )
        except Exception as exc:
            logger.debug("Could not initialize async Redis ConnectionPool (%s)", exc)
            return None

        if current is not None:
            _async_pools[key] = current
        return current


def get_redis_client(redis_url: str | None = None, decode_responses: bool = True) -> Any | None:
    """Return a ``redis.Redis`` client backed by the matching shared pool.

    ``decode_responses=False`` is required for binary checkpoint payloads;
    the flag is forwarded to the pool (redis-py ignores it on the client when
    an external pool is supplied).
    """
    pool = get_redis_connection_pool(redis_url=redis_url, decode_responses=decode_responses)
    if pool is not None:
        try:
            import redis

            # Keep the legacy call shape for the default (`True`) so existing
            # instrumentation/mocks keep working; only binary mode needs the
            # explicit client-level override.
            if decode_responses:
                return redis.Redis(connection_pool=pool)
            return redis.Redis(connection_pool=pool, decode_responses=False)
        except Exception as exc:
            logger.debug("Error creating Redis client from pool: %s", exc)
    return None


def get_async_redis_client(
    redis_url: str | None = None, *, decode_responses: bool = True
) -> Any | None:
    """Return an async Redis client backed by the matching shared pool."""
    pool = get_async_redis_connection_pool(
        redis_url=redis_url, decode_responses=decode_responses
    )
    if pool is not None:
        try:
            import redis.asyncio as aioredis

            if decode_responses:
                return aioredis.Redis(connection_pool=pool)
            return aioredis.Redis(connection_pool=pool, decode_responses=False)
        except Exception as exc:
            logger.debug("Error creating async Redis client from pool: %s", exc)
    return None


def close_redis_pools() -> None:
    """Gracefully close and forget every synchronous Redis pool."""
    with _pool_lock:
        pools = list(_sync_pools.items())
        _sync_pools.clear()

    for key, pool in pools:
        try:
            pool.disconnect()
            logger.info("Closed sync Redis ConnectionPool at %s.", _safe_redis_url(key[0]))
        except Exception as exc:
            logger.warning("Error disconnecting sync Redis pool: %s", exc)

    # Async pools are closed by ``aclose_redis_pools`` from the app lifespan
    # so the disconnect is always awaited.


async def aclose_redis_pools() -> None:
    """Await graceful shutdown of every async pool, then close sync pools."""
    with _pool_lock:
        pools = list(_async_pools.items())
        _async_pools.clear()

    for key, pool in pools:
        try:
            await pool.disconnect()
            logger.info("Closed async Redis ConnectionPool at %s.", _safe_redis_url(key[0]))
        except Exception as exc:
            logger.warning("Error disconnecting async Redis pool: %s", exc)

    close_redis_pools()


def iter_redis_keys(client: Any, pattern: str, count: int = 200) -> list[Any]:
    """Enumerate matching Redis keys without blocking via SCAN when supported.

    Falls back to ``keys(pattern)`` only for test doubles or legacy clients whose
    type/instance does not explicitly provide ``scan_iter``.
    """
    scan_iter = getattr(client, "scan_iter", None)
    if (
        scan_iter is not None
        and callable(scan_iter)
        and (
            callable(getattr(type(client), "scan_iter", None))
            or "scan_iter" in getattr(client, "__dict__", {})
        )
    ):
        return list(scan_iter(match=pattern, count=count))
    keys = client.keys(pattern)
    return list(keys) if keys else []
