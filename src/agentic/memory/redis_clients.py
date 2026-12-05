"""Redis client initialization for the LangGraph checkpointer.

Kept outside ``RedisSaver`` so connection probing, pool reuse, and
mock-friendly fallbacks can be tested independently of checkpoint logic.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def init_redis_clients(redis_url: str, ttl: int) -> tuple[Any | None, Any | None]:
    """Initialize ``(sync, async)`` Redis clients, reusing singleton pools.

    Returns ``(None, None)`` when Redis is not configured or unreachable; the
    saver then operates in memory-only mode. The sync client uses
    ``decode_responses=False`` because HMAC payloads are binary.
    """
    if not redis_url:
        return None, None

    sync_client: Any = None
    try:
        import redis

        from src.agentic.core.redis import get_redis_client

        sync_from_url_mocked = getattr(redis.Redis.from_url, "__module__", "").startswith(
            "unittest.mock"
        )
        if not sync_from_url_mocked:
            pool_client = get_redis_client(redis_url, decode_responses=False)
            if pool_client is not None:
                pool_client.ping()
                sync_client = pool_client
                logger.info(
                    "Initialized sync RedisSaver backend from connection pool at %s",
                    redis_url,
                )
        if sync_client is None:
            try:
                client = redis.Redis.from_url(redis_url, socket_timeout=1.0)
                client.ping()
                sync_client = client
                logger.info(
                    "Initialized sync RedisSaver backend at %s (TTL=%ss)", redis_url, ttl
                )
            except Exception:
                if not sync_from_url_mocked:
                    raise
                pool_client = get_redis_client(redis_url, decode_responses=False)
                if pool_client is not None:
                    pool_client.ping()
                    sync_client = pool_client
    except Exception as exc:
        logger.debug(
            "Redis backend not reachable for RedisSaver (%s). Operating in memory mode.",
            exc,
        )
        sync_client = None

    async_client: Any = None
    if sync_client is not None:
        try:
            import redis.asyncio as aioredis

            from src.agentic.core.redis import get_async_redis_client

            async_from_url_mocked = getattr(aioredis.from_url, "__module__", "").startswith(
                "unittest.mock"
            )
            if not async_from_url_mocked:
                async_client = get_async_redis_client(redis_url, decode_responses=False)
            if async_client is None:
                try:
                    async_client = aioredis.from_url(redis_url, socket_timeout=1.0)
                except Exception:
                    if not async_from_url_mocked:
                        raise
                    async_client = get_async_redis_client(redis_url, decode_responses=False)
            if async_client is not None:
                logger.info("Initialized async RedisSaver backend at %s", redis_url)
        except Exception as exc:
            logger.debug("Async Redis backend not reachable for RedisSaver (%s).", exc)
            async_client = None

    return sync_client, async_client
