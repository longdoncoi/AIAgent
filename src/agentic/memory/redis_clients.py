"""Redis client initialization for the LangGraph checkpointer."""

from __future__ import annotations

import logging
from typing import Any

from src.agentic.core.config import get_settings
from src.agentic.core.redaction import redact_credentials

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

        pool_client = get_redis_client(redis_url, decode_responses=False)
        if pool_client is not None:
            try:
                pool_client.ping()
                sync_client = pool_client
                logger.info(
                    "Initialized sync RedisSaver backend from connection pool at %s",
                    redact_credentials(redis_url),
                )
            except Exception:
                sync_client = None
        if sync_client is None:
            client = redis.Redis.from_url(redis_url, socket_timeout=1.0)
            client.ping()
            sync_client = client
            logger.info(
                "Initialized sync RedisSaver backend at %s (TTL=%ss)",
                redact_credentials(redis_url),
                ttl,
            )
    except Exception as exc:
        logger.debug(
            "Redis backend not reachable for RedisSaver (%s). Operating in memory mode.",
            redact_credentials(str(exc)),
        )
        sync_client = None

    async_client: Any = None
    if sync_client is not None:
        try:
            import redis.asyncio as aioredis

            from src.agentic.core.redis import get_async_redis_client

            factory = aioredis.from_url
            async_client = get_async_redis_client(
                redis_url,
                decode_responses=False,
                force_new=bool(
                    getattr(get_settings(), "checkpoint_async_force_new", False)
                ),
            )
            if async_client is None:
                async_client = factory(redis_url, socket_timeout=1.0)
            if async_client is not None:
                logger.info(
                    "Initialized async RedisSaver backend at %s",
                    redact_credentials(redis_url),
                )
        except Exception as exc:
            logger.debug(
                "Async Redis backend not reachable for RedisSaver (%s).",
                redact_credentials(str(exc)),
            )
            async_client = None

    return sync_client, async_client
