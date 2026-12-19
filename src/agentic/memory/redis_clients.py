"""Redis client initialization for the LangGraph checkpointer."""

from __future__ import annotations

import logging
from typing import Any

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.redaction import redact_credentials

logger = logging.getLogger(__name__)


def init_redis_clients(
    redis_url: str,
    ttl: int,
    *,
    strict: bool | None = None,
) -> tuple[Any | None, Any | None]:
    """Initialize ``(sync, async)`` Redis clients, reusing singleton pools.

    In strict environments (``staging``/``production``), missing or unreachable
    Redis raises ``RuntimeError`` instead of silently degrading to RAM.
    Otherwise returns ``(None, None)`` when Redis is not configured or
    unreachable so local/dev tests can operate in memory-only mode. The sync
    client uses ``decode_responses=False`` because HMAC payloads are binary.
    """
    strict_mode = is_strict_env(get_settings()) if strict is None else strict
    if not redis_url:
        if strict_mode:
            raise RuntimeError(
                "RedisSaver requires a configured Redis URL in strict environments."
            )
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
        redacted_err = redact_credentials(str(exc))
        if strict_mode:
            logger.error(
                "Redis backend unreachable for RedisSaver in strict environment (%s).",
                redacted_err,
            )
            raise RuntimeError(
                f"RedisSaver failed to connect to Redis at {redact_credentials(redis_url)}: {redacted_err}"
            ) from exc
        logger.warning(
            "Redis backend not reachable for RedisSaver (%s). Operating in memory mode.",
            redacted_err,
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
            redacted_err = redact_credentials(str(exc))
            if strict_mode:
                logger.error(
                    "Async Redis backend unreachable for RedisSaver in strict environment (%s).",
                    redacted_err,
                )
                raise RuntimeError(
                    f"RedisSaver failed to initialize async Redis at {redact_credentials(redis_url)}: {redacted_err}"
                ) from exc
            logger.warning(
                "Async Redis backend not reachable for RedisSaver (%s).",
                redacted_err,
            )
            async_client = None
        if strict_mode and async_client is None:
            raise RuntimeError(
                f"RedisSaver failed to initialize async Redis client at {redact_credentials(redis_url)}."
            )

    return sync_client, async_client
