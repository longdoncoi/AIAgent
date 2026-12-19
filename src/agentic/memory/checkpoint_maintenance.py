"""Checkpoint maintenance helpers for :class:`RedisSaver`.

Cleanup touches Redis indexes and the bounded local mirror. Keeping it outside
the saver makes the scan/expire policy testable without constructing a
LangGraph checkpointer.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def cleanup_sync_indexes(client: Any, pattern: str, max_idle_seconds: int) -> int:
    """Delete empty/stale index sets and cap TTLs, returning threads cleaned."""
    from src.agentic.core.redis import iter_redis_keys

    cleaned = 0
    for idx_key in iter_redis_keys(client, pattern, count=200):
        ttl_left = client.ttl(idx_key)
        members = client.smembers(idx_key)
        if not members or ttl_left == -2:
            client.delete(idx_key)
            cleaned += 1
        elif ttl_left == -1:
            client.expire(idx_key, max_idle_seconds)
    return cleaned


async def cleanup_async_indexes(client: Any, pattern: str, max_idle_seconds: int) -> int:
    """Async counterpart of :func:`cleanup_sync_indexes` using SCAN."""
    cleaned = 0
    async for idx_key in client.scan_iter(match=pattern, count=200):
        ttl_left = await client.ttl(idx_key)
        members = await client.scard(idx_key)
        if not members or ttl_left == -2:
            await client.delete(idx_key)
            cleaned += 1
        elif ttl_left == -1:
            await client.expire(idx_key, max_idle_seconds)
    return cleaned


def purge_empty_local_threads(storage: dict[str, dict[str, Any]]) -> int:
    """Remove in-memory threads whose namespaces are all empty."""
    cleaned = 0
    for thread_id in list(storage.keys()):
        if not storage[thread_id] or all(not ns for ns in storage[thread_id].values()):
            del storage[thread_id]
            cleaned += 1
    return cleaned
