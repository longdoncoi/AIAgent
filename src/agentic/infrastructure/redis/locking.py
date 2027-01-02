"""Owned distributed Redis locks (Lua compare-and-swap) and admission bulkhead."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from redis.asyncio import Redis

from src.agentic.domain.errors import ConflictError, QueueFullError
from src.agentic.infrastructure.observability.metrics import (
    CHAT_ACTIVE_EXECUTIONS,
    CHAT_QUEUE_REJECTIONS_TOTAL,
    CHAT_QUEUE_WAIT_DURATION,
)

_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


class RedisDistributedLock:
    """Thread/execution lease with background TTL renewal and ownership check."""

    def __init__(self, redis: Redis, *, prefix: str = "agentic:lock:") -> None:
        self._redis = redis
        self._prefix = prefix

    def _key(self, name: str) -> str:
        return f"{self._prefix}{name}"

    async def acquire(self, key: str, *, ttl_seconds: int) -> str | None:
        token = uuid.uuid4().hex
        acquired = await self._redis.set(self._key(key), token, nx=True, ex=max(5, ttl_seconds))
        return token if acquired else None

    async def renew(self, key: str, token: str, *, ttl_seconds: int) -> bool:
        result = await self._redis.eval(_RENEW_LUA, 1, self._key(key), token, str(max(5, ttl_seconds)))
        return int(result or 0) == 1

    async def release(self, key: str, token: str) -> bool:
        result = await self._redis.eval(_RELEASE_LUA, 1, self._key(key), token)
        return int(result or 0) == 1

    @asynccontextmanager
    async def hold(self, key: str, *, ttl_seconds: int = 90) -> AsyncIterator[str]:
        token = await self.acquire(key, ttl_seconds=ttl_seconds)
        if token is None:
            raise ConflictError(f"Resource '{key}' is currently locked by another execution.")
        stop = asyncio.Event()
        renew_every = max(1.0, ttl_seconds / 3.0)

        async def _heartbeat() -> None:
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=renew_every)
                    break
                except TimeoutError:
                    alive = await self.renew(key, token, ttl_seconds=ttl_seconds)
                    if not alive:
                        break

        task = asyncio.create_task(_heartbeat())
        try:
            yield token
        finally:
            stop.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            await self.release(key, token)


class AdmissionBulkhead:
    """In-process bounded concurrency gate decoupled from the durable job queue."""

    def __init__(self, *, max_concurrent: int, max_waiting: int, wait_timeout_seconds: float) -> None:
        self._max_concurrent = max(1, max_concurrent)
        self._max_waiting = max(1, max_waiting)
        self._wait_timeout = max(0.1, wait_timeout_seconds)
        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._waiting = 0
        self._active = 0

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        if self._waiting >= self._max_waiting:
            CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="queue_full").inc()
            raise QueueFullError("Execution admission queue is full; please retry shortly.")
        wait_started = time.monotonic()
        self._waiting += 1
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._wait_timeout)
        except TimeoutError as exc:
            CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="wait_timeout").inc()
            raise QueueFullError("Timed out waiting for an execution slot.") from exc
        finally:
            self._waiting -= 1
            CHAT_QUEUE_WAIT_DURATION.observe(max(0.0, time.monotonic() - wait_started))
        self._active += 1
        CHAT_ACTIVE_EXECUTIONS.inc()
        try:
            yield
        finally:
            self._active -= 1
            CHAT_ACTIVE_EXECUTIONS.dec()
            self._semaphore.release()

    def stats(self) -> dict[str, int]:
        return {"active": self._active, "waiting": self._waiting, "limit": self._max_concurrent}
