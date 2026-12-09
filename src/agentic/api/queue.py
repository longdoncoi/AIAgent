"""Distributed and local chat execution queue, backpressure, and async job worker pool."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.schemas import ChatJobStatusResponse, ChatResponse
from src.agentic.observability.metrics import (
    CHAT_ACTIVE_EXECUTIONS,
    CHAT_QUEUE_DEPTH,
    CHAT_QUEUE_REJECTIONS_TOTAL,
    CHAT_QUEUE_WAIT_DURATION,
)

logger = logging.getLogger(__name__)


class _RedisClientProto(Protocol):
    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> list[int]: ...
    async def zremrangebyscore(self, name: str, min: str, max: float) -> int: ...
    async def zcard(self, name: str) -> int: ...
    async def set(
        self,
        name: str,
        value: str,
        *,
        ex: int | float | None = None,
        nx: bool = False,
        xx: bool = False,
    ) -> object: ...
    async def get(self, name: str) -> str | bytes | None: ...
    async def delete(self, *names: str) -> int: ...
    async def rpush(self, name: str, *values: str) -> int: ...
    async def llen(self, name: str) -> int: ...
    async def lrem(self, name: str, count: int, value: str) -> int: ...
    async def zadd(self, name: str, mapping: Mapping[str, float]) -> int: ...
    async def zrem(self, name: str, *values: str) -> int: ...
    async def blpop(self, keys: str, timeout: int = 0) -> tuple[str, str] | None: ...

_ACTIVE_SLOTS_KEY = "agentic:chat:active_slots"
_WAIT_QUEUE_KEY = "agentic:chat:wait_queue"
_JOB_QUEUE_KEY = "agentic:chat:job_queue"
_JOB_INFLIGHT_KEY = "agentic:chat:job_inflight"
_JOB_INFLIGHT_DEADLINES_KEY = "agentic:chat:job_inflight_deadlines"
_JOB_KEY_PREFIX = "agentic:chat:job:"
_JOB_CLAIM_PREFIX = "agentic:chat:job-claim:"

# Reclaim expired in-flight async jobs back onto the ready queue.
# KEYS[1] = inflight_deadlines zset, KEYS[2] = inflight list, KEYS[3] = job_queue list
# ARGV[1] = now_epoch (float)
_RECLAIM_EXPIRED_JOBS_SCRIPT = """
local expired = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 32)
local moved = 0
for _, job_id in ipairs(expired) do
    redis.call('ZREM', KEYS[1], job_id)
    local removed = redis.call('LREM', KEYS[2], 1, job_id)
    if removed > 0 then
        redis.call('RPUSH', KEYS[3], job_id)
        moved = moved + 1
    end
end
return moved
"""

# Atomic admission + FIFO queue check in Redis.
# KEYS[1] = active_slots zset (member=ticket_id, score=expiry_epoch)
# KEYS[2] = wait_queue zset (member=ticket_id, score=enqueue_epoch)
# ARGV[1] = ticket_id
# ARGV[2] = now_epoch (float)
# ARGV[3] = active_expiry_epoch (float)
# ARGV[4] = wait_stale_cutoff_epoch (float)
# ARGV[5] = max_concurrent (int)
# ARGV[6] = max_queue_depth (int)
# Returns: {status, position, active_count, wait_count}
# status: 1 = acquired, 0 = queued, -1 = queue_full
_TRY_ACQUIRE_SCRIPT = """
local now = tonumber(ARGV[2])
local active_expiry = tonumber(ARGV[3])
local wait_cutoff = tonumber(ARGV[4])
local max_concurrent = tonumber(ARGV[5])
local max_queue_depth = tonumber(ARGV[6])
local ticket = ARGV[1]

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', wait_cutoff)

local active = redis.call('ZCARD', KEYS[1])
local waiting = redis.call('ZCARD', KEYS[2])
local rank = redis.call('ZRANK', KEYS[2], ticket)

if redis.call('ZSCORE', KEYS[1], ticket) ~= false then
    return {1, 0, active, waiting}
end

if rank == false then
    if waiting >= max_queue_depth then
        return {-1, waiting, active, waiting}
    end
    redis.call('ZADD', KEYS[2], now, ticket)
    waiting = waiting + 1
    rank = redis.call('ZRANK', KEYS[2], ticket)
end

-- Fill every currently free slot from the FIFO queue in this atomic turn.
-- This avoids the old head-only admission bottleneck when several slots are
-- released together.
local free_slots = max_concurrent - active
if free_slots > 0 then
    local candidates = redis.call('ZRANGE', KEYS[2], 0, free_slots - 1)
    for _, candidate in ipairs(candidates) do
        redis.call('ZREM', KEYS[2], candidate)
        redis.call('ZADD', KEYS[1], active_expiry, candidate)
    end
    active = active + #candidates
    waiting = waiting - #candidates
end

if redis.call('ZSCORE', KEYS[1], ticket) ~= false then
    return {1, 0, active, waiting}
end
rank = redis.call('ZRANK', KEYS[2], ticket)
return {0, tonumber(rank) + 1, active, waiting}
"""

_RELEASE_SLOT_SCRIPT = """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZREM', KEYS[2], ARGV[1])
return {redis.call('ZCARD', KEYS[1]), redis.call('ZCARD', KEYS[2])}
"""

# Extend an active slot's expiry atomically, but only while the ticket is
# still present (a slot that was reclaimed is never resurrected).
# KEYS[1] = active_slots zset, ARGV[1] = ticket_id, ARGV[2] = new expiry epoch
_RENEW_SLOT_SCRIPT = """
if redis.call('ZSCORE', KEYS[1], ARGV[1]) == false then
    return 0
end
redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
return 1
"""


class QueueFullError(RuntimeError):
    """Raised when the chat waiting queue is at capacity."""


class QueueTimeoutError(TimeoutError):
    """Raised when a queued chat request exceeds its maximum wait timeout."""


class QueueUnavailableError(RuntimeError):
    """Raised in strict environments when the distributed queue Redis store is unreachable."""


class JobNotFoundError(LookupError):
    """Raised when an async chat job ID cannot be found."""


class JobOwnershipError(PermissionError):
    """Raised when a caller attempts to read another principal's async chat job."""


@dataclass(frozen=True)
class QueueTicket:
    """Represents an acquired execution slot."""

    ticket_id: str
    waited_seconds: float


class ChatExecutionQueue:
    """Admission-controlled FIFO queue for bounding concurrent chat graph executions."""

    def __init__(
        self,
        *,
        redis_client: _RedisClientProto | None = None,
        local_only: bool = False,
        max_concurrent: int | None = None,
        max_queue_depth: int | None = None,
        wait_timeout_seconds: float | None = None,
        heartbeat_interval_seconds: float | None = None,
    ) -> None:
        settings = get_settings()
        self._max_concurrent = max_concurrent or settings.chat_max_concurrent_executions
        self._max_queue_depth = max_queue_depth or settings.chat_max_queue_depth
        self._wait_timeout = (
            wait_timeout_seconds
            if wait_timeout_seconds is not None
            else settings.chat_queue_wait_timeout_seconds
        )
        self._heartbeat_interval = (
            heartbeat_interval_seconds
            if heartbeat_interval_seconds is not None
            else settings.chat_queue_heartbeat_interval_seconds
        )
        self._active_ttl = float(max(settings.max_execution_timeout_seconds * 2, 180))
        self._local_only = local_only
        self._redis: _RedisClientProto | None = redis_client
        self._owns_redis = redis_client is None
        self._local_loop: asyncio.AbstractEventLoop | None = None
        # A job that outlives the slot TTL must keep its admission slot, or the
        # queue admits past ``max_concurrent``. Renewal is best-effort.
        self._slot_heartbeats: dict[str, asyncio.Task[None]] = {}
        self._job_heartbeats: dict[str, asyncio.Task[None]] = {}
        self._local_job_claims: set[str] = set()

        # Local in-process fallback state
        self._local_lock = asyncio.Lock()
        self._local_active: set[str] = set()
        self._local_wait_queue: deque[str] = deque()
        self._local_wait_events: dict[str, asyncio.Event] = {}

        # Local async job store & queue
        self._local_jobs: dict[str, dict[str, object]] = {}
        self._local_job_queue: asyncio.Queue[str] = asyncio.Queue()

    def _ensure_local_loop(self) -> None:
        """Recreate local asyncio primitives when a test/app loop is replaced."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._local_loop is loop:
            return
        self._local_loop = loop
        self._local_lock = asyncio.Lock()
        self._local_active.clear()
        self._local_wait_queue.clear()
        self._local_wait_events.clear()
        self._local_job_claims.clear()
        self._local_jobs.clear()
        self._local_job_queue = asyncio.Queue()

    def _use_redis(self) -> bool:
        self._ensure_local_loop()
        settings = get_settings()
        if self._local_only or settings.chat_queue_backend == "local":
            return False
        if self._redis is not None:
            return True
        if settings.chat_queue_backend == "redis" or is_strict_env(settings):
            return True
        # In "auto" mode outside strict envs, use Redis only when explicitly enabled.
        return bool(settings.enable_redis_rate_limit or settings.use_redis_checkpoint)

    def _get_redis(self) -> _RedisClientProto | None:
        if not self._use_redis():
            return None
        if self._redis is not None:
            return self._redis
        settings = get_settings()
        from src.agentic.core.redis import get_async_redis_client

        client = cast(
            _RedisClientProto | None,
            get_async_redis_client(settings.redis_state_url or settings.redis_url),
        )
        if client is None and (is_strict_env(settings) or settings.chat_queue_backend == "redis"):
            raise QueueUnavailableError("Distributed chat queue Redis store is unavailable.")
        self._redis = client
        return client

    @staticmethod
    def _record_metrics(active: int, waiting: int) -> None:
        CHAT_ACTIVE_EXECUTIONS.set(max(0, active))
        CHAT_QUEUE_DEPTH.set(max(0, waiting))

    def _start_slot_heartbeat(self, ticket_id: str) -> None:
        if ticket_id in self._slot_heartbeats:
            return
        interval = max(1.0, min(self._active_ttl / 3.0, 60.0))
        self._slot_heartbeats[ticket_id] = asyncio.create_task(
            self._renew_slot_loop(ticket_id, interval),
            name=f"chat-slot-heartbeat:{ticket_id}",
        )

    async def _renew_slot_loop(self, ticket_id: str, interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            if not self._use_redis():
                return
            client = self._get_redis()
            if client is None:
                return
            try:
                renewed = await client.eval(
                    _RENEW_SLOT_SCRIPT,
                    1,
                    _ACTIVE_SLOTS_KEY,
                    ticket_id,
                    f"{time.time() + self._active_ttl:.6f}",
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Chat slot heartbeat failed for ticket %s; retrying", ticket_id
                )
                continue
            if not bool(cast(Any, renewed)):
                logger.warning(
                    "Chat slot %s expired before release; stopping heartbeat.", ticket_id
                )
                return

    async def _stop_slot_heartbeat(self, ticket_id: str) -> None:
        task = self._slot_heartbeats.pop(ticket_id, None)
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _redis_try_acquire(self, ticket_id: str) -> tuple[int, int]:
        client = self._get_redis()
        if client is None:
            raise QueueUnavailableError("Distributed chat queue Redis store is unavailable.")
        now = time.time()
        active_expiry = now + self._active_ttl
        wait_cutoff = now - max(self._wait_timeout * 2.0, 120.0)
        try:
            raw = await client.eval(
                _TRY_ACQUIRE_SCRIPT,
                2,
                _ACTIVE_SLOTS_KEY,
                _WAIT_QUEUE_KEY,
                ticket_id,
                f"{now:.6f}",
                f"{active_expiry:.6f}",
                f"{wait_cutoff:.6f}",
                str(self._max_concurrent),
                str(self._max_queue_depth),
            )
            status = int(raw[0])
            pos = int(raw[1])
            active = int(raw[2])
            waiting = int(raw[3])
            self._record_metrics(active, waiting)
            if status == 1:
                self._start_slot_heartbeat(ticket_id)
            return status, pos
        except Exception as exc:
            settings = get_settings()
            if is_strict_env(settings) or settings.chat_queue_backend == "redis":
                raise QueueUnavailableError(f"Redis queue error: {exc}") from exc
            logger.warning("Redis chat queue failed, falling back to local mode: %s", exc)
            self._local_only = True
            return await self._local_try_acquire(ticket_id)

    async def _local_try_acquire(
        self, ticket_id: str, *, include_position: bool = True
    ) -> tuple[int, int]:
        async with self._local_lock:
            active = len(self._local_active)
            waiting = len(self._local_wait_queue)
            avail = self._max_concurrent - active
            if avail > 0:
                if waiting == 0:
                    self._local_active.add(ticket_id)
                    self._record_metrics(len(self._local_active), waiting)
                    return 1, 0
                # Grant to any waiter within the available window from the FIFO head
                # so releasing N slots wakes and admits N waiters without head-of-line stall.
                head_slice = []
                for idx, wid in enumerate(self._local_wait_queue):
                    if idx >= avail:
                        break
                    head_slice.append(wid)
                if ticket_id in head_slice:
                    self._local_wait_queue.remove(ticket_id)
                    ev = self._local_wait_events.pop(ticket_id, None)
                    if ev is not None:
                        ev.set()
                    self._local_active.add(ticket_id)
                    self._record_metrics(len(self._local_active), len(self._local_wait_queue))
                    return 1, 0

            if ticket_id not in self._local_wait_events:
                if waiting >= self._max_queue_depth:
                    self._record_metrics(active, waiting)
                    return -1, waiting
                self._local_wait_queue.append(ticket_id)
                self._local_wait_events[ticket_id] = asyncio.Event()

            pos = self._local_wait_queue.index(ticket_id) + 1 if include_position else 1
            self._record_metrics(len(self._local_active), len(self._local_wait_queue))
            return 0, pos

    async def _release_ticket(self, ticket_id: str) -> None:
        await self._stop_slot_heartbeat(ticket_id)
        if not self._use_redis():
            async with self._local_lock:
                self._local_active.discard(ticket_id)
                if ticket_id in self._local_wait_events:
                    with suppress(ValueError):
                        self._local_wait_queue.remove(ticket_id)
                    ev = self._local_wait_events.pop(ticket_id, None)
                    if ev is not None:
                        ev.set()
                avail = max(1, self._max_concurrent - len(self._local_active))
                for idx, head_id in enumerate(self._local_wait_queue):
                    if idx >= avail:
                        break
                    head_ev = self._local_wait_events.get(head_id)
                    if head_ev is not None:
                        head_ev.set()
                self._record_metrics(len(self._local_active), len(self._local_wait_queue))
            return

        client = self._get_redis()
        if client is None:
            return
        try:
            raw = await client.eval(
                _RELEASE_SLOT_SCRIPT,
                2,
                _ACTIVE_SLOTS_KEY,
                _WAIT_QUEUE_KEY,
                ticket_id,
            )
            self._record_metrics(int(raw[0]), int(raw[1]))
        except Exception as exc:
            logger.debug("Failed to release Redis queue ticket %s: %s", ticket_id, exc)

    async def _try_acquire_once(
        self, ticket_id: str, *, include_position: bool = True
    ) -> tuple[int, int]:
        if self._use_redis():
            return await self._redis_try_acquire(ticket_id)
        return await self._local_try_acquire(ticket_id, include_position=include_position)

    async def _wait_step(self, ticket_id: str, step_timeout: float) -> None:
        if self._use_redis():
            await asyncio.sleep(min(0.1, step_timeout))
            return
        ev = self._local_wait_events.get(ticket_id)
        if ev is None:
            await asyncio.sleep(min(0.05, step_timeout))
            return
        try:
            await asyncio.wait_for(ev.wait(), timeout=step_timeout)
        except TimeoutError:
            pass
        finally:
            ev.clear()

    async def acquire_slot(self, *, timeout_seconds: float | None = None) -> QueueTicket:
        """Acquire an execution slot, waiting in FIFO order if busy."""
        ticket_id = uuid.uuid4().hex
        deadline = time.monotonic() + (
            timeout_seconds if timeout_seconds is not None else self._wait_timeout
        )
        start = time.monotonic()
        try:
            while True:
                status, _pos = await self._try_acquire_once(ticket_id, include_position=False)
                if status == 1:
                    waited = time.monotonic() - start
                    CHAT_QUEUE_WAIT_DURATION.observe(waited)
                    return QueueTicket(ticket_id=ticket_id, waited_seconds=waited)
                if status == -1:
                    CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="queue_full").inc()
                    raise QueueFullError(
                        "Chat execution queue is full; please retry shortly."
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="queue_timeout").inc()
                    raise QueueTimeoutError("Timed out waiting in chat execution queue.")
                await self._wait_step(ticket_id, min(0.25, remaining))
        except BaseException:
            await self._release_ticket(ticket_id)
            raise

    async def wait_for_slot_with_heartbeats(
        self, *, timeout_seconds: float | None = None
    ) -> AsyncIterator[tuple[str, int | QueueTicket]]:
        """Yield ('queued', position) heartbeats until ('acquired', QueueTicket) is ready."""
        ticket_id = uuid.uuid4().hex
        deadline = time.monotonic() + (
            timeout_seconds if timeout_seconds is not None else self._wait_timeout
        )
        start = time.monotonic()
        last_heartbeat = 0.0
        acquired = False
        try:
            while True:
                status, pos = await self._try_acquire_once(ticket_id)
                if status == 1:
                    waited = time.monotonic() - start
                    CHAT_QUEUE_WAIT_DURATION.observe(waited)
                    acquired = True
                    yield ("acquired", QueueTicket(ticket_id=ticket_id, waited_seconds=waited))
                    return
                if status == -1:
                    CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="queue_full").inc()
                    raise QueueFullError(
                        "Chat execution queue is full; please retry shortly."
                    )
                now = time.monotonic()
                if now - last_heartbeat >= self._heartbeat_interval or last_heartbeat == 0.0:
                    last_heartbeat = now
                    yield ("queued", pos)
                remaining = deadline - now
                if remaining <= 0:
                    CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="queue_timeout").inc()
                    raise QueueTimeoutError("Timed out waiting in chat execution queue.")
                await self._wait_step(ticket_id, min(self._heartbeat_interval, remaining))
        finally:
            if not acquired:
                await self._release_ticket(ticket_id)

    async def stream_wait_sse_events(
        self,
        *,
        thread_id: str,
        trace_id: str,
        slot_state: dict[str, object],
    ) -> AsyncIterator[dict[str, object]]:
        """Yield SSE 'queued' heartbeats until an execution slot is acquired."""
        async for q_event, q_payload in self.wait_for_slot_with_heartbeats():
            if q_event == "queued":
                yield {
                    "event": "queued",
                    "data": json.dumps(
                        {
                            "position": q_payload,
                            "thread_id": thread_id,
                            "trace_id": trace_id,
                        }
                    ),
                }
            elif q_event == "acquired" and isinstance(q_payload, QueueTicket):
                slot_state["slot_ticket"] = q_payload

    async def release_slot(self, ticket: QueueTicket | str) -> None:
        """Release a previously acquired execution slot."""
        ticket_id = ticket.ticket_id if isinstance(ticket, QueueTicket) else ticket
        await self._release_ticket(ticket_id)

    async def get_stats(self) -> dict[str, int]:
        """Return current active and waiting counts."""
        if not self._use_redis():
            async with self._local_lock:
                return {
                    "active": len(self._local_active),
                    "waiting": len(self._local_wait_queue),
                    "max_concurrent": self._max_concurrent,
                    "max_queue_depth": self._max_queue_depth,
                }
        client = self._get_redis()
        if client is None:
            return {
                "active": 0,
                "waiting": 0,
                "max_concurrent": self._max_concurrent,
                "max_queue_depth": self._max_queue_depth,
            }
        now = time.time()
        await client.zremrangebyscore(_ACTIVE_SLOTS_KEY, "-inf", now)
        active = int(await client.zcard(_ACTIVE_SLOTS_KEY))
        waiting = int(await client.zcard(_WAIT_QUEUE_KEY))
        return {
            "active": active,
            "waiting": waiting,
            "max_concurrent": self._max_concurrent,
            "max_queue_depth": self._max_queue_depth,
        }

    # --- Async Job Queue methods -------------------------------------------

    async def enqueue_job(
        self,
        *,
        thread_id: str,
        checkpoint_thread_id: str,
        owner_id: str,
        tenant_id: str,
        clean_query: str,
        safe_metadata: dict[str, object],
        user: Mapping[str, object],
    ) -> tuple[str, int]:
        """Persist an async chat job and enqueue it for background worker execution."""
        settings = get_settings()
        if not self._use_redis():
            waiting_jobs = self._local_job_queue.qsize()
        else:
            client = self._get_redis()
            if client is None:
                raise QueueUnavailableError("Distributed chat queue Redis store is unavailable.")
            waiting_jobs = int(await client.llen(_JOB_QUEUE_KEY))
        if waiting_jobs >= self._max_queue_depth:
            CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="async_queue_full").inc()
            raise QueueFullError("Async chat job queue is full; please retry shortly.")

        job_id = uuid.uuid4().hex
        now = time.time()
        raw_roles = user.get("roles")
        roles_list = (
            list(raw_roles)
            if isinstance(raw_roles, (list, tuple))
            else [str(user.get("role") or "guest")]
        )
        job_record: dict[str, object] = {
            "job_id": job_id,
            "thread_id": thread_id,
            "checkpoint_thread_id": checkpoint_thread_id,
            "owner_id": owner_id,
            "tenant_id": tenant_id,
            "clean_query": clean_query,
            "safe_metadata": safe_metadata,
            "user": {
                "user_id": owner_id,
                "tenant_id": tenant_id,
                "roles": roles_list,
                "department": str(user.get("department") or "public"),
                "client_id": str(user.get("client_id") or "unattributed"),
            },
            "status": "queued",
            "queue_position": waiting_jobs + 1,
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

        if not self._use_redis():
            self._prune_local_jobs(now, settings.chat_async_job_ttl_seconds)
            self._local_jobs[job_id] = job_record
            await self._local_job_queue.put(job_id)
            return job_id, self._local_job_queue.qsize()

        client = self._get_redis()
        if client is None:
            raise QueueUnavailableError("Distributed chat queue Redis store is unavailable.")
        await client.set(
            f"{_JOB_KEY_PREFIX}{job_id}",
            json.dumps(job_record, default=str),
            ex=settings.chat_async_job_ttl_seconds,
        )
        queue_len = int(await client.rpush(_JOB_QUEUE_KEY, job_id))
        return job_id, queue_len

    async def enqueue_approval_resume(
        self,
        *,
        thread_id: str,
        checkpoint_thread_id: str,
        owner_id: str,
        tenant_id: str,
        step_id: str,
        resume_payload: dict[str, object],
        user: Mapping[str, object],
    ) -> tuple[str, int]:
        """Queue a HITL resume; the approving HTTP request never runs the graph."""
        settings = get_settings()
        if not self._use_redis():
            waiting_jobs = self._local_job_queue.qsize()
        else:
            client = self._get_redis()
            if client is None:
                raise QueueUnavailableError("Distributed chat queue Redis store is unavailable.")
            waiting_jobs = int(await client.llen(_JOB_QUEUE_KEY))
        if waiting_jobs >= self._max_queue_depth:
            CHAT_QUEUE_REJECTIONS_TOTAL.labels(reason="approval_queue_full").inc()
            raise QueueFullError("Async approval queue is full; please retry shortly.")
        job_id = uuid.uuid4().hex
        now = time.time()
        roles = user.get("roles")
        roles_list = list(roles) if isinstance(roles, (list, tuple)) else [str(user.get("role") or "supervisor")]
        record: dict[str, object] = {
            "job_id": job_id,
            "job_type": "approval_resume",
            "thread_id": thread_id,
            "checkpoint_thread_id": checkpoint_thread_id,
            "owner_id": owner_id,
            "tenant_id": tenant_id,
            "step_id": step_id,
            "resume_payload": resume_payload,
            "user": {"user_id": str(user.get("user_id") or "supervisor"), "tenant_id": tenant_id, "roles": roles_list},
            "status": "queued",
            "queue_position": waiting_jobs + 1,
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        if not self._use_redis():
            self._prune_local_jobs(now, settings.chat_async_job_ttl_seconds)
            self._local_jobs[job_id] = record
            await self._local_job_queue.put(job_id)
            return job_id, self._local_job_queue.qsize()
        client = self._get_redis()
        if client is None:
            raise QueueUnavailableError("Distributed chat queue Redis store is unavailable.")
        await client.set(
            f"{_JOB_KEY_PREFIX}{job_id}",
            json.dumps(record, default=str),
            ex=settings.chat_async_job_ttl_seconds,
        )
        return job_id, int(await client.rpush(_JOB_QUEUE_KEY, job_id))

    def _prune_local_jobs(self, now: float, ttl_seconds: int) -> None:
        expired = [
            jid
            for jid, rec in self._local_jobs.items()
            if now - float(cast(float | int, rec.get("updated_at", now))) > ttl_seconds
        ]
        for jid in expired:
            self._local_jobs.pop(jid, None)

    async def _load_job_record(self, job_id: str) -> dict[str, object] | None:
        if not self._use_redis():
            return self._local_jobs.get(job_id)
        client = self._get_redis()
        if client is None:
            return None
        raw = await client.get(f"{_JOB_KEY_PREFIX}{job_id}")
        if not raw:
            return None
        loaded = json.loads(raw)
        return cast(dict[str, object], loaded) if isinstance(loaded, dict) else None

    async def _save_job_record(self, job_id: str, record: dict[str, object]) -> None:
        record["updated_at"] = time.time()
        if not self._use_redis():
            self._local_jobs[job_id] = record
            return
        client = self._get_redis()
        if client is None:
            return
        await client.set(
            f"{_JOB_KEY_PREFIX}{job_id}",
            json.dumps(record, default=str),
            ex=get_settings().chat_async_job_ttl_seconds,
        )

    async def purge_local_jobs(
        self, owner_id: str, tenant_id: str | None, *, dry_run: bool = False
    ) -> int:
        """Purge local fallback job records for RTBF without touching other tenants."""
        if self._use_redis():
            return 0
        matching = [
            job_id
            for job_id, record in self._local_jobs.items()
            if str(record.get("owner_id") or "") == owner_id
            and (tenant_id is None or str(record.get("tenant_id") or "") == tenant_id)
        ]
        if dry_run:
            return len(matching)
        matching_set = set(matching)
        for job_id in matching:
            self._local_jobs.pop(job_id, None)
        if matching:
            remaining: list[str] = []
            while True:
                try:
                    remaining.append(self._local_job_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            for job_id in remaining:
                if job_id not in matching_set:
                    await self._local_job_queue.put(job_id)
        return len(matching)

    async def claim_job(self, job_id: str, worker_id: str) -> dict[str, object] | None:
        """Atomically claim a non-terminal job before executing it."""
        record = await self._load_job_record(job_id)
        if record is None or record.get("status") in {"completed", "failed"}:
            return None
        claim_key = f"{_JOB_CLAIM_PREFIX}{job_id}"
        if not self._use_redis():
            if job_id in self._local_job_claims:
                return None
            self._local_job_claims.add(job_id)
            return record
        client = self._get_redis()
        if client is None:
            return None
        claimed = await client.set(
            claim_key,
            worker_id,
            ex=max(60, int(self._active_ttl)),
            nx=True,
        )
        if not claimed:
            return None
        return record

    async def renew_job_claim(self, job_id: str, worker_id: str) -> bool:
        """Renew a claim only while it still belongs to this worker."""
        if not self._use_redis():
            return job_id in self._local_job_claims
        client = self._get_redis()
        if client is None:
            return False
        current = await client.get(f"{_JOB_CLAIM_PREFIX}{job_id}")
        current_text = current.decode("utf-8") if isinstance(current, bytes) else str(current or "")
        if current_text != worker_id:
            return False
        renewed = await client.set(
            f"{_JOB_CLAIM_PREFIX}{job_id}",
            worker_id,
            ex=max(60, int(self._active_ttl)),
            xx=True,
        )
        if not renewed:
            return False
        await client.zadd(
            _JOB_INFLIGHT_DEADLINES_KEY,
            {job_id: time.time() + max(60.0, float(self._active_ttl))},
        )
        return True

    async def _renew_job_loop(self, job_id: str, worker_id: str, interval: float) -> None:
        try:
            while True:
                await asyncio.sleep(interval)
                if not await self.renew_job_claim(job_id, worker_id):
                    return
        except asyncio.CancelledError:
            raise

    def start_job_heartbeat(self, job_id: str, worker_id: str) -> asyncio.Task[None]:
        """Keep a long-running job claim alive until the worker finishes."""
        existing = self._job_heartbeats.get(job_id)
        if existing is not None and not existing.done():
            return existing
        interval = max(1.0, min(self._active_ttl / 3.0, 60.0))
        task = asyncio.create_task(
            self._renew_job_loop(job_id, worker_id, interval),
            name=f"chat-job-heartbeat-{job_id}",
        )
        self._job_heartbeats[job_id] = task
        return task

    async def stop_job_heartbeat(self, job_id: str) -> None:
        task = self._job_heartbeats.pop(job_id, None)
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def get_job_status(
        self, job_id: str, *, owner_id: str, tenant_id: str
    ) -> ChatJobStatusResponse:
        """Fetch an async job status with strict owner and tenant isolation."""
        record = await self._load_job_record(job_id)
        if record is None:
            raise JobNotFoundError(f"Job '{job_id}' not found.")
        if record.get("owner_id") != owner_id or record.get("tenant_id") != tenant_id:
            raise JobOwnershipError("Job belongs to another principal.")
        raw_result = record.get("result")
        parsed_result = ChatResponse.model_validate(raw_result) if isinstance(raw_result, dict) else None
        return ChatJobStatusResponse(
            job_id=str(record["job_id"]),
            thread_id=str(record["thread_id"]),
            status=cast(
                Literal["queued", "running", "completed", "failed"],
                record["status"],
            ),
            queue_position=int(cast(int | float, record.get("queue_position") or 0)),
            result=parsed_result,
            error=str(record["error"]) if record.get("error") is not None else None,
            created_at=float(cast(float | int, record["created_at"])),
            updated_at=float(cast(float | int, record["updated_at"])),
        )

    async def pop_job_id(self, timeout_seconds: float = 1.0) -> str | None:
        """Pop the next queued job ID with at-least-once delivery semantics.

        Uses Redis ``BLMOVE`` into an in-flight list paired with a visibility
        deadline ZSET so crashed workers' jobs are reclaimed and re-queued.
        """
        if not self._use_redis():
            try:
                return await asyncio.wait_for(self._local_job_queue.get(), timeout=timeout_seconds)
            except TimeoutError:
                return None
        client = self._get_redis()
        if client is None:
            await asyncio.sleep(timeout_seconds)
            return None
        now = time.time()
        with suppress(Exception):
            await client.eval(
                _RECLAIM_EXPIRED_JOBS_SCRIPT,
                3,
                _JOB_INFLIGHT_DEADLINES_KEY,
                _JOB_INFLIGHT_KEY,
                _JOB_QUEUE_KEY,
                f"{now:.6f}",
            )
        blmove = getattr(client, "blmove", None)
        if callable(blmove):
            moved = await blmove(
                _JOB_QUEUE_KEY,
                _JOB_INFLIGHT_KEY,
                int(max(1, timeout_seconds)),
                "LEFT",
                "RIGHT",
            )
            if not moved:
                return None
            job_id = moved.decode("utf-8") if isinstance(moved, (bytes, bytearray)) else str(moved)
            visibility_ttl = max(60.0, float(self._active_ttl))
            await client.zadd(
                _JOB_INFLIGHT_DEADLINES_KEY,
                {job_id: time.time() + visibility_ttl},
            )
            return job_id
        res = await client.blpop(_JOB_QUEUE_KEY, timeout=int(max(1, timeout_seconds)))
        if not res:
            return None
        raw_id = res[1]
        job_id = raw_id.decode("utf-8") if isinstance(raw_id, (bytes, bytearray)) else str(raw_id)
        # Older Redis clients may not expose BLMOVE. Preserve at-least-once
        # delivery by registering the popped job in the same in-flight state
        # before handing it to a worker.
        await client.rpush(_JOB_INFLIGHT_KEY, job_id)
        await client.zadd(
            _JOB_INFLIGHT_DEADLINES_KEY,
            {job_id: time.time() + max(60.0, float(self._active_ttl))},
        )
        return job_id

    async def ack_job(self, job_id: str) -> None:
        """Acknowledge completion (or terminal failure) of an in-flight async job."""
        await self.stop_job_heartbeat(job_id)
        self._local_job_claims.discard(job_id)
        if not self._use_redis():
            return
        client = self._get_redis()
        if client is None:
            return
        with suppress(Exception):
            await client.zrem(_JOB_INFLIGHT_DEADLINES_KEY, job_id)
            await client.lrem(_JOB_INFLIGHT_KEY, 1, job_id)
            await client.delete(f"{_JOB_CLAIM_PREFIX}{job_id}")

    async def aclose(self) -> None:
        """Clear local waiters on shutdown."""
        for ticket_id in list(self._slot_heartbeats):
            await self._stop_slot_heartbeat(ticket_id)
        for job_id in list(self._job_heartbeats):
            await self.stop_job_heartbeat(job_id)
        async with self._local_lock:
            for ev in self._local_wait_events.values():
                ev.set()
            self._local_wait_events.clear()
            self._local_wait_queue.clear()
            self._local_active.clear()


_chat_queue: ChatExecutionQueue | None = None


def get_chat_queue() -> ChatExecutionQueue:
    """Return the singleton ChatExecutionQueue."""
    global _chat_queue
    if _chat_queue is None:
        _chat_queue = ChatExecutionQueue()
    return _chat_queue


def set_chat_queue(queue: ChatExecutionQueue | None) -> None:
    """Override the singleton ChatExecutionQueue (for tests/lifespan)."""
    global _chat_queue
    _chat_queue = queue
