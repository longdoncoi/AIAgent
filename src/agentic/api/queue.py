"""Distributed and local chat execution queue, backpressure, and async job worker pool."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import cast

from src.agentic.api.queue_jobs import QueueJobMixin
from src.agentic.api.queue_scripts import (
    ACTIVE_SLOTS_KEY as _ACTIVE_SLOTS_KEY,
)
from src.agentic.api.queue_scripts import (
    APPROVAL_DEDUPE_PREFIX as _APPROVAL_DEDUPE_PREFIX,
)
from src.agentic.api.queue_scripts import (
    JOB_KEY_PREFIX as _JOB_KEY_PREFIX,
)
from src.agentic.api.queue_scripts import (
    JOB_QUEUE_KEY as _JOB_QUEUE_KEY,
)
from src.agentic.api.queue_scripts import (
    RECLAIM_EXPIRED_JOBS_SCRIPT as _RECLAIM_EXPIRED_JOBS_SCRIPT,
)
from src.agentic.api.queue_scripts import (
    RELEASE_SLOT_SCRIPT as _RELEASE_SLOT_SCRIPT,
)
from src.agentic.api.queue_scripts import (
    RENEW_SLOT_SCRIPT as _RENEW_SLOT_SCRIPT,
)
from src.agentic.api.queue_scripts import (
    TRY_ACQUIRE_SCRIPT as _TRY_ACQUIRE_SCRIPT,
)
from src.agentic.api.queue_scripts import (
    WAIT_QUEUE_KEY as _WAIT_QUEUE_KEY,
)
from src.agentic.api.queue_types import (
    JobNotFoundError,
    JobOwnershipError,
    QueueFullError,
    QueueTicket,
    QueueTimeoutError,
    QueueUnavailableError,
    RedisClientProto,
)
from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.observability.metrics import (
    CHAT_ACTIVE_EXECUTIONS,
    CHAT_QUEUE_DEPTH,
    CHAT_QUEUE_REJECTIONS_TOTAL,
    CHAT_QUEUE_WAIT_DURATION,
)

__all__ = [
    "_RECLAIM_EXPIRED_JOBS_SCRIPT",
    "ChatExecutionQueue",
    "JobNotFoundError",
    "JobOwnershipError",
    "QueueFullError",
    "QueueTicket",
    "QueueTimeoutError",
    "QueueUnavailableError",
    "get_chat_queue",
    "set_chat_queue",
]

logger = logging.getLogger(__name__)


class ChatExecutionQueue(QueueJobMixin):

    """Admission-controlled FIFO queue for bounding concurrent chat graph executions."""

    def __init__(
        self,
        *,
        redis_client: RedisClientProto | None = None,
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
        self._redis: RedisClientProto | None = redis_client
        self._owns_redis = redis_client is None
        self._local_loop: asyncio.AbstractEventLoop | None = None
        # A job that outlives the slot TTL must keep its admission slot, or the
        # queue admits past ``max_concurrent``. Renewal is best-effort.
        self._slot_heartbeats: dict[str, asyncio.Task[None]] = {}
        self._job_heartbeats: dict[str, asyncio.Task[None]] = {}
        self._local_job_claims: set[str] = set()
        # Maps a server-bound approval identity to the job that first queued it.
        self._local_approval_dedupe: dict[str, tuple[str, float]] = {}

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
        self._local_approval_dedupe.clear()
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

    def uses_distributed_backend(self) -> bool:
        """True when jobs are executed by a worker pool instead of this process."""
        return bool(get_settings().chat_queue_enabled and self._use_redis())

    def _get_redis(self) -> RedisClientProto | None:
        if not self._use_redis():
            return None
        if self._redis is not None:
            return self._redis
        settings = get_settings()
        from src.agentic.core.redis import get_async_redis_client

        client = cast(
            RedisClientProto | None,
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
            if not bool(renewed):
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

    async def _wait_step(
        self, ticket_id: str, step_timeout: float, *, attempt: int = 0
    ) -> None:
        if self._use_redis():
            # Redis waiters poll a Lua script; an unjittered 100ms spin across
            # hundreds of waiters hammers the authoritative state instance.
            # Exponential backoff with equal jitter cuts eval load while
            # keeping wake-up latency low for newly freed slots.
            ceiling = min(1.0, 0.05 * (2 ** min(attempt, 16)))
            delay = min(step_timeout, ceiling * (0.5 + 0.5 * random.random()))
            if delay > 0:
                await asyncio.sleep(delay)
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
        attempt = 0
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
                await self._wait_step(ticket_id, remaining, attempt=attempt)
                attempt += 1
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
        attempt = 0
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
                await self._wait_step(
                    ticket_id, min(self._heartbeat_interval, remaining), attempt=attempt
                )
                attempt += 1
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
        now = time.time()
        fingerprint = str(resume_payload.get("fingerprint") or "")
        turn_id = str(resume_payload.get("turn_id") or "")
        # The reservation must identify the *decision*, not just the step:
        # approve/reject and modified inputs are distinct mutations of the same
        # pending checkpoint and must never dedupe onto one another.
        decision_fingerprint = json.dumps(
            {
                "approved": bool(resume_payload.get("approved", False)),
                "reason": str(resume_payload.get("reason") or ""),
                "modified_input": str(resume_payload.get("modified_input") or ""),
                "args_digest": str(resume_payload.get("args_digest") or ""),
                "approver_id": str(resume_payload.get("approver_id") or ""),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        dedupe_identity = "|".join(
            (
                tenant_id,
                thread_id,
                str(step_id),
                fingerprint,
                turn_id,
                hashlib.sha256(decision_fingerprint.encode("utf-8")).hexdigest(),
            )
        )
        dedupe_token = hashlib.sha256(dedupe_identity.encode("utf-8")).hexdigest()
        job_id, duplicate = await self._reserve_approval_job(
            dedupe_token, settings.chat_async_job_ttl_seconds
        )
        if duplicate:
            logger.info(
                "Approval resume for thread %s step %s is already queued as job %s",
                thread_id,
                step_id,
                job_id,
            )
            return job_id, 0
        roles = user.get("roles")
        roles_list = (
            list(roles)
            if isinstance(roles, (list, tuple))
            else ([str(user["role"])] if user.get("role") else [])
        )
        record: dict[str, object] = {
            "job_id": job_id,
            "job_type": "approval_resume",
            "thread_id": thread_id,
            "checkpoint_thread_id": checkpoint_thread_id,
            "owner_id": owner_id,
            "approver_id": str(resume_payload.get("approver_id") or ""),
            "tenant_id": tenant_id,
            "step_id": step_id,
            "resume_payload": resume_payload,
            "approval_dedupe_token": dedupe_token,
            "resume_attempts": 0,
            "user": {
                "user_id": str(user.get("user_id") or owner_id),
                "tenant_id": tenant_id,
                "roles": roles_list,
                "client_id": str(user.get("client_id") or "unattributed"),
                "department": str(user.get("department") or "public"),
            },
            "status": "queued",
            "queue_position": waiting_jobs + 1,
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        try:
            if not self._use_redis():
                self._prune_local_jobs(now, settings.chat_async_job_ttl_seconds)
                self._local_jobs[job_id] = record
                await self._local_job_queue.put(job_id)
                return job_id, self._local_job_queue.qsize()
            client = self._get_redis()
            if client is None:
                raise QueueUnavailableError(
                    "Distributed chat queue Redis store is unavailable."
                )
            await client.set(
                f"{_JOB_KEY_PREFIX}{job_id}",
                json.dumps(record, default=str),
                ex=settings.chat_async_job_ttl_seconds,
            )
            return job_id, int(await client.rpush(_JOB_QUEUE_KEY, job_id))
        except BaseException:
            # Never leave a reservation that points at a job which was not
            # persisted; a retry must be able to queue the same decision.
            await self.release_approval_dedupe(dedupe_token, job_id)
            raise

    async def _reserve_approval_job(
        self, dedupe_token: str, ttl_seconds: int
    ) -> tuple[str, bool]:
        """Reserve a unique job for a server-bound approval identity.

        Returns ``(job_id, duplicate)``. Duplicate submissions receive the
        already-queued job ID and must not execute the resume a second time.
        """
        if not self._use_redis():
            now = time.time()
            expired = [
                key
                for key, (_job_id, expiry) in self._local_approval_dedupe.items()
                if expiry <= now
            ]
            for key in expired:
                self._local_approval_dedupe.pop(key, None)
            existing = self._local_approval_dedupe.get(dedupe_token)
            if existing is not None:
                return existing[0], True
            job_id = uuid.uuid4().hex
            self._local_approval_dedupe[dedupe_token] = (
                job_id,
                now + ttl_seconds,
            )
            return job_id, False
        client = self._get_redis()
        if client is None:
            raise QueueUnavailableError(
                "Distributed chat queue Redis store is unavailable."
            )
        key = f"{_APPROVAL_DEDUPE_PREFIX}{dedupe_token}"
        for _ in range(2):
            existing_raw = await client.get(key)
            if existing_raw:
                existing_id = (
                    existing_raw.decode("utf-8")
                    if isinstance(existing_raw, bytes)
                    else str(existing_raw)
                )
                if await self._load_job_record(existing_id) is not None:
                    return existing_id, True
                # The job record expired before the reservation did.
                await client.delete(key)
            job_id = uuid.uuid4().hex
            reserved = await client.set(key, job_id, ex=ttl_seconds, nx=True)
            if reserved:
                return job_id, False
        raise QueueUnavailableError("Unable to reserve an approval resume slot.")

    async def release_approval_dedupe(self, dedupe_token: str, job_id: str) -> None:
        """Release a reservation without deleting a newer job's reservation."""
        if not self._use_redis():
            existing = self._local_approval_dedupe.get(dedupe_token)
            if existing is not None and existing[0] == job_id:
                self._local_approval_dedupe.pop(dedupe_token, None)
            return
        client = self._get_redis()
        if client is None:
            return
        key = f"{_APPROVAL_DEDUPE_PREFIX}{dedupe_token}"
        with suppress(Exception):
            current = await client.get(key)
            current_id = (
                current.decode("utf-8")
                if isinstance(current, bytes)
                else str(current or "")
            )
            if current_id == job_id:
                await client.delete(key)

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
