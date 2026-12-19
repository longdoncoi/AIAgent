"""Async job lifecycle for :class:`api.queue.ChatExecutionQueue`.

The mixin owns job persistence, claiming, heartbeats, visibility-deadline
reclaiming, status reads, and acknowledgement. Splitting it from the admission
queue keeps both units small enough to review while preserving one public
``ChatExecutionQueue`` API.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import suppress
from typing import Literal, cast

from src.agentic.api.queue_scripts import (
    JOB_CLAIM_PREFIX,
    JOB_INFLIGHT_DEADLINES_KEY,
    JOB_INFLIGHT_KEY,
    JOB_KEY_PREFIX,
    JOB_QUEUE_KEY,
    JOB_RETRY_KEY,
    RECLAIM_EXPIRED_JOBS_SCRIPT,
    RENEW_JOB_CLAIM_SCRIPT,
    REQUEUE_DUE_JOBS_SCRIPT,
)
from src.agentic.api.queue_types import (
    JobNotFoundError,
    JobOwnershipError,
    QueueUnavailableError,
    RedisClientProto,
)
from src.agentic.core.config import get_settings
from src.agentic.core.schemas import ChatJobStatusResponse, ChatResponse


class QueueJobMixin:
    """Job persistence and at-least-once delivery semantics."""

    _active_ttl: float
    _job_heartbeats: dict[str, asyncio.Task[None]]
    _local_job_claims: set[str]
    _local_job_queue: asyncio.Queue[str]
    _local_jobs: dict[str, dict[str, object]]
    _redis: RedisClientProto | None

    def _use_redis(self) -> bool:  # pragma: no cover - implemented by the host
        raise NotImplementedError

    def _get_redis(self) -> RedisClientProto | None:  # pragma: no cover - host
        raise NotImplementedError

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
        raw = await client.get(f"{JOB_KEY_PREFIX}{job_id}")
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
            f"{JOB_KEY_PREFIX}{job_id}",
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
        claim_key = f"{JOB_CLAIM_PREFIX}{job_id}"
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
        claim_ttl_seconds = max(60, int(self._active_ttl))
        renewed = await client.eval(
            RENEW_JOB_CLAIM_SCRIPT,
            2,
            f"{JOB_CLAIM_PREFIX}{job_id}",
            JOB_INFLIGHT_DEADLINES_KEY,
            worker_id,
            str(claim_ttl_seconds * 1000),
            f"{time.time() + max(60.0, float(self._active_ttl)):.6f}",
            job_id,
        )
        return bool(renewed)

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
        is_owner = record.get("owner_id") == owner_id
        is_approver = (
            record.get("job_type") == "approval_resume"
            and bool(record.get("approver_id"))
            and record.get("approver_id") == owner_id
        )
        if record.get("tenant_id") != tenant_id or (not is_owner and not is_approver):
            raise JobOwnershipError("Job belongs to another principal.")
        raw_result = record.get("result")
        parsed_result = (
            ChatResponse.model_validate(raw_result) if isinstance(raw_result, dict) else None
        )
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
                return await asyncio.wait_for(
                    self._local_job_queue.get(), timeout=timeout_seconds
                )
            except TimeoutError:
                return None
        client = self._get_redis()
        if client is None:
            await asyncio.sleep(timeout_seconds)
            return None
        now = time.time()
        with suppress(Exception):
            await client.eval(
                REQUEUE_DUE_JOBS_SCRIPT,
                2,
                JOB_RETRY_KEY,
                JOB_QUEUE_KEY,
                f"{now:.6f}",
            )
        with suppress(Exception):
            await client.eval(
                RECLAIM_EXPIRED_JOBS_SCRIPT,
                3,
                JOB_INFLIGHT_DEADLINES_KEY,
                JOB_INFLIGHT_KEY,
                JOB_QUEUE_KEY,
                f"{now:.6f}",
            )
        blmove = getattr(client, "blmove", None)
        if callable(blmove):
            moved = await blmove(
                JOB_QUEUE_KEY,
                JOB_INFLIGHT_KEY,
                int(max(1, timeout_seconds)),
                "LEFT",
                "RIGHT",
            )
            if not moved:
                return None
            job_id = (
                moved.decode("utf-8")
                if isinstance(moved, (bytes, bytearray))
                else str(moved)
            )
            visibility_ttl = max(60.0, float(self._active_ttl))
            await client.zadd(
                JOB_INFLIGHT_DEADLINES_KEY,
                {job_id: time.time() + visibility_ttl},
            )
            return job_id
        res = await client.blpop(JOB_QUEUE_KEY, timeout=int(max(1, timeout_seconds)))
        if not res:
            return None
        raw_id = res[1]
        job_id = (
            raw_id.decode("utf-8")
            if isinstance(raw_id, (bytes, bytearray))
            else str(raw_id)
        )
        # Older Redis clients may not expose BLMOVE. Preserve at-least-once
        # delivery by registering the popped job in the same in-flight state
        # before handing it to a worker.
        await client.rpush(JOB_INFLIGHT_KEY, job_id)
        await client.zadd(
            JOB_INFLIGHT_DEADLINES_KEY,
            {job_id: time.time() + max(60.0, float(self._active_ttl))},
        )
        return job_id

    async def requeue_job(self, job_id: str, *, delay_seconds: float = 0.0) -> None:
        """Retry a transiently failed job after a bounded backoff.

        Redis keeps the job in a retry ZSET and a worker promotes it when the
        due time passes. The local backend is only used for single-process
        development, so it can be re-queued directly.
        """
        if not self._use_redis():
            await self._local_job_queue.put(job_id)
            return
        client = self._get_redis()
        if client is None:
            raise QueueUnavailableError(
                "Distributed chat queue Redis store is unavailable."
            )
        due = time.time() + max(0.0, float(delay_seconds))
        await client.zadd(JOB_RETRY_KEY, {job_id: due})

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
            await client.zrem(JOB_INFLIGHT_DEADLINES_KEY, job_id)
            await client.lrem(JOB_INFLIGHT_KEY, 1, job_id)
            await client.delete(f"{JOB_CLAIM_PREFIX}{job_id}")
