"""Unified Redis Streams durable job queue (replaces buggy 1,777L BLMOVE/ZADD queue).

Guarantees:
- XREADGROUP consumer groups + XAUTOCLAIM crash recovery
- max_attempts poison-pill protection routing exhausted messages to DLQ
- XACK ONLY after durable caller commit (never inside blind finally blocks)
- Real RTBF purge_by_owner scanning Redis Streams entries
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from src.agentic.domain.config import RedisConfig
from src.agentic.infrastructure.observability.metrics import JOB_QUEUE_DEPTH, JOB_QUEUE_DLQ_DEPTH
from src.agentic.ports.queue import JobEnvelope

logger = logging.getLogger(__name__)

_CONSUMER_GROUP = "agentic-workers"
_ATTEMPT_KEY_PREFIX = "agentic:jobs:attempts:"
_ATTEMPT_TTL_SECONDS = 86400 * 7


class RedisStreamsJobQueue:
    """At-least-once durable queue backed by state Redis (noeviction)."""

    def __init__(self, redis: Redis, config: RedisConfig) -> None:
        self._redis = redis
        self._stream = config.job_stream_key
        self._dlq = config.job_dlq_key
        self._max_attempts = config.job_max_attempts
        self._claim_idle_ms = config.job_claim_idle_ms
        self._maxlen = max(1000, config.max_queue_depth * 5)
        self._group_ready = False

    async def ensure_group(self) -> None:
        if self._group_ready:
            return
        try:
            await self._redis.xgroup_create(self._stream, _CONSUMER_GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._group_ready = True

    async def enqueue(self, job: JobEnvelope) -> str:
        await self.ensure_group()
        depth = int(await self._redis.xlen(self._stream))
        if depth >= self._maxlen:
            from src.agentic.domain.errors import QueueFullError

            raise QueueFullError("Durable job stream reached capacity.")
        body = json.dumps(
            {
                "job_id": job.job_id,
                "job_type": job.job_type,
                "tenant_id": job.tenant_id,
                "owner_id": job.owner_id,
                "thread_id": job.thread_id,
                "payload": job.payload,
                "attempt": job.attempt,
            },
            ensure_ascii=False,
        )
        entry_id = await self._redis.xadd(
            self._stream,
            {"body": body, "tenant_id": job.tenant_id, "owner_id": job.owner_id},
            maxlen=self._maxlen,
            approximate=True,
        )
        return str(entry_id)

    async def _increment_attempts(self, job_id: str) -> int:
        key = f"{_ATTEMPT_KEY_PREFIX}{job_id}"
        count = int(await self._redis.incr(key))
        await self._redis.expire(key, _ATTEMPT_TTL_SECONDS)
        return count

    async def _move_to_dlq(self, entry_id: str, raw_fields: dict[str, str], reason: str) -> None:
        dlq_fields: dict[Any, Any] = {**raw_fields, "dlq_reason": reason[:256], "original_id": entry_id}
        await self._redis.xadd(
            self._dlq,
            dlq_fields,
            maxlen=self._maxlen,
            approximate=True,
        )
        await self._redis.xack(self._stream, _CONSUMER_GROUP, entry_id)
        await self._redis.xdel(self._stream, entry_id)

    def _parse(self, entry_id: str, fields: dict[str, str], attempt: int) -> JobEnvelope:
        data = json.loads(fields["body"])
        return JobEnvelope(
            job_id=str(data["job_id"]),
            job_type=str(data["job_type"]),
            tenant_id=str(data["tenant_id"]),
            owner_id=str(data["owner_id"]),
            thread_id=str(data["thread_id"]),
            payload=dict(data.get("payload") or {}),
            attempt=attempt,
            stream_entry_id=entry_id,
        )

    async def claim(self, *, consumer: str, count: int = 1, block_ms: int = 1000) -> list[JobEnvelope]:
        await self.ensure_group()
        jobs: list[JobEnvelope] = []

        # 1. Reclaim stalled pending messages from crashed consumers (XAUTOCLAIM)
        reclaimed = await self._redis.xautoclaim(
            self._stream,
            _CONSUMER_GROUP,
            consumer,
            min_idle_time=self._claim_idle_ms,
            start_id="0-0",
            count=count,
        )
        entries: list[tuple[str, dict[str, str]]] = list(reclaimed[1]) if reclaimed and len(reclaimed) >= 2 else []

        # 2. Read fresh entries when reclaimed quota hasn't filled batch
        remaining = max(0, count - len(entries))
        if remaining > 0:
            batches: Any = await self._redis.xreadgroup(
                _CONSUMER_GROUP,
                consumer,
                {self._stream: ">"},
                count=remaining,
                block=block_ms,
            )
            if isinstance(batches, list):
                for item in batches:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        entries.extend(item[1])

        for entry_id, raw_fields in entries:
            eid = entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)
            fields = {
                (k.decode("utf-8") if isinstance(k, bytes) else str(k)): (
                    v.decode("utf-8") if isinstance(v, bytes) else str(v)
                )
                for k, v in raw_fields.items()
            }
            try:
                parsed_meta = json.loads(fields.get("body", "{}"))
                job_id = str(parsed_meta["job_id"])
            except (KeyError, ValueError) as exc:
                await self._move_to_dlq(eid, fields, f"malformed_payload:{exc}")
                continue

            attempt = await self._increment_attempts(job_id)
            if attempt > self._max_attempts:
                logger.warning("Job %s exceeded max_attempts=%s; moving to DLQ.", job_id, self._max_attempts)
                await self._move_to_dlq(eid, fields, "max_attempts_exceeded")
                continue

            jobs.append(self._parse(eid, fields, attempt))
        return jobs

    async def ack(self, job: JobEnvelope) -> None:
        if job.stream_entry_id:
            await self._redis.xack(self._stream, _CONSUMER_GROUP, job.stream_entry_id)
            await self._redis.delete(f"{_ATTEMPT_KEY_PREFIX}{job.job_id}")

    async def nack(self, job: JobEnvelope, *, reason: str) -> None:
        if not job.stream_entry_id:
            return
        if job.attempt >= self._max_attempts:
            fields = {
                "body": json.dumps(
                    {
                        "job_id": job.job_id,
                        "job_type": job.job_type,
                        "tenant_id": job.tenant_id,
                        "owner_id": job.owner_id,
                        "thread_id": job.thread_id,
                        "payload": job.payload,
                        "attempt": job.attempt,
                    },
                    ensure_ascii=False,
                ),
                "tenant_id": job.tenant_id,
                "owner_id": job.owner_id,
            }
            await self._move_to_dlq(job.stream_entry_id, fields, reason)
        # Otherwise leave pending so XAUTOCLAIM retries after claim_idle_ms.

    async def purge_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        removed = 0
        for stream_key in (self._stream, self._dlq):
            cursor = "-"
            while True:
                batch = await self._redis.xrange(stream_key, min=cursor, max="+", count=200)
                if not batch:
                    break
                for entry_id, raw_fields in batch:
                    if not isinstance(raw_fields, dict):
                        continue
                    eid = entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)
                    t = raw_fields.get("tenant_id") or raw_fields.get(b"tenant_id") or ""
                    o = raw_fields.get("owner_id") or raw_fields.get(b"owner_id") or ""
                    t_s = t.decode("utf-8") if isinstance(t, bytes) else str(t)
                    o_s = o.decode("utf-8") if isinstance(o, bytes) else str(o)
                    if t_s == tenant_id and o_s == owner_id:
                        removed += 1
                        if not dry_run:
                            with contextlib.suppress(ResponseError):
                                if stream_key == self._stream:
                                    await self._redis.xack(stream_key, _CONSUMER_GROUP, eid)
                            await self._redis.xdel(stream_key, eid)
                last_id = batch[-1][0]
                last_str = last_id.decode("utf-8") if isinstance(last_id, bytes) else str(last_id)
                cursor = f"({last_str}"
        return removed

    async def stats(self) -> dict[str, int]:
        depth = int(await self._redis.xlen(self._stream))
        dlq = int(await self._redis.xlen(self._dlq))
        JOB_QUEUE_DEPTH.set(depth)
        JOB_QUEUE_DLQ_DEPTH.set(dlq)
        return {"depth": depth, "dlq": dlq}

    async def aclose(self) -> None:
        return None
