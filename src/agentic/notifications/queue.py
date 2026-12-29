"""Durable Redis Streams notification queue with dedup, delayed retry, and DLQ."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any

from src.agentic.core.config import Settings, is_strict_env
from src.agentic.notifications.models import (
    ALL_CHANNELS,
    NotificationChannelName,
    NotificationEvent,
    QueuedNotificationEnvelope,
)

logger = logging.getLogger(__name__)

_CONSUMER_GROUP = "agentic-notifiers"
_MOVE_DUE_RETRIES_LUA = """
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, tonumber(ARGV[2]))
local moved = 0
for _, payload in ipairs(due) do
    if redis.call('ZREM', KEYS[1], payload) == 1 then
        redis.call('XADD', KEYS[2], 'MAXLEN', '~', ARGV[3], '*', 'payload', payload)
        moved = moved + 1
    end
end
return moved
"""


def _decode(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)


class NotificationQueue:
    """Durable notification queue backed by ``redis_state_url`` (noeviction)."""

    def __init__(
        self,
        settings: Settings,
        *,
        redis_client_getter: Any | None = None,
        consumer_name: str = "api-notifier-1",
    ) -> None:
        self._settings = settings
        self._redis_client_getter = redis_client_getter
        self._consumer_name = consumer_name
        self._stream_key = settings.notification_stream_key
        self._dlq_key = settings.notification_dlq_key
        self._retry_key = f"{settings.notification_stream_key}:retry"
        self._dedup_prefix = f"{settings.notification_stream_key}:dedup:"
        self._group_ready = False

        # Local fallback strictly for non-strict dev/test environments.
        self._local_queue: asyncio.Queue[tuple[str, QueuedNotificationEnvelope]] = asyncio.Queue(
            maxsize=settings.notification_stream_maxlen
        )
        self._local_retry: list[tuple[float, QueuedNotificationEnvelope]] = []
        self._local_dlq: deque[dict[str, Any]] = deque(maxlen=settings.notification_dlq_maxlen)
        self._local_dedup: dict[str, float] = {}
        self._local_seq = 0

    def _redis(self) -> Any | None:
        if callable(self._redis_client_getter):
            return self._redis_client_getter()
        if not self._settings.redis_state_url:
            return None
        from src.agentic.core.redis import get_async_redis_client

        return get_async_redis_client(self._settings.redis_state_url)

    async def _ensure_group(self, redis_cli: Any) -> None:
        if self._group_ready:
            return
        try:
            await redis_cli.xgroup_create(
                self._stream_key,
                _CONSUMER_GROUP,
                id="0",
                mkstream=True,
            )
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._group_ready = True

    def _check_local_dedup(self, event: NotificationEvent) -> bool:
        now = time.time()
        expired = [k for k, exp in self._local_dedup.items() if exp <= now]
        for key in expired:
            self._local_dedup.pop(key, None)
        if event.status == "resolved":
            self._local_dedup.pop(event.fingerprint, None)
            return False
        ttl = self._settings.notification_dedup_ttl_seconds
        if ttl <= 0:
            return False
        if event.fingerprint in self._local_dedup:
            return True
        self._local_dedup[event.fingerprint] = now + ttl
        return False

    async def enqueue(
        self,
        event: NotificationEvent,
        *,
        channels: tuple[NotificationChannelName, ...] = ALL_CHANNELS,
        bypass_dedup: bool = False,
    ) -> str:
        """Enqueue a notification event. Returns ``'queued'`` or ``'deduplicated'``."""
        target = list(event.target_channels or channels)
        envelope = QueuedNotificationEnvelope(
            event=event,
            pending_channels=target,
            enqueued_at=time.time(),
        )
        serialized = envelope.model_dump_json()
        redis_cli = self._redis()
        if redis_cli is not None:
            dedup_key = f"{self._dedup_prefix}{event.fingerprint}"
            if event.status == "resolved":
                await redis_cli.delete(dedup_key)
            elif not bypass_dedup and self._settings.notification_dedup_ttl_seconds > 0:
                accepted = await redis_cli.set(
                    dedup_key,
                    "1",
                    nx=True,
                    ex=self._settings.notification_dedup_ttl_seconds,
                )
                if not accepted:
                    return "deduplicated"
            await self._ensure_group(redis_cli)
            await redis_cli.xadd(
                self._stream_key,
                {"payload": serialized},
                maxlen=self._settings.notification_stream_maxlen,
                approximate=True,
            )
            return "queued"

        if is_strict_env(self._settings):
            raise RuntimeError("Notification state Redis is unavailable in strict environment.")
        if not bypass_dedup and self._check_local_dedup(event):
            return "deduplicated"
        self._local_seq += 1
        self._local_queue.put_nowait((f"local-{self._local_seq}", envelope))
        return "queued"

    async def read_batch(
        self,
        *,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[tuple[str, QueuedNotificationEnvelope]]:
        """Read pending envelopes from Redis Stream consumer group (or local queue)."""
        redis_cli = self._redis()
        if redis_cli is not None:
            await self._ensure_group(redis_cli)
            resp = await redis_cli.xreadgroup(
                _CONSUMER_GROUP,
                self._consumer_name,
                {self._stream_key: ">"},
                count=count,
                block=block_ms,
            )
            return self._parse_stream_response(resp)

        if is_strict_env(self._settings):
            raise RuntimeError("Notification state Redis is unavailable in strict environment.")
        items: list[tuple[str, QueuedNotificationEnvelope]] = []
        try:
            first = await asyncio.wait_for(
                self._local_queue.get(),
                timeout=max(0.05, block_ms / 1000.0),
            )
            items.append(first)
        except TimeoutError:
            return []
        while len(items) < count:
            try:
                items.append(self._local_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return items

    async def claim_stale(
        self,
        *,
        min_idle_ms: int = 30_000,
        count: int = 10,
    ) -> list[tuple[str, QueuedNotificationEnvelope]]:
        """Reclaim stalled entries left un-acked by crashed replicas via ``XAUTOCLAIM``."""
        redis_cli = self._redis()
        if redis_cli is None or not hasattr(redis_cli, "xautoclaim"):
            return []
        await self._ensure_group(redis_cli)
        result = await redis_cli.xautoclaim(
            self._stream_key,
            _CONSUMER_GROUP,
            self._consumer_name,
            min_idle_time=min_idle_ms,
            start_id="0-0",
            count=count,
        )
        if not result or len(result) < 2:
            return []
        entries = result[1]
        return self._parse_entries(entries)

    def _parse_stream_response(self, resp: Any) -> list[tuple[str, QueuedNotificationEnvelope]]:
        if not resp:
            return []
        parsed: list[tuple[str, QueuedNotificationEnvelope]] = []
        for _stream, entries in resp:
            parsed.extend(self._parse_entries(entries))
        return parsed

    def _parse_entries(self, entries: Any) -> list[tuple[str, QueuedNotificationEnvelope]]:
        parsed: list[tuple[str, QueuedNotificationEnvelope]] = []
        for entry_id, fields in entries or []:
            eid = _decode(entry_id)
            raw_payload: Any = None
            if isinstance(fields, dict):
                raw_payload = fields.get("payload") or fields.get(b"payload")
            if raw_payload is None:
                continue
            try:
                envelope = QueuedNotificationEnvelope.model_validate_json(_decode(raw_payload))
                parsed.append((eid, envelope))
            except Exception as exc:
                logger.warning("Skipping malformed notification stream entry %s: %s", eid, exc)
        return parsed

    async def ack(self, entry_id: str) -> None:
        redis_cli = self._redis()
        if redis_cli is not None and not entry_id.startswith("local-"):
            await redis_cli.xack(self._stream_key, _CONSUMER_GROUP, entry_id)

    async def schedule_retry(
        self,
        envelope: QueuedNotificationEnvelope,
        *,
        delay_seconds: float,
    ) -> None:
        """Schedule an envelope for delayed retry on only its remaining channels."""
        due_at = time.time() + max(0.1, delay_seconds)
        redis_cli = self._redis()
        if redis_cli is not None:
            await redis_cli.zadd(self._retry_key, {envelope.model_dump_json(): due_at})
            return
        if is_strict_env(self._settings):
            raise RuntimeError("Notification state Redis is unavailable in strict environment.")
        self._local_retry.append((due_at, envelope))

    async def promote_due_retries(self, *, batch_size: int = 50) -> int:
        """Atomically move due retry payloads back into the main stream."""
        now = time.time()
        redis_cli = self._redis()
        if redis_cli is not None:
            moved = await redis_cli.eval(
                _MOVE_DUE_RETRIES_LUA,
                2,
                self._retry_key,
                self._stream_key,
                now,
                batch_size,
                self._settings.notification_stream_maxlen,
            )
            return int(moved or 0)
        moved = 0
        still_waiting: list[tuple[float, QueuedNotificationEnvelope]] = []
        for due_at, env in self._local_retry:
            if due_at <= now and moved < batch_size:
                self._local_seq += 1
                self._local_queue.put_nowait((f"local-{self._local_seq}", env))
                moved += 1
            else:
                still_waiting.append((due_at, env))
        self._local_retry = still_waiting
        return moved

    async def push_dlq(
        self,
        envelope: QueuedNotificationEnvelope,
        *,
        failed_channels: list[NotificationChannelName],
        errors: dict[str, str],
    ) -> None:
        """Persist permanently failed channel deliveries into the DLQ stream."""
        dlq_envelope = envelope.model_copy(
            update={
                "pending_channels": failed_channels,
                "last_error_by_channel": {**envelope.last_error_by_channel, **errors},
            }
        )
        serialized = dlq_envelope.model_dump_json()
        redis_cli = self._redis()
        if redis_cli is not None:
            await redis_cli.xadd(
                self._dlq_key,
                {"payload": serialized, "failed_at": str(time.time())},
                maxlen=self._settings.notification_dlq_maxlen,
                approximate=True,
            )
            return
        self._local_seq += 1
        self._local_dlq.append(
            {
                "entry_id": f"local-dlq-{self._local_seq}",
                "failed_at": time.time(),
                "envelope": json.loads(serialized),
            }
        )

    async def list_dlq(self, *, limit: int = 50) -> list[dict[str, Any]]:
        capped = max(1, min(limit, 100))
        redis_cli = self._redis()
        if redis_cli is not None:
            rows = await redis_cli.xrevrange(self._dlq_key, count=capped)
            out: list[dict[str, Any]] = []
            for entry_id, fields in rows or []:
                raw_payload = fields.get("payload") or fields.get(b"payload")
                raw_failed_at = fields.get("failed_at") or fields.get(b"failed_at")
                if raw_payload is None:
                    continue
                out.append(
                    {
                        "entry_id": _decode(entry_id),
                        "failed_at": float(_decode(raw_failed_at)) if raw_failed_at else None,
                        "envelope": json.loads(_decode(raw_payload)),
                    }
                )
            return out
        return list(reversed(list(self._local_dlq)[-capped:]))

    async def replay_dlq(self, *, entry_id: str | None = None, limit: int = 50) -> int:
        """Re-enqueue one DLQ entry (or up to ``limit`` entries) and remove them from DLQ."""
        redis_cli = self._redis()
        replayed = 0
        if redis_cli is not None:
            await self._ensure_group(redis_cli)
            if entry_id:
                rows = await redis_cli.xrange(self._dlq_key, min=entry_id, max=entry_id, count=1)
            else:
                rows = await redis_cli.xrange(self._dlq_key, count=max(1, min(limit, 100)))
            for raw_id, fields in rows or []:
                raw_payload = fields.get("payload") or fields.get(b"payload")
                if raw_payload is None:
                    continue
                env = QueuedNotificationEnvelope.model_validate_json(_decode(raw_payload))
                reset_env = env.model_copy(
                    update={"attempts_by_channel": {}, "enqueued_at": time.time()}
                )
                await redis_cli.xadd(
                    self._stream_key,
                    {"payload": reset_env.model_dump_json()},
                    maxlen=self._settings.notification_stream_maxlen,
                    approximate=True,
                )
                await redis_cli.xdel(self._dlq_key, raw_id)
                replayed += 1
            return replayed

        remaining: deque[dict[str, Any]] = deque(maxlen=self._settings.notification_dlq_maxlen)
        for item in self._local_dlq:
            match = (entry_id is None and replayed < limit) or (item["entry_id"] == entry_id)
            if match:
                env = QueuedNotificationEnvelope.model_validate(item["envelope"])
                reset_env = env.model_copy(
                    update={"attempts_by_channel": {}, "enqueued_at": time.time()}
                )
                self._local_seq += 1
                self._local_queue.put_nowait((f"local-{self._local_seq}", reset_env))
                replayed += 1
            else:
                remaining.append(item)
        self._local_dlq = remaining
        return replayed

    async def depths(self) -> tuple[int, int]:
        """Return ``(stream_depth, dlq_depth)``."""
        redis_cli = self._redis()
        if redis_cli is not None:
            stream_len = int(await redis_cli.xlen(self._stream_key))
            retry_len = int(await redis_cli.zcard(self._retry_key))
            dlq_len = int(await redis_cli.xlen(self._dlq_key))
            return stream_len + retry_len, dlq_len
        return self._local_queue.qsize() + len(self._local_retry), len(self._local_dlq)
