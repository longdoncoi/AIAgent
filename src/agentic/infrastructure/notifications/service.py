"""Redis Streams notification service with severity filtering, retries, XAUTOCLAIM & DLQ."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any, Literal, cast

import httpx
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from src.agentic.domain.config import NotificationConfig
from src.agentic.infrastructure.notifications.channels import (
    ChannelSender,
    SlackChannel,
    TelegramChannel,
    ZaloChannel,
    severity_allowed,
)
from src.agentic.infrastructure.observability.metrics import (
    CIRCUIT_OPEN_GAUGE,
    NOTIFICATION_DELIVERIES_TOTAL,
    NOTIFICATION_DLQ_DEPTH,
)
from src.agentic.infrastructure.resilience import CircuitBreaker
from src.agentic.ports.observability import NotificationEvent

logger = logging.getLogger(__name__)

_GROUP = "agentic-notifiers"
_ATTEMPT_PREFIX = "notify:attempts:"


class NotificationService:
    """Durable Streams-backed outbound alerting with dedup, retry, XAUTOCLAIM, DLQ, and CB."""

    def __init__(self, config: NotificationConfig, *, redis: Redis | None = None) -> None:
        self._config = config
        self._redis = redis
        self._client = httpx.AsyncClient(timeout=config.http_timeout_seconds, follow_redirects=False)
        self._channels: list[ChannelSender] = []
        if config.slack_enabled:
            self._channels.append(SlackChannel(self._client, config))
        if config.telegram_enabled:
            self._channels.append(TelegramChannel(self._client, config))
        if config.zalo_enabled:
            self._channels.append(ZaloChannel(self._client, config))
        self._breaker = CircuitBreaker(
            failure_threshold=5,
            cooldown_seconds=60.0,
            on_state_change=lambda ch, opened: CIRCUIT_OPEN_GAUGE.labels(
                subsystem="notifications", target=ch
            ).set(1 if opened else 0),
        )
        self._stop = asyncio.Event()
        self._consumer_task: asyncio.Task[None] | None = None

    async def emit(self, event: NotificationEvent) -> bool:
        if not self._config.enabled:
            return False
        if not severity_allowed(event.severity, self._config.default_min_severity):
            return False
        if self._redis is not None and event.dedup_key and self._config.dedup_ttl_seconds > 0:
            ok = await self._redis.set(
                f"notify:dedup:{event.dedup_key}", "1", nx=True, ex=self._config.dedup_ttl_seconds
            )
            if not ok:
                return False
        payload = json.dumps(
            {
                "event_type": event.event_type,
                "severity": event.severity,
                "title": event.title,
                "summary": event.summary,
                "source": event.source,
                "dedup_key": event.dedup_key,
                "metadata": event.metadata,
            },
            ensure_ascii=False,
        )
        if self._redis is None:
            await self.deliver(event)
            return True
        await self._ensure_group()
        await self._redis.xadd(self._config.stream_key, {"payload": payload}, maxlen=10_000, approximate=True)
        return True

    async def deliver(self, event: NotificationEvent) -> dict[str, bool]:
        outcomes: dict[str, bool] = {}
        for channel in self._channels:
            if not severity_allowed(event.severity, channel.min_severity):
                continue
            if not self._breaker.allow(channel.name):
                NOTIFICATION_DELIVERIES_TOTAL.labels(channel=channel.name, status="circuit_open").inc()
                outcomes[channel.name] = False
                continue
            try:
                await channel.send(event)
                self._breaker.record_success(channel.name)
                NOTIFICATION_DELIVERIES_TOTAL.labels(channel=channel.name, status="sent").inc()
                outcomes[channel.name] = True
            except Exception as exc:
                self._breaker.record_failure(channel.name)
                NOTIFICATION_DELIVERIES_TOTAL.labels(channel=channel.name, status="failed").inc()
                logger.warning("Notification channel %s failed: %s", channel.name, exc)
                outcomes[channel.name] = False
        return outcomes

    async def _ensure_group(self) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.xgroup_create(self._config.stream_key, _GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def start_consumer(self, *, consumer_name: str = "api-1") -> None:
        if (
            self._config.enabled
            and self._config.consumer_enabled
            and self._redis is not None
            and self._consumer_task is None
        ):
            self._consumer_task = asyncio.create_task(self._consume_loop(consumer_name))

    async def _process_entry(self, entry_id: Any, raw_fields: dict[Any, Any]) -> None:
        assert self._redis is not None
        eid = entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)
        raw = raw_fields.get("payload") or raw_fields.get(b"payload")
        if raw is None:
            await self._redis.xack(self._config.stream_key, _GROUP, eid)
            return
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
        sev = str(data.get("severity", "warning"))
        if sev not in {"info", "warning", "critical"}:
            sev = "warning"
        event = NotificationEvent(
            event_type=str(data["event_type"]),
            severity=cast(Literal["info", "warning", "critical"], sev),
            title=str(data["title"]),
            summary=str(data["summary"]),
            source=str(data["source"]),
            dedup_key=str(data.get("dedup_key", "")),
            metadata=dict(data.get("metadata") or {}),
        )
        outcomes = await self.deliver(event)
        attempt_key = f"{_ATTEMPT_PREFIX}{eid}"
        if not outcomes or any(outcomes.values()):
            await self._redis.xack(self._config.stream_key, _GROUP, eid)
            await self._redis.delete(attempt_key)
            return

        attempts = int(await self._redis.incr(attempt_key))
        await self._redis.expire(attempt_key, 86400)
        if attempts >= max(1, self._config.max_retries):
            dlq_fields: dict[Any, Any] = {"payload": json.dumps(data, ensure_ascii=False)}
            await self._redis.xadd(self._config.dlq_key, dlq_fields, maxlen=5000, approximate=True)
            NOTIFICATION_DELIVERIES_TOTAL.labels(channel="all", status="dlq").inc()
            await self._redis.xack(self._config.stream_key, _GROUP, eid)
            await self._redis.delete(attempt_key)
            dlq_len = int(await self._redis.xlen(self._config.dlq_key))
            NOTIFICATION_DLQ_DEPTH.set(dlq_len)
        # Otherwise leave pending so XAUTOCLAIM retries after idle window.

    async def _consume_loop(self, consumer_name: str) -> None:
        assert self._redis is not None
        await self._ensure_group()
        while not self._stop.is_set():
            try:
                reclaimed = await self._redis.xautoclaim(
                    self._config.stream_key,
                    _GROUP,
                    consumer_name,
                    min_idle_time=30_000,
                    start_id="0-0",
                    count=10,
                )
                entries: list[tuple[Any, dict[Any, Any]]] = (
                    list(reclaimed[1]) if reclaimed and len(reclaimed) >= 2 else []
                )
                if len(entries) < 10:
                    batches: Any = await self._redis.xreadgroup(
                        _GROUP,
                        consumer_name,
                        {self._config.stream_key: ">"},
                        count=10 - len(entries),
                        block=1000,
                    )
                    if isinstance(batches, list):
                        for item in batches:
                            if isinstance(item, (list, tuple)) and len(item) == 2:
                                entries.extend(item[1])
                for entry_id, raw_fields in entries:
                    await self._process_entry(entry_id, raw_fields)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Notification consumer error: %s", exc)
                await asyncio.sleep(1.0)

    async def aclose(self) -> None:
        self._stop.set()
        if self._consumer_task is not None:
            self._consumer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._consumer_task
            self._consumer_task = None
        await self._client.aclose()
