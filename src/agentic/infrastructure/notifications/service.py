"""Redis Streams notification service using the single shared CircuitBreaker."""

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
)
from src.agentic.infrastructure.observability.metrics import (
    CIRCUIT_OPEN_GAUGE,
    NOTIFICATION_DELIVERIES_TOTAL,
)
from src.agentic.infrastructure.resilience import CircuitBreaker
from src.agentic.ports.observability import NotificationEvent

logger = logging.getLogger(__name__)

_GROUP = "agentic-notifiers"


class NotificationService:
    """Durable Streams-backed outbound alerting with dedup, retry, DLQ, and shared CB."""

    def __init__(self, config: NotificationConfig, *, redis: Redis | None = None) -> None:
        self._config = config
        self._redis = redis
        self._client = httpx.AsyncClient(timeout=config.http_timeout_seconds)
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
        if self._config.enabled and self._redis is not None and self._consumer_task is None:
            self._consumer_task = asyncio.create_task(self._consume_loop(consumer_name))

    async def _consume_loop(self, consumer_name: str) -> None:
        assert self._redis is not None
        await self._ensure_group()
        while not self._stop.is_set():
            try:
                batches: Any = await self._redis.xreadgroup(
                    _GROUP, consumer_name, {self._config.stream_key: ">"}, count=10, block=1000
                )
                if not isinstance(batches, list):
                    continue
                for item in batches:
                    if not (isinstance(item, (list, tuple)) and len(item) == 2):
                        continue
                    for entry_id, raw_fields in item[1]:
                        raw = raw_fields.get("payload") or raw_fields.get(b"payload")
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
                        eid = entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)
                        if not outcomes or any(outcomes.values()):
                            await self._redis.xack(self._config.stream_key, _GROUP, eid)
                        else:
                            dlq_fields: dict[Any, Any] = {"payload": json.dumps(data, ensure_ascii=False)}
                            await self._redis.xadd(self._config.dlq_key, dlq_fields, maxlen=5000, approximate=True)
                            await self._redis.xack(self._config.stream_key, _GROUP, eid)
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
