"""Unit tests for notification queue, partial fan-out, dedup, rate limit, breaker, and DLQ."""

from __future__ import annotations

import pytest

from src.agentic.core.config import Settings
from src.agentic.notifications.circuit_breaker import ChannelCircuitBreaker
from src.agentic.notifications.dispatcher import NotificationDispatcher
from src.agentic.notifications.models import (
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
)
from src.agentic.notifications.queue import NotificationQueue
from src.agentic.notifications.rate_limit import ChannelRateLimiter, rate_spec_from_rps


class _StubChannel:
    def __init__(
        self,
        name: NotificationChannelName,
        outcomes: list[ChannelDeliveryResult],
        min_severity: NotificationSeverity = "info",
    ) -> None:
        self.name = name
        self.min_severity = min_severity
        self._outcomes = list(outcomes)
        self.sent_events: list[NotificationEvent] = []

    async def send(self, event: NotificationEvent) -> ChannelDeliveryResult:
        self.sent_events.append(event)
        if self._outcomes:
            return self._outcomes.pop(0)
        return ChannelDeliveryResult(outcome="sent", status_code=200)

    def status_snapshot(self) -> dict[str, object]:
        return {"channel": self.name, "enabled": True}

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_dedup_suppresses_duplicates_but_allows_resolved() -> None:
    settings = Settings(environment="test", notification_dedup_ttl_seconds=300)
    queue = NotificationQueue(settings)
    firing = NotificationEvent(
        event_type="prometheus_alert",
        severity="critical",
        status="firing",
        title="API Down",
        summary="5xx spike",
        fingerprint="fp-api-down",
    )
    resolved = firing.model_copy(update={"status": "resolved"})

    assert await queue.enqueue(firing) == "queued"
    assert await queue.enqueue(firing) == "deduplicated"
    assert await queue.enqueue(resolved) == "queued"
    # After resolved cleared dedup key, a subsequent firing is accepted again.
    assert await queue.enqueue(firing) == "queued"


@pytest.mark.asyncio
async def test_partial_fanout_retries_only_failed_channel_and_pushes_permanent_to_dlq() -> None:
    settings = Settings(environment="test", notification_max_retries=1)
    queue = NotificationQueue(settings)
    slack = _StubChannel("slack", [ChannelDeliveryResult(outcome="sent", status_code=200)])
    telegram = _StubChannel(
        "telegram",
        [
            ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=503,
                retry_after_seconds=0.1,
                error_message="temp error",
            ),
            ChannelDeliveryResult(outcome="sent", status_code=200),
        ],
    )
    zalo = _StubChannel(
        "zalo",
        [
            ChannelDeliveryResult(
                outcome="permanent_error",
                status_code=403,
                error_code="403",
                error_message="forbidden",
            )
        ],
    )
    dispatcher = NotificationDispatcher(
        queue=queue,
        channels={"slack": slack, "telegram": telegram, "zalo": zalo},
        rate_limiter=ChannelRateLimiter({"slack": (10, 1.0), "telegram": (10, 1.0), "zalo": (10, 1.0)}),
        circuit_breaker=ChannelCircuitBreaker(failure_threshold=5, cooldown_seconds=60.0),
        max_retries=1,
    )
    event = NotificationEvent(
        event_type="prometheus_alert",
        severity="critical",
        status="firing",
        title="DB Down",
        summary="Connection refused",
    )
    assert await queue.enqueue(event) == "queued"
    processed = await dispatcher.run_once(block_ms=50)
    assert processed == 1
    assert len(slack.sent_events) == 1
    assert len(telegram.sent_events) == 1
    assert len(zalo.sent_events) == 1

    # Zalo went straight to DLQ; Telegram is scheduled in retry queue.
    dlq = await queue.list_dlq()
    assert len(dlq) == 1
    assert dlq[0]["envelope"]["pending_channels"] == ["zalo"]

    # Force retry entry due now and run again: Slack must NOT be re-sent.
    queue._local_retry = [(0.0, env) for _, env in queue._local_retry]
    processed_retry = await dispatcher.run_once(block_ms=50)
    assert processed_retry == 1
    assert len(slack.sent_events) == 1
    assert len(telegram.sent_events) == 2
    assert len(zalo.sent_events) == 1

    # Replay DLQ entry resets attempts and re-queues only Zalo.
    replayed = await queue.replay_dlq(entry_id=dlq[0]["entry_id"])
    assert replayed == 1
    assert await queue.list_dlq() == []


@pytest.mark.asyncio
async def test_circuit_breaker_and_rate_limiter_isolation() -> None:
    breaker = ChannelCircuitBreaker(failure_threshold=2, cooldown_seconds=30.0)
    assert breaker.allow("zalo") is True
    assert breaker.record_failure("zalo") is False
    assert breaker.record_failure("zalo") is True
    assert breaker.allow("zalo") is False
    assert breaker.allow("slack") is True
    assert breaker.snapshot("zalo")["state"] == "open"
    breaker.record_success("zalo")
    assert breaker.snapshot("zalo")["state"] == "closed"

    assert rate_spec_from_rps(2.0) == (2, 1.0)
    assert rate_spec_from_rps(0.5) == (1, 2.0)

    limiter = ChannelRateLimiter({"slack": (1, 60.0)})
    allowed1, wait1 = await limiter.acquire("slack")
    allowed2, wait2 = await limiter.acquire("slack")
    assert allowed1 is True and wait1 == 0.0
    assert allowed2 is False and wait2 > 0.0


class _FakeStreamRedis:
    """Minimal async Redis fake covering Streams, ZSET retries, dedup, and rate limits."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.groups: set[tuple[str, str]] = set()
        self.acked: list[str] = []
        self._seq = 0

    def _next_id(self) -> str:
        self._seq += 1
        return f"{self._seq}-0"

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        del ex
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def delete(self, key: str) -> int:
        return 1 if self.kv.pop(key, None) is not None else 0

    async def xgroup_create(self, stream: str, group: str, id: str = "0", mkstream: bool = False) -> None:
        del id
        if (stream, group) in self.groups:
            raise RuntimeError("BUSYGROUP Consumer Group name already exists")
        self.groups.add((stream, group))
        if mkstream:
            self.streams.setdefault(stream, [])

    async def xadd(
        self,
        stream: str,
        fields: dict[str, str],
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> str:
        del maxlen, approximate
        entry_id = self._next_id()
        self.streams.setdefault(stream, []).append((entry_id, dict(fields)))
        return entry_id

    async def xreadgroup(
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int = 10,
        block: int = 1000,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        del group, consumer, block
        out: list[tuple[str, list[tuple[str, dict[str, str]]]]] = []
        for name in streams:
            entries = self.streams.get(name, [])[:count]
            if entries:
                self.streams[name] = self.streams[name][len(entries) :]
                out.append((name, entries))
        return out

    async def xautoclaim(
        self,
        stream: str,
        group: str,
        consumer: str,
        min_idle_time: int = 30_000,
        start_id: str = "0-0",
        count: int = 10,
    ) -> list[object]:
        del group, consumer, min_idle_time, start_id, count
        return ["0-0", self.streams.pop(stream, []), []]

    async def xack(self, stream: str, group: str, entry_id: str) -> int:
        del stream, group
        self.acked.append(entry_id)
        return 1

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.zsets.setdefault(key, {}).update(mapping)
        return len(mapping)

    async def zcard(self, key: str) -> int:
        return len(self.zsets.get(key, {}))

    async def xlen(self, stream: str) -> int:
        return len(self.streams.get(stream, []))

    async def xrevrange(self, stream: str, count: int = 50) -> list[tuple[str, dict[str, str]]]:
        return list(reversed(self.streams.get(stream, [])[-count:]))

    async def xrange(
        self,
        stream: str,
        min: str = "-",
        max: str = "+",
        count: int = 50,
    ) -> list[tuple[str, dict[str, str]]]:
        rows = self.streams.get(stream, [])
        if min != "-" and max != "+":
            return [(eid, f) for eid, f in rows if eid == min][:count]
        return rows[:count]

    async def xdel(self, stream: str, entry_id: str) -> int:
        rows = self.streams.get(stream, [])
        kept = [(eid, f) for eid, f in rows if eid != entry_id]
        deleted = len(rows) - len(kept)
        self.streams[stream] = kept
        return deleted

    async def eval(self, script: str, numkeys: int, *args: object) -> int:
        if "ZRANGEBYSCORE" in script:
            retry_key, stream_key = str(args[0]), str(args[1])
            now = float(str(args[2]))
            batch = int(str(args[3]))
            due = [
                payload
                for payload, score in self.zsets.get(retry_key, {}).items()
                if score <= now
            ][:batch]
            for payload in due:
                self.zsets[retry_key].pop(payload, None)
                await self.xadd(stream_key, {"payload": payload})
            return len(due)
        # Sliding-window rate limit Lua simulation
        del numkeys
        rl_key = str(args[0])
        now = float(str(args[1]))
        window = float(str(args[2]))
        max_req = int(str(args[3]))
        member = str(args[4])
        zset = self.zsets.setdefault(rl_key, {})
        for m, ts in list(zset.items()):
            if ts <= now - window:
                zset.pop(m, None)
        if len(zset) >= max_req:
            return -500
        zset[member] = now
        return 1


@pytest.mark.asyncio
async def test_redis_streams_queue_retry_dlq_replay_and_rate_limiter() -> None:
    redis = _FakeStreamRedis()
    settings = Settings(environment="test", notification_dedup_ttl_seconds=60, notification_max_retries=1)
    queue = NotificationQueue(settings, redis_client_getter=lambda: redis, consumer_name="pod-1")

    ev = NotificationEvent(
        event_type="hitl_pending",
        severity="warning",
        status="firing",
        title="Approval needed",
        summary="Step s1 paused",
        fingerprint="fp-redis-1",
    )
    assert await queue.enqueue(ev) == "queued"
    assert await queue.enqueue(ev) == "deduplicated"
    assert await queue.enqueue(ev.model_copy(update={"status": "resolved"})) == "queued"

    batch = await queue.read_batch(count=10, block_ms=50)
    assert len(batch) == 2
    eid, env = batch[0]
    await queue.ack(eid)
    assert eid in redis.acked

    await queue.schedule_retry(env, delay_seconds=0.01)
    retry_key = f"{settings.notification_stream_key}:retry"
    for payload in list(redis.zsets[retry_key]):
        redis.zsets[retry_key][payload] = 0.0
    assert await queue.promote_due_retries() == 1
    claimed = await queue.claim_stale(count=5)
    assert len(claimed) == 1

    await queue.push_dlq(env, failed_channels=["zalo"], errors={"zalo": "timeout"})
    dlq_items = await queue.list_dlq()
    assert len(dlq_items) == 1
    assert await queue.depths() == (0, 1)
    assert await queue.replay_dlq(entry_id=dlq_items[0]["entry_id"]) == 1
    assert await queue.replay_dlq() == 0

    # Redis rate limiter path
    limiter = ChannelRateLimiter({"slack": (1, 60.0)}, redis_client_getter=lambda: redis)
    assert (await limiter.acquire("slack"))[0] is True
    allowed2, wait2 = await limiter.acquire("slack")
    assert allowed2 is False and wait2 >= 0.1


@pytest.mark.asyncio
async def test_dispatcher_severity_skip_circuit_open_rate_limit_and_lifecycle() -> None:
    settings = Settings(environment="test", notification_max_retries=1)
    queue = NotificationQueue(settings)
    slack = _StubChannel("slack", [ChannelDeliveryResult(outcome="sent")], min_severity="critical")
    zalo = _StubChannel(
        "zalo",
        [
            ChannelDeliveryResult(outcome="retryable_error", error_code="500"),
            ChannelDeliveryResult(outcome="retryable_error", error_code="500"),
        ],
        min_severity="info",
    )
    breaker = ChannelCircuitBreaker(failure_threshold=1, cooldown_seconds=60.0)
    limiter = ChannelRateLimiter({"slack": (10, 1.0), "zalo": (10, 1.0)})
    dispatcher = NotificationDispatcher(
        queue=queue,
        channels={"slack": slack, "zalo": zalo},
        rate_limiter=limiter,
        circuit_breaker=breaker,
        max_retries=1,
    )

    info_event = NotificationEvent(
        event_type="hitl_decision",
        severity="info",
        status="event",
        title="Decision",
        summary="Approved",
    )
    await queue.enqueue(info_event)
    await dispatcher.run_once(block_ms=20)
    # Slack skipped due to min_severity=critical; Zalo failed and opened breaker.
    assert slack.sent_events == []
    assert len(zalo.sent_events) == 1
    assert breaker.snapshot("zalo")["state"] == "open"

    # Next attempt hits circuit_open branch and moves Zalo straight to DLQ (max_retries=1).
    queue._local_retry = [(0.0, env) for _, env in queue._local_retry]
    await dispatcher.run_once(block_ms=20)
    assert len(await queue.list_dlq()) == 1

    # Lifecycle start/stop must exit cleanly.
    await dispatcher.start()
    await dispatcher.start()
    await dispatcher.stop(timeout=2.0)
