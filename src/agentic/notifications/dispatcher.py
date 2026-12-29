"""Async notification dispatcher with per-channel fan-out, retries, and DLQ."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Mapping
from contextlib import suppress

from src.agentic.notifications.channels.base import NotificationChannel
from src.agentic.notifications.circuit_breaker import ChannelCircuitBreaker
from src.agentic.notifications.models import (
    NotificationChannelName,
    QueuedNotificationEnvelope,
    severity_meets_threshold,
)
from src.agentic.notifications.queue import NotificationQueue
from src.agentic.notifications.rate_limit import ChannelRateLimiter
from src.agentic.observability.metrics import (
    NOTIFICATION_DELIVERIES_TOTAL,
    NOTIFICATION_DELIVERY_DURATION,
    NOTIFICATION_DLQ_DEPTH,
    NOTIFICATION_QUEUE_DEPTH,
    OBSERVABILITY_ERRORS_TOTAL,
)

logger = logging.getLogger(__name__)


def _compute_backoff(attempt: int, retry_after_seconds: float | None = None) -> float:
    base: float = min(60.0, 1.5 * float(2 ** max(0, attempt - 1)))
    jitter: float = random.uniform(0.0, min(1.0, base * 0.2))
    computed: float = base + jitter
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return min(300.0, max(computed, retry_after_seconds))
    return computed


class NotificationDispatcher:
    """Consumes queued envelopes and dispatches each pending channel independently."""

    def __init__(
        self,
        *,
        queue: NotificationQueue,
        channels: Mapping[NotificationChannelName, NotificationChannel],
        rate_limiter: ChannelRateLimiter,
        circuit_breaker: ChannelCircuitBreaker,
        max_retries: int = 5,
    ) -> None:
        self._queue = queue
        self._channels = dict(channels)
        self._rate_limiter = rate_limiter
        self._circuit_breaker = circuit_breaker
        self._max_retries = max(0, max_retries)
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_reclaim_ts = 0.0

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="notification-dispatcher")
        logger.info("NotificationDispatcher started (channels=%s).", sorted(self._channels))

    async def stop(self, *, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._task is None:
            return
        try:
            await asyncio.wait_for(self._task, timeout=timeout)
        except TimeoutError:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        self._task = None
        logger.info("NotificationDispatcher stopped.")

    async def process_envelope(self, envelope: QueuedNotificationEnvelope) -> None:
        """Fan out one envelope across its pending channels with independent retry/DLQ."""
        retry_channels: list[NotificationChannelName] = []
        dlq_channels: list[NotificationChannelName] = []
        attempts = dict(envelope.attempts_by_channel)
        errors = dict(envelope.last_error_by_channel)
        max_retry_delay = 0.0
        event = envelope.event

        for channel_name in envelope.pending_channels:
            channel = self._channels.get(channel_name)
            if channel is None:
                continue
            if not severity_meets_threshold(event.severity, channel.min_severity):
                NOTIFICATION_DELIVERIES_TOTAL.labels(
                    channel=channel_name,
                    status="skipped_severity",
                    event_type=event.event_type,
                ).inc()
                continue
            if not self._circuit_breaker.allow(channel_name):
                NOTIFICATION_DELIVERIES_TOTAL.labels(
                    channel=channel_name,
                    status="circuit_open",
                    event_type=event.event_type,
                ).inc()
                attempt = attempts.get(channel_name, 0) + 1
                attempts[channel_name] = attempt
                errors[channel_name] = "circuit_open"
                if attempt <= self._max_retries:
                    retry_channels.append(channel_name)
                    max_retry_delay = max(max_retry_delay, _compute_backoff(attempt, 15.0))
                else:
                    dlq_channels.append(channel_name)
                continue

            allowed, wait_seconds = await self._rate_limiter.acquire(channel_name)
            if not allowed:
                retry_channels.append(channel_name)
                max_retry_delay = max(max_retry_delay, wait_seconds)
                continue

            started = time.perf_counter()
            result = await channel.send(event)
            elapsed = time.perf_counter() - started
            metric_status = "sent" if result.outcome == "sent" else "failed"
            NOTIFICATION_DELIVERY_DURATION.labels(
                channel=channel_name,
                status=metric_status,
            ).observe(elapsed)

            if result.outcome == "sent":
                self._circuit_breaker.record_success(channel_name)
                NOTIFICATION_DELIVERIES_TOTAL.labels(
                    channel=channel_name,
                    status="sent",
                    event_type=event.event_type,
                ).inc()
                continue

            if result.outcome == "retryable_error":
                opened = self._circuit_breaker.record_failure(channel_name)
                if opened:
                    logger.warning("Notification circuit breaker OPEN for channel=%s", channel_name)
                attempt = attempts.get(channel_name, 0) + 1
                attempts[channel_name] = attempt
                errors[channel_name] = result.error_message or result.error_code or "retryable_error"
                if attempt <= self._max_retries:
                    NOTIFICATION_DELIVERIES_TOTAL.labels(
                        channel=channel_name,
                        status="retried",
                        event_type=event.event_type,
                    ).inc()
                    retry_channels.append(channel_name)
                    max_retry_delay = max(
                        max_retry_delay,
                        _compute_backoff(attempt, result.retry_after_seconds),
                    )
                else:
                    dlq_channels.append(channel_name)
            else:
                errors[channel_name] = result.error_message or result.error_code or "permanent_error"
                NOTIFICATION_DELIVERIES_TOTAL.labels(
                    channel=channel_name,
                    status="failed",
                    event_type=event.event_type,
                ).inc()
                dlq_channels.append(channel_name)

        if retry_channels:
            retry_env = envelope.model_copy(
                update={
                    "pending_channels": retry_channels,
                    "attempts_by_channel": attempts,
                    "last_error_by_channel": errors,
                }
            )
            await self._queue.schedule_retry(retry_env, delay_seconds=max_retry_delay or 1.5)

        if dlq_channels:
            dlq_env = envelope.model_copy(
                update={
                    "pending_channels": dlq_channels,
                    "attempts_by_channel": attempts,
                    "last_error_by_channel": errors,
                }
            )
            await self._queue.push_dlq(dlq_env, failed_channels=dlq_channels, errors=errors)
            for channel_name in dlq_channels:
                NOTIFICATION_DELIVERIES_TOTAL.labels(
                    channel=channel_name,
                    status="dlq",
                    event_type=event.event_type,
                ).inc()
            OBSERVABILITY_ERRORS_TOTAL.labels(component="notifications").inc()
            logger.error(
                "Notification moved to DLQ event_id=%s type=%s channels=%s errors=%s",
                event.event_id,
                event.event_type,
                dlq_channels,
                {k: errors.get(k, "") for k in dlq_channels},
            )

    async def run_once(self, *, count: int = 10, block_ms: int = 500) -> int:
        """Promote due retries, reclaim stale messages periodically, and process one batch."""
        await self._queue.promote_due_retries(batch_size=count * 2)
        entries = await self._queue.read_batch(count=count, block_ms=block_ms)
        now = time.monotonic()
        if not entries and now - self._last_reclaim_ts >= 15.0:
            self._last_reclaim_ts = now
            entries = await self._queue.claim_stale(min_idle_ms=30_000, count=count)
        for entry_id, envelope in entries:
            await self.process_envelope(envelope)
            await self._queue.ack(entry_id)
        with suppress(Exception):
            q_depth, dlq_depth = await self._queue.depths()
            NOTIFICATION_QUEUE_DEPTH.set(q_depth)
            NOTIFICATION_DLQ_DEPTH.set(dlq_depth)
        return len(entries)

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_once(count=10, block_ms=1000)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                OBSERVABILITY_ERRORS_TOTAL.labels(component="notifications").inc()
                logger.warning("NotificationDispatcher loop error: %s", exc)
                await asyncio.sleep(1.0)
