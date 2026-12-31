"""Unified resilience primitives: single CircuitBreaker and jittered async retry."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass
class _BreakerSlot:
    consecutive_failures: int = 0
    trip_count: int = 0
    open_until: float = 0.0
    half_open_in_flight: bool = False
    probe_deadline: float = 0.0


class CircuitBreaker:
    """Thread-safe keyed circuit breaker with exponential cooldown and single probe.

    Replaces four separate ad-hoc breakers (LLM gateway, notifications, semantic
    guardrail judge, and retry helpers).
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        max_cooldown_seconds: float = 300.0,
        on_state_change: Callable[[str, bool], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(1.0, cooldown_seconds)
        self._max_cooldown_seconds = max(self._cooldown_seconds, max_cooldown_seconds)
        self._on_state_change = on_state_change
        self._clock = clock
        self._lock = threading.Lock()
        self._slots: dict[str, _BreakerSlot] = {}

    def _slot(self, key: str) -> _BreakerSlot:
        slot = self._slots.get(key)
        if slot is None:
            slot = _BreakerSlot()
            self._slots[key] = slot
        return slot

    def allow(self, key: str) -> bool:
        """Return True when a call (or a single half-open probe) is permitted."""
        now = self._clock()
        with self._lock:
            slot = self._slot(key)
            if slot.open_until <= 0.0:
                return True
            if now < slot.open_until:
                return False
            if slot.half_open_in_flight and now < slot.probe_deadline:
                return False
            slot.half_open_in_flight = True
            slot.probe_deadline = now + self._cooldown_seconds
            return True

    def record_success(self, key: str) -> None:
        was_open = False
        with self._lock:
            slot = self._slot(key)
            was_open = slot.open_until > 0.0
            slot.consecutive_failures = 0
            slot.trip_count = 0
            slot.open_until = 0.0
            slot.half_open_in_flight = False
            slot.probe_deadline = 0.0
        if was_open and self._on_state_change is not None:
            self._on_state_change(key, False)

    def record_failure(self, key: str) -> bool:
        """Record a failure; return True if the breaker transitioned/remained OPEN."""
        now = self._clock()
        opened = False
        with self._lock:
            slot = self._slot(key)
            was_half_open = slot.half_open_in_flight
            slot.half_open_in_flight = False
            slot.probe_deadline = 0.0
            slot.consecutive_failures += 1
            if was_half_open or slot.consecutive_failures >= self._failure_threshold:
                slot.trip_count = min(slot.trip_count + 1, 10)
                backoff = min(
                    self._cooldown_seconds * (1.5 ** (slot.trip_count - 1)),
                    self._max_cooldown_seconds,
                )
                slot.open_until = now + backoff
                opened = True
        if opened and self._on_state_change is not None:
            self._on_state_change(key, True)
        return opened

    def state(self, key: str) -> str:
        now = self._clock()
        with self._lock:
            slot = self._slot(key)
            if slot.open_until <= 0.0:
                return "closed"
            if now < slot.open_until:
                return "open"
            return "half_open"


async def retry_async[T](
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.25,
    max_delay_seconds: float = 4.0,
    retryable: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError, OSError),
) -> T:
    """Execute an async callable with bounded exponential backoff and full jitter."""
    attempts = max(1, max_attempts)
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except retryable as exc:
            last_error = exc
            if attempt >= attempts:
                raise
            cap = min(max_delay_seconds, base_delay_seconds * (2 ** (attempt - 1)))
            await asyncio.sleep(random.uniform(0.0, cap))
    assert last_error is not None  # pragma: no cover
    raise last_error
