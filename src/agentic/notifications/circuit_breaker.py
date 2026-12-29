"""Per-channel circuit breaker isolating unhealthy webhook providers."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from src.agentic.observability.metrics import NOTIFICATION_CHANNEL_CIRCUIT_OPEN


@dataclass
class _BreakerState:
    consecutive_failures: int = 0
    open_until: float = 0.0
    half_open_in_flight: bool = False


class ChannelCircuitBreaker:
    """Independent circuit breaker per notification channel."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(1.0, cooldown_seconds)
        self._lock = threading.Lock()
        self._states: dict[str, _BreakerState] = {}

    def _state(self, channel: str) -> _BreakerState:
        state = self._states.get(channel)
        if state is None:
            state = _BreakerState()
            self._states[channel] = state
        return state

    def allow(self, channel: str) -> bool:
        """Return True if a call (or single half-open probe) is allowed."""
        now = time.monotonic()
        with self._lock:
            st = self._state(channel)
            if st.open_until <= 0.0:
                return True
            if now < st.open_until:
                return False
            if st.half_open_in_flight:
                return False
            st.half_open_in_flight = True
            return True

    def record_success(self, channel: str) -> None:
        with self._lock:
            st = self._state(channel)
            st.consecutive_failures = 0
            st.open_until = 0.0
            st.half_open_in_flight = False
        NOTIFICATION_CHANNEL_CIRCUIT_OPEN.labels(channel=channel).set(0)

    def record_failure(self, channel: str) -> bool:
        """Record a failure; return True if the breaker transitioned to OPEN."""
        opened = False
        now = time.monotonic()
        with self._lock:
            st = self._state(channel)
            was_open = st.open_until > 0.0
            st.consecutive_failures += 1
            if was_open or st.consecutive_failures >= self._failure_threshold:
                st.open_until = now + self._cooldown_seconds
                st.half_open_in_flight = False
                opened = True
        if opened:
            NOTIFICATION_CHANNEL_CIRCUIT_OPEN.labels(channel=channel).set(1)
        return opened

    def snapshot(self, channel: str) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            st = self._state(channel)
            if st.open_until > now:
                mode = "open"
                remaining = round(st.open_until - now, 2)
            elif st.open_until > 0.0:
                mode = "half_open"
                remaining = 0.0
            else:
                mode = "closed"
                remaining = 0.0
            return {
                "state": mode,
                "consecutive_failures": st.consecutive_failures,
                "cooldown_remaining_seconds": remaining,
            }
