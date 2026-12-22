"""Circuit breaker tracking LLM model endpoint health and failover."""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class ModelCircuitBreaker:
    """Circuit Breaker tracking model endpoint health and failing over to CPU / backup endpoints."""

    def __init__(self, failure_threshold: int = 3, recovery_time_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_time_seconds = recovery_time_seconds
        self.failures: dict[str, int] = {}
        self.last_failure_time: dict[str, float] = {}
        self.state: dict[str, str] = {}  # CLOSED, OPEN, HALF_OPEN
        self.trip_count: dict[str, int] = {}
        # Only one request may probe a recovered primary at a time.
        self.probe_in_flight: dict[str, bool] = {}
        self.probe_deadline: dict[str, float] = {}
        self._lock = threading.Lock()

    def record_success(self, alias: str) -> None:
        with self._lock:
            self.failures[alias] = 0
            self.trip_count[alias] = 0
            self.state[alias] = "CLOSED"
            self.probe_in_flight[alias] = False
            self.probe_deadline.pop(alias, None)

    def record_failure(self, alias: str) -> None:
        with self._lock:
            previous_state = self.state.get(alias, "CLOSED")
            self.probe_in_flight[alias] = False
            self.probe_deadline.pop(alias, None)
            self.failures[alias] = self.failures.get(alias, 0) + 1
            self.last_failure_time[alias] = time.time()
            if previous_state == "HALF_OPEN" or self.failures[alias] >= self.failure_threshold:
                self.state[alias] = "OPEN"
                self.trip_count[alias] = self.trip_count.get(alias, 0) + 1
                logger.warning(
                    f"Circuit Breaker tripped to OPEN for model alias '{alias}' "
                    f"(consecutive trips: {self.trip_count[alias]})"
                )

    def current_state(self, alias: str) -> str:
        with self._lock:
            return self.state.get(alias, "CLOSED")

    def should_fallback(self, alias: str) -> bool:
        with self._lock:
            st = self.state.get(alias, "CLOSED")
            if st == "CLOSED":
                return False
            if st == "OPEN":
                now = time.time()
                trips = min(self.trip_count.get(alias, 1), 5)
                effective_recovery = self.recovery_time_seconds * (1.2 ** (trips - 1))
                if now - self.last_failure_time.get(alias, 0) > effective_recovery:
                    self.state[alias] = "HALF_OPEN"
                    self.probe_in_flight[alias] = True
                    self.probe_deadline[alias] = now + self.recovery_time_seconds
                    return False
                return True
            # HALF_OPEN: allow exactly one primary probe; concurrent callers
            # continue to use the fallback until the probe resolves.
            if self.probe_in_flight.get(alias) and time.time() >= self.probe_deadline.get(alias, 0.0):
                logger.warning("Releasing stale circuit-breaker probe for alias '%s'.", alias)
                self.probe_in_flight[alias] = False
                self.probe_deadline.pop(alias, None)
            if not self.probe_in_flight.get(alias):
                self.probe_in_flight[alias] = True
                self.probe_deadline[alias] = time.time() + self.recovery_time_seconds
                return False
            return True
