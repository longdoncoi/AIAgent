"""Per-request unified retry budget to prevent cross-layer retry amplification."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class RetryBudget:
    """Thread-safe shared retry counter across LLM, A2A, Temporal, and Reflector."""

    def __init__(self, max_retries: int = 6) -> None:
        self.max_retries = max(0, int(max_retries))
        self._used = 0
        self._by_layer: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_retries - self._used)

    def try_consume(self, layer: str = "default") -> bool:
        """Attempt to consume one retry from the shared budget."""
        with self._lock:
            if self._used >= self.max_retries:
                return False
            self._used += 1
            self._by_layer[layer] = self._by_layer.get(layer, 0) + 1
            return True

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._by_layer)


_RETRY_BUDGET_VAR: ContextVar[RetryBudget | None] = ContextVar(
    "agentic_retry_budget", default=None
)


def get_retry_budget() -> RetryBudget | None:
    """Return the active per-request RetryBudget, or None outside a scope."""
    return _RETRY_BUDGET_VAR.get()


def try_consume_retry(layer: str = "default") -> bool:
    """Consume one retry if a budget is active; returns True when no budget is bound."""
    budget = _RETRY_BUDGET_VAR.get()
    if budget is None:
        return True
    return budget.try_consume(layer)


@contextmanager
def retry_budget_scope(max_retries: int = 6) -> Iterator[RetryBudget]:
    """Bind a fresh RetryBudget for the current async/sync execution context."""
    budget = RetryBudget(max_retries=max_retries)
    token = _RETRY_BUDGET_VAR.set(budget)
    try:
        yield budget
    finally:
        _RETRY_BUDGET_VAR.reset(token)
