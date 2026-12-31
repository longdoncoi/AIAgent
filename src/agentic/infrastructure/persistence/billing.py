"""Async batched Postgres billing ledger for FinOps chargeback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from decimal import Decimal

from src.agentic.infrastructure.observability.metrics import OBSERVABILITY_ERRORS_TOTAL
from src.agentic.infrastructure.persistence.postgres import PostgresManager
from src.agentic.ports.storage import BillingRecord

logger = logging.getLogger(__name__)

_INSERT_SQL = """
INSERT INTO agent_billing_ledger (
    client_id, department, environment, model_alias,
    prompt_tokens, completion_tokens, total_cost_usd, cost_source
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


class PostgresBillingLedger:
    """Async buffered batch writer (zero background thread / atexit global state)."""

    def __init__(
        self,
        manager: PostgresManager,
        *,
        batch_size: int = 200,
        flush_interval_seconds: float = 5.0,
        max_buffer: int = 10_000,
    ) -> None:
        self._pg = manager
        self._batch_size = max(1, batch_size)
        self._flush_interval = max(0.5, flush_interval_seconds)
        self._max_buffer = max(100, max_buffer)
        self._pending: list[tuple[object, ...]] = []
        self._lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._flush_interval)
                break
            except TimeoutError:
                await self.flush()

    async def record(self, item: BillingRecord) -> None:
        row: tuple[object, ...] = (
            item.tenant_id[:128] or "unattributed",
            item.department[:128] or "unknown",
            item.environment[:32] or "development",
            item.model_alias[:64] or "unknown",
            int(item.prompt_tokens),
            int(item.completion_tokens),
            Decimal(f"{max(0.0, item.total_cost_usd):.8f}"),
            item.cost_source if item.cost_source in {"provider", "tariff", "estimate"} else "estimate",
        )
        should_flush = False
        async with self._lock:
            self._pending.append(row)
            if len(self._pending) > self._max_buffer:
                dropped = len(self._pending) - self._max_buffer
                del self._pending[:dropped]
                OBSERVABILITY_ERRORS_TOTAL.labels(component="billing_overflow").inc()
            should_flush = len(self._pending) >= self._batch_size
        if should_flush:
            await self.flush()

    async def flush(self) -> int:
        async with self._lock:
            if not self._pending:
                return 0
            rows = list(self._pending)
            self._pending.clear()
        try:
            async with self._pg.pool.connection() as conn, conn.cursor() as cur:
                await cur.executemany(_INSERT_SQL, rows)
            return len(rows)
        except Exception as exc:
            OBSERVABILITY_ERRORS_TOTAL.labels(component="billing_ledger").inc()
            logger.warning("Billing ledger flush failed (%s rows): %s", len(rows), exc)
            async with self._lock:
                combined = rows + self._pending
                if len(combined) > self._max_buffer:
                    combined = combined[-self._max_buffer :]
                self._pending = combined
            return 0

    async def aclose(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        await self.flush()


class InMemoryBillingLedger:
    """Dev/unit-test billing buffer."""

    def __init__(self) -> None:
        self.records: list[BillingRecord] = []

    async def record(self, item: BillingRecord) -> None:
        self.records.append(item)

    async def flush(self) -> int:
        return len(self.records)

    async def aclose(self) -> None:
        return None
