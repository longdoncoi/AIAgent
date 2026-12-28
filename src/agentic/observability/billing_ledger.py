"""Durable Postgres-backed billing usage ledger for chargeback.

Rows are written through the shared ``psycopg_pool`` connection pool into the
``agent_billing_ledger`` table created by Alembic migration
``006_billing_ledger``. The application role never executes DDL at runtime;
schema management belongs to the dedicated migration role.

Writes are buffered in-process and flushed in batches by a background thread
(also flushed on process exit) so an LLM completion never blocks on Postgres.
``local`` (or ``auto`` outside Postgres-backed strict environments) keeps a
bounded in-memory buffer that is explicitly NOT durable and exists only for
development and tests.

Every row carries ``cost_source``: ``provider`` (cost reported by LiteLLM) and
``tariff`` (operator tariff table) rows are billing-grade; ``estimate`` rows
come from the indicative gateway price map and must never drive chargeback.
"""

from __future__ import annotations

import atexit
import logging
import threading
from datetime import UTC, datetime
from decimal import Decimal

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.providers import get_registered_postgres_pool
from src.agentic.observability.metrics import OBSERVABILITY_ERRORS_TOTAL

logger = logging.getLogger(__name__)

_LOCAL_LEDGER_LOCK = threading.Lock()
_LOCAL_LEDGER: list[dict[str, object]] = []
_MAX_LOCAL_LEDGER = 10000

_BATCH_LOCK = threading.Lock()
_FLUSH_THREAD_LOCK = threading.Lock()
_FLUSH_WAKE = threading.Event()
_FLUSH_THREAD: threading.Thread | None = None
_PENDING_ROWS: list[tuple[object, ...]] = []
_MAX_PENDING_ROWS = 10000
_DATABASE_ROLES = frozenset({"all", "api", "worker", "maintenance"})

_INSERT_SQL = (
    "INSERT INTO agent_billing_ledger ("
    "recorded_at, client_id, department, environment, model_alias, "
    "prompt_tokens, completion_tokens, total_cost_usd, cost_source"
    ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


def _is_postgres_backend() -> bool:
    settings = get_settings()
    backend = settings.billing_ledger_backend
    if backend == "local":
        if is_strict_env(settings):
            logger.error(
                "billing_ledger_backend='local' is forbidden in strict environments; "
                "routing billing events to Postgres instead of dropping them."
            )
            return True
        return False
    if backend == "postgres":
        return True
    service_role = settings.service_role
    if service_role not in _DATABASE_ROLES and get_registered_postgres_pool() is None:
        # Sub-agent and MCP workloads have no Postgres credentials or egress
        # under least privilege; authoritative spend is recorded centrally by
        # LiteLLM Proxy from spend_logs_metadata.
        return False
    return settings.use_postgres_checkpoint or is_strict_env(settings)


def _batch_size() -> int:
    return max(1, int(getattr(get_settings(), "billing_ledger_batch_size", 200)))


def _flush_interval() -> float:
    return max(
        0.1, float(getattr(get_settings(), "billing_ledger_flush_interval_seconds", 5.0))
    )


def _record_ledger_failure(reason: str) -> None:
    try:
        OBSERVABILITY_ERRORS_TOTAL.labels(component="billing_ledger").inc()
    except (AttributeError, TypeError, ValueError):  # pragma: no cover - metrics must never break billing
        logger.debug("Could not record billing ledger failure metric", exc_info=True)
    if is_strict_env(get_settings()):
        logger.error("Billing ledger failure (%s): events are not durable.", reason)
    else:
        logger.warning("Billing ledger failure (%s): events are not durable.", reason)


def _append_local_event(event: dict[str, object]) -> None:
    with _LOCAL_LEDGER_LOCK:
        if len(_LOCAL_LEDGER) >= _MAX_LOCAL_LEDGER:
            del _LOCAL_LEDGER[: _MAX_LOCAL_LEDGER // 4]
        _LOCAL_LEDGER.append(event)


def _ensure_flusher() -> None:
    global _FLUSH_THREAD
    with _FLUSH_THREAD_LOCK:
        if _FLUSH_THREAD is not None and _FLUSH_THREAD.is_alive():
            return
        _FLUSH_THREAD = threading.Thread(
            target=_flusher_loop, name="billing-ledger-flush", daemon=True
        )
        _FLUSH_THREAD.start()


def _flusher_loop() -> None:
    while True:
        _FLUSH_WAKE.wait(timeout=_flush_interval())
        _FLUSH_WAKE.clear()
        # Stop superseded flusher threads (state resets in tests).
        if _FLUSH_THREAD is not threading.current_thread():
            return
        try:
            flush_billing_ledger()
        except (OSError, RuntimeError, TypeError, ValueError):  # pragma: no cover - keep daemon alive
            logger.warning("Billing ledger flush iteration failed.", exc_info=True)


def _enqueue_row(row: tuple[object, ...]) -> None:
    dropped = 0
    with _BATCH_LOCK:
        _PENDING_ROWS.append(row)
        if len(_PENDING_ROWS) > _MAX_PENDING_ROWS:
            dropped = len(_PENDING_ROWS) - _MAX_PENDING_ROWS
            del _PENDING_ROWS[:dropped]
        should_wake = len(_PENDING_ROWS) >= _batch_size()
    if dropped:
        _record_ledger_failure(f"buffer overflow, dropped {dropped} oldest events")
    _ensure_flusher()
    if should_wake:
        _FLUSH_WAKE.set()


def _write_rows(rows: list[tuple[object, ...]]) -> None:
    pool = get_registered_postgres_pool()
    if pool is not None:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(_INSERT_SQL, rows)
            conn.commit()
        return
    import psycopg

    with psycopg.connect(
        get_settings().postgres_uri,
        connect_timeout=2,
        prepare_threshold=None,
    ) as conn:
        with conn.cursor() as cur:
            cur.executemany(_INSERT_SQL, rows)
        conn.commit()


def flush_billing_ledger() -> int:
    """Flush queued ledger rows to Postgres; returns how many rows were written.

    Failed batches are re-queued (oldest dropped beyond the bounded buffer) so a
    transient database outage does not silently lose billable events.
    """
    with _BATCH_LOCK:
        if not _PENDING_ROWS:
            return 0
        rows = list(_PENDING_ROWS)
        _PENDING_ROWS.clear()
    try:
        _write_rows(rows)
    except Exception as exc:
        _record_ledger_failure(f"batch write of {len(rows)} rows failed: {type(exc).__name__}")
        with _BATCH_LOCK:
            combined = rows + _PENDING_ROWS
            overflow = len(combined) - _MAX_PENDING_ROWS
            if overflow > 0:
                combined = combined[overflow:]
                logger.error(
                    "Billing ledger retry buffer full; dropped %s oldest events.", overflow
                )
            _PENDING_ROWS[:] = combined
        return 0
    return len(rows)


def _flush_on_exit() -> None:
    try:
        flush_billing_ledger()
    except (OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Billing ledger exit flush failed.", exc_info=True)


atexit.register(_flush_on_exit)


def record_billing_usage(
    *,
    client_id: str,
    department: str,
    environment: str,
    model_alias: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_cost_usd: float,
    cost_source: str = "estimate",
) -> None:
    """Queue one billable LLM usage event for the durable Postgres ledger.

    ``cost_source`` is ``provider`` or ``tariff`` for billing-grade cost and
    ``estimate`` for indicative gateway pricing. Outside a Postgres-backed
    environment the event is kept in a bounded in-process buffer (dev/test
    only) for diagnostics.
    """
    if total_cost_usd <= 0.0 and prompt_tokens <= 0 and completion_tokens <= 0:
        return
    recorded_at = datetime.now(UTC)
    norm_client = str(client_id).strip().lower()[:128] or "unattributed"
    norm_dept = str(department).strip().lower()[:128] or "unknown"
    norm_env = str(environment).strip().lower()[:32] or "development"
    norm_alias = str(model_alias).strip()[:64] or "unknown"
    norm_source = cost_source if cost_source in {"provider", "tariff", "estimate"} else "estimate"
    cost = max(0.0, float(total_cost_usd))

    if _is_postgres_backend():
        _enqueue_row(
            (
                recorded_at,
                norm_client,
                norm_dept,
                norm_env,
                norm_alias,
                int(prompt_tokens),
                int(completion_tokens),
                Decimal(f"{cost:.8f}"),
                norm_source,
            )
        )
        return

    _append_local_event(
        {
            "recorded_at": recorded_at.timestamp(),
            "client_id": norm_client,
            "department": norm_dept,
            "environment": norm_env,
            "model_alias": norm_alias,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_cost_usd": cost,
            "cost_source": norm_source,
        }
    )


def get_local_billing_ledger() -> list[dict[str, object]]:
    """Return a snapshot of buffered local billing events (for tests/diagnostics)."""
    with _LOCAL_LEDGER_LOCK:
        return list(_LOCAL_LEDGER)


def reset_billing_ledger_state() -> None:
    """Clear queued/buffered rows and stop the flusher (tests only)."""
    global _FLUSH_THREAD
    with _BATCH_LOCK:
        _PENDING_ROWS.clear()
    with _LOCAL_LEDGER_LOCK:
        _LOCAL_LEDGER.clear()
    with _FLUSH_THREAD_LOCK:
        _FLUSH_THREAD = None
    _FLUSH_WAKE.clear()


def _queued_billing_rows() -> list[tuple[object, ...]]:
    """Return a snapshot of rows waiting for the next Postgres flush (diagnostics)."""
    with _BATCH_LOCK:
        return list(_PENDING_ROWS)


__all__: list[str] = [
    "flush_billing_ledger",
    "get_local_billing_ledger",
    "record_billing_usage",
    "reset_billing_ledger_state",
]
