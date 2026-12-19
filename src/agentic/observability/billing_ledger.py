"""Durable Postgres-backed billing usage ledger for chargeback."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from src.agentic.core.config import get_settings

logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_INITIALIZED_URLS: set[str] = set()
_LOCAL_LEDGER_LOCK = threading.Lock()
_LOCAL_LEDGER: list[dict[str, object]] = []
_MAX_LOCAL_LEDGER = 10000


def _ensure_ledger_table(conn: Any, db_url: str) -> None:
    if db_url in _INITIALIZED_URLS:
        return
    with _INIT_LOCK:
        if db_url in _INITIALIZED_URLS:
            return
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_billing_ledger (
                    id BIGSERIAL PRIMARY KEY,
                    recorded_at DOUBLE PRECISION NOT NULL,
                    client_id TEXT NOT NULL,
                    department TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    model_alias TEXT NOT NULL,
                    prompt_tokens BIGINT NOT NULL,
                    completion_tokens BIGINT NOT NULL,
                    total_cost_usd DOUBLE PRECISION NOT NULL
                )
                """
            )
        conn.commit()
        _INITIALIZED_URLS.add(db_url)


def record_billing_usage(
    *,
    client_id: str,
    department: str,
    environment: str,
    model_alias: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_cost_usd: float,
) -> None:
    """Persist one billable LLM usage event to Postgres ledger (or local buffer in dev/test)."""
    if total_cost_usd <= 0.0 and prompt_tokens <= 0 and completion_tokens <= 0:
        return
    now = time.time()
    norm_client = str(client_id).strip().lower()[:128] or "unattributed"
    norm_dept = str(department).strip().lower()[:128] or "unknown"
    norm_env = str(environment).strip().lower()[:32] or "development"
    norm_alias = str(model_alias).strip()[:64] or "unknown"

    settings = get_settings()
    db_url = getattr(settings, "database_url", None)
    if db_url:
        try:
            import psycopg
        except ImportError as exc:
            logger.debug("Billing ledger Postgres driver unavailable; buffering locally: %s", exc)
        else:
            try:
                with psycopg.connect(db_url, connect_timeout=2) as conn:
                    _ensure_ledger_table(conn, db_url)
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO agent_billing_ledger (
                                recorded_at, client_id, department, environment,
                                model_alias, prompt_tokens, completion_tokens, total_cost_usd
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                now,
                                norm_client,
                                norm_dept,
                                norm_env,
                                norm_alias,
                                int(prompt_tokens),
                                int(completion_tokens),
                                float(total_cost_usd),
                            ),
                        )
                    conn.commit()
                return
            except (OSError, RuntimeError, ValueError, psycopg.Error) as exc:
                logger.debug("Billing ledger Postgres write failed; buffering locally: %s", exc)

    with _LOCAL_LEDGER_LOCK:
        if len(_LOCAL_LEDGER) >= _MAX_LOCAL_LEDGER:
            del _LOCAL_LEDGER[: _MAX_LOCAL_LEDGER // 4]
        _LOCAL_LEDGER.append(
            {
                "recorded_at": now,
                "client_id": norm_client,
                "department": norm_dept,
                "environment": norm_env,
                "model_alias": norm_alias,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_cost_usd": float(total_cost_usd),
            }
        )


def get_local_billing_ledger() -> list[dict[str, object]]:
    """Return a snapshot of buffered local billing events (for tests/diagnostics)."""
    with _LOCAL_LEDGER_LOCK:
        return list(_LOCAL_LEDGER)
