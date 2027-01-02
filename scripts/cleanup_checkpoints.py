"""CLI script pruning idle Postgres checkpoints and expired LTM entries (AIAgent v2)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import load_settings
from src.agentic.infrastructure.observability.metrics import OBSERVABILITY_ERRORS_TOTAL


async def _prune_checkpoints(postgres: object, max_idle_seconds: int) -> int:
    from src.agentic.infrastructure.persistence.postgres import PostgresManager

    if not isinstance(postgres, PostgresManager):
        return 0
    cutoff = datetime.now(UTC) - timedelta(seconds=max(60, max_idle_seconds))
    total = 0
    async with postgres.pool.connection() as conn, conn.transaction():
        stale_cur = await conn.execute(
            """
            SELECT thread_id
            FROM checkpoints
            GROUP BY thread_id
            HAVING MAX(created_at) < %s
            """,
            (cutoff,),
        )
        rows = await stale_cur.fetchall()
        thread_ids = [str(r["thread_id"]) for r in rows]
        for tid in thread_ids:
            await conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (tid,))
            await conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (tid,))
            cur = await conn.execute("DELETE FROM checkpoints WHERE thread_id = %s", (tid,))
            total += int(cur.rowcount or 0)
    return total


async def _run(*, max_idle_seconds: int, ltm_days: int) -> dict[str, int]:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        ckpts_deleted = (
            await _prune_checkpoints(container.postgres, max_idle_seconds)
            if container.postgres is not None
            else 0
        )
        ltm_deleted = (
            await container.ltm.prune_older_than(ltm_days)
            if container.ltm is not None
            else 0
        )
        return {"checkpoints_deleted": ckpts_deleted, "ltm_deleted": ltm_deleted}
    except Exception:
        OBSERVABILITY_ERRORS_TOTAL.labels(component="checkpoint_retention").inc()
        raise
    finally:
        await container.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prune idle Postgres checkpoints and expired LTM records.")
    parser.add_argument(
        "--max-idle-seconds",
        type=int,
        default=30 * 86400,
        help="Delete checkpoint histories whose latest snapshot is older than this many seconds.",
    )
    parser.add_argument("--ltm-days", type=int, default=90)
    args = parser.parse_args(argv)
    result = asyncio.run(_run(max_idle_seconds=args.max_idle_seconds, ltm_days=args.ltm_days))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
