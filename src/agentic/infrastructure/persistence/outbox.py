"""Transactional outbox repository guaranteeing atomic decision + audit + job publish."""

from __future__ import annotations

import json
import uuid
from typing import Any

from src.agentic.infrastructure.persistence.postgres import PostgresManager
from src.agentic.ports.storage import OutboxEvent


class PostgresOutboxRepository:
    """Stores pending events committed atomically with business state."""

    def __init__(self, manager: PostgresManager) -> None:
        self._pg = manager

    async def enqueue(
        self,
        topic: str,
        payload: dict[str, object],
        *,
        conn: Any | None = None,
    ) -> str:
        event_id = uuid.uuid4().hex
        tenant_id = str(payload.get("tenant_id", ""))
        owner_id = str(payload.get("owner_id", ""))
        sql = """
            INSERT INTO outbox_events (event_id, topic, tenant_id, owner_id, payload, status)
            VALUES (%s, %s, %s, %s, %s::jsonb, 'pending')
        """
        params = (event_id, topic, tenant_id, owner_id, json.dumps(payload, ensure_ascii=False))
        if conn is not None:
            await conn.execute(sql, params)
            return event_id
        async with self._pg.pool.connection() as managed_conn:
            await managed_conn.execute(sql, params)
        return event_id

    async def fetch_pending(self, *, limit: int = 50) -> list[OutboxEvent]:
        """Atomically claim pending rows inside an explicit transaction using SKIP LOCKED."""
        async with self._pg.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """
                WITH claimed AS (
                    SELECT event_id
                    FROM outbox_events
                    WHERE status = 'pending'
                    ORDER BY created_at ASC
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE outbox_events AS o
                SET status = 'processing', attempts = o.attempts + 1
                FROM claimed
                WHERE o.event_id = claimed.event_id
                RETURNING o.event_id, o.topic, o.payload, o.attempts
                """,
                (max(1, limit),),
            )
            rows = await cur.fetchall()
        return [
            OutboxEvent(
                event_id=str(r["event_id"]),
                topic=str(r["topic"]),
                payload=dict(r["payload"] or {}),
                attempts=int(r["attempts"]),
            )
            for r in rows
        ]

    async def mark_published(self, event_id: str) -> None:
        async with self._pg.pool.connection() as conn:
            await conn.execute(
                "UPDATE outbox_events SET status = 'published', published_at = NOW() WHERE event_id = %s",
                (event_id,),
            )

    async def mark_failed(self, event_id: str, error: str, *, max_attempts: int = 5) -> None:
        async with self._pg.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE outbox_events
                SET status = CASE WHEN attempts >= %s THEN 'dead_letter' ELSE 'pending' END,
                    last_error = %s
                WHERE event_id = %s
                """,
                (max(1, max_attempts), error[:512], event_id),
            )

    async def purge_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        async with self._pg.pool.connection() as conn:
            if dry_run:
                cur = await conn.execute(
                    "SELECT COUNT(*) AS cnt FROM outbox_events WHERE tenant_id = %s AND owner_id = %s",
                    (tenant_id, owner_id),
                )
                row = await cur.fetchone()
                return int(row["cnt"]) if row else 0
            cur = await conn.execute(
                "DELETE FROM outbox_events WHERE tenant_id = %s AND owner_id = %s",
                (tenant_id, owner_id),
            )
            return int(cur.rowcount or 0)


class InMemoryOutboxRepository:
    """Hermetic unit-test/local-dev outbox."""

    def __init__(self) -> None:
        self._events: dict[str, tuple[OutboxEvent, str]] = {}

    async def enqueue(
        self,
        topic: str,
        payload: dict[str, object],
        *,
        conn: Any | None = None,
    ) -> str:
        del conn
        eid = uuid.uuid4().hex
        self._events[eid] = (OutboxEvent(event_id=eid, topic=topic, payload=dict(payload)), "pending")
        return eid

    async def fetch_pending(self, *, limit: int = 50) -> list[OutboxEvent]:
        claimed: list[OutboxEvent] = []
        for eid, (ev, status) in list(self._events.items()):
            if status != "pending":
                continue
            updated = OutboxEvent(ev.event_id, ev.topic, ev.payload, ev.attempts + 1)
            self._events[eid] = (updated, "processing")
            claimed.append(updated)
            if len(claimed) >= max(1, limit):
                break
        return claimed

    async def mark_published(self, event_id: str) -> None:
        if event_id in self._events:
            ev, _ = self._events[event_id]
            self._events[event_id] = (ev, "published")

    async def mark_failed(self, event_id: str, error: str, *, max_attempts: int = 5) -> None:
        del error
        if event_id in self._events:
            ev, _ = self._events[event_id]
            next_status = "dead_letter" if ev.attempts >= max(1, max_attempts) else "pending"
            self._events[event_id] = (ev, next_status)

    async def purge_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        keys = [
            k
            for k, (ev, _) in self._events.items()
            if str(ev.payload.get("tenant_id", "")) == tenant_id
            and str(ev.payload.get("owner_id", "")) == owner_id
        ]
        if not dry_run:
            for k in keys:
                self._events.pop(k, None)
        return len(keys)
