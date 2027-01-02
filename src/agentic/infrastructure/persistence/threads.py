"""Durable thread ownership repository (Postgres primary + in-memory dev adapter)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from src.agentic.domain.errors import AuthorizationError
from src.agentic.infrastructure.persistence.postgres import PostgresManager
from src.agentic.ports.storage import ThreadRecord


def _checkpoint_key(tenant_id: str, owner_id: str, thread_id: str) -> str:
    digest = hashlib.sha256(f"{tenant_id}\x00{owner_id}\x00{thread_id}".encode()).hexdigest()
    return f"thread:{digest}"


class PostgresThreadRepository:
    """Single authoritative thread ownership store preventing cross-tenant/user access."""

    def __init__(self, manager: PostgresManager) -> None:
        self._pg = manager

    async def get_or_register(
        self, *, thread_id: str, tenant_id: str, owner_id: str
    ) -> ThreadRecord:
        cp_key = _checkpoint_key(tenant_id, owner_id, thread_id)
        async with self._pg.pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO threads (thread_id, tenant_id, owner_id, checkpoint_key)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (thread_id) DO NOTHING
                RETURNING thread_id, tenant_id, owner_id, checkpoint_key, created_at, updated_at
                """,
                (thread_id, tenant_id, owner_id, cp_key),
            )
            row = await cur.fetchone()
            if row is None:
                cur = await conn.execute(
                    "SELECT thread_id, tenant_id, owner_id, checkpoint_key, created_at, updated_at "
                    "FROM threads WHERE thread_id = %s",
                    (thread_id,),
                )
                row = await cur.fetchone()
        if row is None:
            raise RuntimeError(f"Failed to register or load thread '{thread_id}'")
        if row["tenant_id"] != tenant_id or row["owner_id"] != owner_id:
            raise AuthorizationError("Thread belongs to a different tenant or owner.")
        return ThreadRecord(**row)

    async def get(self, thread_id: str) -> ThreadRecord | None:
        async with self._pg.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT thread_id, tenant_id, owner_id, checkpoint_key, created_at, updated_at "
                "FROM threads WHERE thread_id = %s",
                (thread_id,),
            )
            row = await cur.fetchone()
        return ThreadRecord(**row) if row else None

    async def list_by_owner(self, *, tenant_id: str, owner_id: str) -> list[ThreadRecord]:
        async with self._pg.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT thread_id, tenant_id, owner_id, checkpoint_key, created_at, updated_at "
                "FROM threads WHERE tenant_id = %s AND owner_id = %s ORDER BY updated_at DESC",
                (tenant_id, owner_id),
            )
            rows = await cur.fetchall()
        return [ThreadRecord(**r) for r in rows]

    async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        async with self._pg.pool.connection() as conn:
            if dry_run:
                cur = await conn.execute(
                    "SELECT COUNT(*) AS cnt FROM threads WHERE tenant_id = %s AND owner_id = %s",
                    (tenant_id, owner_id),
                )
                row = await cur.fetchone()
                return int(row["cnt"]) if row else 0
            cur = await conn.execute(
                "DELETE FROM threads WHERE tenant_id = %s AND owner_id = %s",
                (tenant_id, owner_id),
            )
            return int(cur.rowcount or 0)


class InMemoryThreadRepository:
    """Hermetic unit-test/local-dev thread ownership registry."""

    def __init__(self) -> None:
        self._records: dict[str, ThreadRecord] = {}

    async def get_or_register(
        self, *, thread_id: str, tenant_id: str, owner_id: str
    ) -> ThreadRecord:
        existing = self._records.get(thread_id)
        if existing is not None:
            if existing.tenant_id != tenant_id or existing.owner_id != owner_id:
                raise AuthorizationError("Thread belongs to a different tenant or owner.")
            return existing
        now = datetime.now(UTC)
        rec = ThreadRecord(
            thread_id=thread_id,
            tenant_id=tenant_id,
            owner_id=owner_id,
            checkpoint_key=_checkpoint_key(tenant_id, owner_id, thread_id),
            created_at=now,
            updated_at=now,
        )
        self._records[thread_id] = rec
        return rec

    async def get(self, thread_id: str) -> ThreadRecord | None:
        return self._records.get(thread_id)

    async def list_by_owner(self, *, tenant_id: str, owner_id: str) -> list[ThreadRecord]:
        return [
            r for r in self._records.values() if r.tenant_id == tenant_id and r.owner_id == owner_id
        ]

    async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        matches = [
            tid
            for tid, r in self._records.items()
            if r.tenant_id == tenant_id and r.owner_id == owner_id
        ]
        if not dry_run:
            for tid in matches:
                self._records.pop(tid, None)
        return len(matches)
