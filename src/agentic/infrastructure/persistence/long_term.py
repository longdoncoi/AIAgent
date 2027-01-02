"""Long-term memory adapters: Postgres (pg_trgm + FTS) and opt-in SQLite WAL."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

from src.agentic.domain.citations import lexical_terms
from src.agentic.domain.models import MemoryEntry
from src.agentic.infrastructure.persistence.postgres import PostgresManager

Category = Literal["semantic", "episodic", "procedural"]


class PostgresLongTermMemory:
    """Tenant- and owner-isolated durable LTM store using Postgres FTS + trigram."""

    def __init__(self, manager: PostgresManager) -> None:
        self._pg = manager

    async def save(self, entry: MemoryEntry) -> None:
        async with self._pg.pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO long_term_memories (id, tenant_id, owner_id, category, content, metadata, created_at)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, metadata = EXCLUDED.metadata
                """,
                (
                    entry.id,
                    entry.tenant_id,
                    entry.owner_id,
                    entry.category,
                    entry.content,
                    json.dumps(entry.metadata, ensure_ascii=False),
                    entry.created_at,
                ),
            )

    async def search(
        self,
        *,
        tenant_id: str,
        owner_id: str,
        query: str,
        category: str | None = None,
        limit: int = 5,
    ) -> list[MemoryEntry]:
        terms = lexical_terms(query)
        escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like_pattern = f"%{escaped}%"
        async with self._pg.pool.connection() as conn:
            if category:
                cur = await conn.execute(
                    """
                    SELECT id, tenant_id, owner_id, category, content, metadata, created_at
                    FROM long_term_memories
                    WHERE tenant_id = %s AND owner_id = %s AND category = %s
                      AND (content ILIKE %s ESCAPE '\\' OR to_tsvector('simple', content) @@ plainto_tsquery('simple', %s))
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    (tenant_id, owner_id, category, like_pattern, " ".join(terms) or query, max(1, limit)),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT id, tenant_id, owner_id, category, content, metadata, created_at
                    FROM long_term_memories
                    WHERE tenant_id = %s AND owner_id = %s
                      AND (content ILIKE %s ESCAPE '\\' OR to_tsvector('simple', content) @@ plainto_tsquery('simple', %s))
                    ORDER BY created_at DESC LIMIT %s
                    """,
                    (tenant_id, owner_id, like_pattern, " ".join(terms) or query, max(1, limit)),
                )
            rows = await cur.fetchall()
        return [
            MemoryEntry(
                id=str(r["id"]),
                tenant_id=str(r["tenant_id"]),
                owner_id=str(r["owner_id"]),
                category=cast(Category, r["category"]),
                content=str(r["content"]),
                metadata=dict(r["metadata"] or {}),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        async with self._pg.pool.connection() as conn:
            if dry_run:
                cur = await conn.execute(
                    "SELECT COUNT(*) AS cnt FROM long_term_memories WHERE tenant_id = %s AND owner_id = %s",
                    (tenant_id, owner_id),
                )
                row = await cur.fetchone()
                return int(row["cnt"]) if row else 0
            cur = await conn.execute(
                "DELETE FROM long_term_memories WHERE tenant_id = %s AND owner_id = %s",
                (tenant_id, owner_id),
            )
            return int(cur.rowcount or 0)

    async def prune_older_than(self, days: int) -> int:
        cutoff = datetime.now(UTC) - timedelta(days=max(1, days))
        async with self._pg.pool.connection() as conn:
            cur = await conn.execute("DELETE FROM long_term_memories WHERE created_at < %s", (cutoff,))
            return int(cur.rowcount or 0)


class SQLiteLongTermMemory:
    """Local dev/unit-test SQLite WAL adapter (forbidden in strict environments)."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS long_term_memories (
                    id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _save_sync(self, entry: MemoryEntry) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO long_term_memories VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.id,
                    entry.tenant_id,
                    entry.owner_id,
                    entry.category,
                    entry.content,
                    json.dumps(entry.metadata, ensure_ascii=False),
                    entry.created_at.isoformat(),
                ),
            )

    async def save(self, entry: MemoryEntry) -> None:
        await asyncio.to_thread(self._save_sync, entry)

    def _search_sync(
        self, tenant_id: str, owner_id: str, query: str, category: str | None, limit: int
    ) -> list[MemoryEntry]:
        terms = set(lexical_terms(query))
        with sqlite3.connect(self._db_path) as conn:
            sql = "SELECT id, tenant_id, owner_id, category, content, metadata, created_at FROM long_term_memories WHERE tenant_id = ? AND owner_id = ?"
            params: list[object] = [tenant_id, owner_id]
            if category:
                sql += " AND category = ?"
                params.append(category)
            rows = conn.execute(sql, params).fetchall()
        scored: list[tuple[int, MemoryEntry]] = []
        for r in rows:
            content_terms = set(lexical_terms(str(r[4])))
            overlap = len(terms & content_terms) if terms else 1
            if overlap > 0 or query.casefold() in str(r[4]).casefold():
                scored.append(
                    (
                        overlap,
                        MemoryEntry(
                            id=str(r[0]),
                            tenant_id=str(r[1]),
                            owner_id=str(r[2]),
                            category=cast(Category, r[3]),
                            content=str(r[4]),
                            metadata=dict(json.loads(str(r[5]))),
                            created_at=datetime.fromisoformat(str(r[6])),
                        ),
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in scored[: max(1, limit)]]

    async def search(
        self,
        *,
        tenant_id: str,
        owner_id: str,
        query: str,
        category: str | None = None,
        limit: int = 5,
    ) -> list[MemoryEntry]:
        return await asyncio.to_thread(self._search_sync, tenant_id, owner_id, query, category, limit)

    def _delete_sync(self, tenant_id: str, owner_id: str, dry_run: bool) -> int:
        with sqlite3.connect(self._db_path) as conn:
            if dry_run:
                row = conn.execute(
                    "SELECT COUNT(*) FROM long_term_memories WHERE tenant_id = ? AND owner_id = ?",
                    (tenant_id, owner_id),
                ).fetchone()
                return int(row[0]) if row else 0
            cur = conn.execute(
                "DELETE FROM long_term_memories WHERE tenant_id = ? AND owner_id = ?",
                (tenant_id, owner_id),
            )
            return int(cur.rowcount or 0)

    async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
        return await asyncio.to_thread(self._delete_sync, tenant_id, owner_id, dry_run)

    def _prune_sync(self, days: int) -> int:
        cutoff = (datetime.now(UTC) - timedelta(days=max(1, days))).isoformat()
        with sqlite3.connect(self._db_path) as conn:
            cur = conn.execute("DELETE FROM long_term_memories WHERE created_at < ?", (cutoff,))
            return int(cur.rowcount or 0)

    async def prune_older_than(self, days: int) -> int:
        return await asyncio.to_thread(self._prune_sync, days)
