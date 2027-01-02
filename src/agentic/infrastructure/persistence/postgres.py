"""Single async Postgres connection pool (pgBouncer transaction-pool compatible)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.agentic.domain.config import DatabaseConfig

logger = logging.getLogger(__name__)


class PostgresManager:
    """Owns the single process-wide AsyncConnectionPool (prepare_threshold=None)."""

    def __init__(self, config: DatabaseConfig, *, strict: bool) -> None:
        self._config = config
        self._strict = strict
        self._pool: AsyncConnectionPool[Any] | None = None

    @property
    def pool(self) -> AsyncConnectionPool[Any]:
        if self._pool is None:
            raise RuntimeError("PostgresManager has not been started.")
        return self._pool

    async def start(self) -> AsyncConnectionPool[Any]:
        if self._pool is not None:
            return self._pool
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=self._config.postgres_uri.get_secret_value(),
            min_size=self._config.pool_min_size,
            max_size=self._config.pool_max_size,
            timeout=10.0,
            kwargs={
                "autocommit": True,
                "prepare_threshold": None,
                "row_factory": dict_row,
            },
            open=False,
        )
        await pool.open()
        await pool.wait()
        self._pool = pool
        logger.info("Opened Postgres AsyncConnectionPool (max=%s).", self._config.pool_max_size)
        return pool

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        """Yield a connection inside an explicit Postgres transaction (for atomic outbox+audit)."""
        async with self.pool.connection() as conn, conn.transaction():
            yield conn

    async def health(self) -> bool:
        if self._pool is None:
            return False
        try:
            async with self._pool.connection() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("Closed Postgres AsyncConnectionPool.")
