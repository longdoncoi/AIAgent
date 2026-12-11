"""Branch-coverage regressions for the short-term checkpointer lifecycle."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agentic.memory import short_term


def _settings(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "environment": "test",
        "use_postgres_checkpoint": True,
        "use_redis_checkpoint": False,
        "auto_run_migrations": False,
        "postgres_uri": "postgresql://agentic@localhost/agentic",
        "pg_checkpointer_pool_max_size": 10,
        "redis_state_url": None,
        "redis_url": "redis://localhost:6379/0",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_get_postgres_pool_rebuilds_stale_cached_pool() -> None:
    """A cached pool bound to a different URI is closed and rebuilt."""
    stale = MagicMock()
    fresh = MagicMock()
    cfg = _settings(postgres_uri="postgresql://agentic@localhost/new")

    with (
        patch.object(short_term, "_pg_pool", stale),
        patch.object(short_term, "_pg_pool_pair", (stale, "postgresql://agentic@localhost/old")),
        patch.object(short_term, "get_settings", return_value=cfg),
        patch.object(short_term, "close_postgres_pool") as close_pool,
        patch("psycopg_pool.ConnectionPool", return_value=fresh),
    ):
        assert short_term.get_postgres_pool() is fresh

    close_pool.assert_called_once_with()


def test_get_postgres_pool_reuses_pool_with_foreign_pair_owner() -> None:
    """A cached pool whose pair points at another object is still reused."""
    pool = MagicMock()
    cfg = _settings()

    with (
        patch.object(short_term, "_pg_pool", pool),
        patch.object(short_term, "_pg_pool_pair", (MagicMock(), cfg.postgres_uri)),
        patch.object(short_term, "get_settings", return_value=cfg),
    ):
        assert short_term.get_postgres_pool() is pool


@pytest.mark.asyncio
async def test_checkpointer_health_without_probe_connection_is_true() -> None:
    """Savers without a probe connection are assumed healthy once initialized."""
    with (
        patch.object(short_term, "_global_checkpointer", SimpleNamespace(conn=None)),
        patch.object(short_term, "_pg_async_pool", None),
    ):
        assert await short_term.is_checkpointer_healthy() is True


@pytest.mark.asyncio
async def test_close_checkpointer_without_resources_is_a_noop() -> None:
    """Cleanup tolerates an uninitialized checkpointer."""
    with (
        patch.object(short_term, "_pg_saver_cm", None),
        patch.object(short_term, "_pg_async_pool", None),
        patch.object(short_term, "_global_checkpointer", None),
        patch.object(short_term, "close_postgres_pool") as close_sync,
    ):
        await short_term.close_checkpointer()

    close_sync.assert_called_once_with()


@pytest.mark.asyncio
async def test_close_checkpointer_swallows_resource_close_failures() -> None:
    """Each closing stage is isolated so failures cannot mask shutdown."""
    context = MagicMock()
    context.__aexit__ = AsyncMock(side_effect=RuntimeError("context close failed"))
    pool = SimpleNamespace(close=AsyncMock(side_effect=RuntimeError("pool close failed")))

    class _FailingRedisSaver:
        def __init__(self) -> None:
            self.aclose = AsyncMock(side_effect=RuntimeError("redis close failed"))

    with patch("src.agentic.memory.redis_saver.RedisSaver", _FailingRedisSaver):
        saver = _FailingRedisSaver()
        with (
            patch.object(short_term, "_pg_saver_cm", context),
            patch.object(short_term, "_pg_async_pool", pool),
            patch.object(short_term, "_global_checkpointer", saver),
            patch.object(short_term, "close_postgres_pool"),
        ):
            await short_term.close_checkpointer()

            assert short_term._pg_saver_cm is None
            assert short_term._pg_async_pool is None
            assert short_term._global_checkpointer is None

    context.__aexit__.assert_awaited_once_with(None, None, None)
    pool.close.assert_awaited_once()
    saver.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_initialize_checkpointer_pooled_strict_skips_schema_setup() -> None:
    """Strict environments never auto-run migrations during initialization."""
    cfg = _settings(environment="production", auto_run_migrations=False)
    pool = MagicMock()
    pool.open = AsyncMock()

    async def _pool_ready() -> None:
        return None

    pool.wait = MagicMock(return_value=_pool_ready())
    saver = SimpleNamespace(setup=AsyncMock())

    with (
        patch.object(short_term, "_global_checkpointer", None),
        patch.object(short_term, "_pg_saver_cm", None),
        patch.object(short_term, "_pg_async_pool", None),
        patch.object(short_term, "get_settings", return_value=cfg),
        patch("psycopg_pool.AsyncConnectionPool", return_value=pool),
        patch("langgraph.checkpoint.postgres.aio.AsyncPostgresSaver", return_value=saver),
    ):
        assert await short_term.initialize_checkpointer() is saver

    pool.open.assert_awaited_once()
    saver.setup.assert_not_awaited()


@pytest.mark.asyncio
async def test_initialize_checkpointer_context_manager_sets_up_outside_strict_env() -> None:
    """The from_conn_string fallback still prepares the schema outside prod/staging."""
    cfg = _settings(environment="test", auto_run_migrations=False)
    saver = SimpleNamespace(setup=AsyncMock())
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=saver)
    context.__aexit__ = AsyncMock()
    saver_cls = MagicMock()
    saver_cls.from_conn_string = MagicMock(return_value=context)

    with (
        patch.object(short_term, "_global_checkpointer", None),
        patch.object(short_term, "_pg_saver_cm", None),
        patch.object(short_term, "_pg_async_pool", None),
        patch.object(short_term, "get_settings", return_value=cfg),
        patch("psycopg_pool.AsyncConnectionPool", side_effect=ImportError("driver missing")),
        patch("langgraph.checkpoint.postgres.aio.AsyncPostgresSaver", saver_cls),
    ):
        assert await short_term.initialize_checkpointer() is saver

    saver.setup.assert_awaited_once()
    context.__aexit__.assert_not_awaited()


@pytest.mark.asyncio
async def test_initialize_checkpointer_context_manager_skips_setup_in_strict_env() -> None:
    """Strict environments must not run DDL from the fallback constructor either."""
    cfg = _settings(environment="staging", auto_run_migrations=False)
    saver = SimpleNamespace(setup=AsyncMock())
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=saver)
    context.__aexit__ = AsyncMock()
    saver_cls = MagicMock()
    saver_cls.from_conn_string = MagicMock(return_value=context)

    with (
        patch.object(short_term, "_global_checkpointer", None),
        patch.object(short_term, "_pg_saver_cm", None),
        patch.object(short_term, "_pg_async_pool", None),
        patch.object(short_term, "get_settings", return_value=cfg),
        patch("psycopg_pool.AsyncConnectionPool", side_effect=ImportError("driver missing")),
        patch("langgraph.checkpoint.postgres.aio.AsyncPostgresSaver", saver_cls),
    ):
        assert await short_term.initialize_checkpointer() is saver

    saver.setup.assert_not_awaited()


def test_init_redis_checkpointer_disabled_uses_default_lookup() -> None:
    """Redis is not constructed when the feature flag is off."""
    sentinel = MagicMock()
    cfg = _settings(use_redis_checkpoint=False)

    with (
        patch.object(short_term, "is_strict_env", return_value=False),
        patch.object(short_term, "get_checkpointer", return_value=sentinel),
    ):
        assert short_term._init_redis_checkpointer(cfg) is sentinel


def test_init_redis_checkpointer_non_strict_failure_degrades() -> None:
    """Outside strict environments a Redis failure falls back to the default lookup."""
    sentinel = MagicMock()
    cfg = _settings(use_redis_checkpoint=True, environment="test")

    with (
        patch("src.agentic.memory.redis_saver.RedisSaver", side_effect=OSError("redis down")),
        patch.object(short_term, "is_strict_env", return_value=False),
        patch.object(short_term, "get_checkpointer", return_value=sentinel),
    ):
        assert short_term._init_redis_checkpointer(cfg) is sentinel
