"""Programmatic database migration management using Alembic."""

import hashlib
import logging
import socket
from typing import Any, cast
from urllib.parse import urlparse

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine

from src.agentic.core.config import get_settings
from src.agentic.core.redaction import redact_credentials

logger = logging.getLogger(__name__)

# Stable 64-bit key shared by every replica so concurrent Alembic upgrades
# serialize on a PostgreSQL session-level advisory lock.
_MIGRATION_ADVISORY_LOCK = int.from_bytes(
    hashlib.sha256(b"agentic-platform:alembic:head").digest()[:8], "big"
)


def _is_db_reachable(target_uri: str, timeout: float = 0.5) -> bool:
    """Fast socket check to prevent lengthy driver connection timeouts when database is offline."""
    try:
        # Clean scheme for standard urlparse
        normalized = target_uri.replace("postgresql+psycopg://", "http://").replace("postgresql://", "http://")
        parsed = urlparse(normalized)
        host = parsed.hostname or "localhost"
        port = parsed.port or 5432
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def get_alembic_config(db_uri: str | None = None) -> Config:
    """Creates an Alembic Config object pointing to migrations directory."""
    settings = get_settings()
    ini_path = settings.project_root / "alembic.ini"
    cfg = Config(str(ini_path))

    target_uri = db_uri or settings.postgres_migration_uri or settings.postgres_uri
    if target_uri.startswith("postgresql://"):
        target_uri = target_uri.replace("postgresql://", "postgresql+psycopg://", 1)
    cfg.set_main_option("sqlalchemy.url", target_uri)
    cfg.set_main_option("script_location", str(settings.project_root / "migrations"))
    return cfg


def _acquire_advisory_lock(target_uri: str) -> Any | None:
    """Acquires the shared migration advisory lock; returns its connection or None."""
    try:
        import psycopg

        conn_str = target_uri.replace("postgresql+psycopg://", "postgresql://", 1)
        conn = psycopg.connect(conn_str, connect_timeout=3)
        conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_ADVISORY_LOCK,))
        logger.info("Acquired Alembic advisory lock for schema upgrade.")
        return conn
    except Exception as e:
        logger.warning(
            "Could not acquire Alembic advisory lock (continuing): %s",
            redact_credentials(str(e)),
        )
        return None


def _release_advisory_lock(conn: Any | None) -> None:
    """Releases and closes the advisory-lock connection, never masking migration errors."""
    if conn is None:
        return
    try:
        conn.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_ADVISORY_LOCK,))
    except Exception as e:
        logger.warning("Could not release Alembic advisory lock: %s", e)
    finally:
        try:
            conn.close()
        except Exception as e:
            logger.debug("Error closing Alembic advisory-lock connection: %s", e)


def run_database_migrations(
    db_uri: str | None = None,
    *,
    verify_reachability: bool | None = None,
) -> bool:
    """Upgrades the database to head, raising RuntimeError on any failure.

    Fail-closed by design: callers must never mark a PostgreSQL backend as
    healthy when the schema could not be verified/upgraded.
    """
    settings = get_settings()
    target_uri = db_uri or settings.postgres_migration_uri or settings.postgres_uri
    parsed_target = urlparse(target_uri)
    local_test_endpoint = (
        str(getattr(settings, "environment", "production")).lower() == "test"
        and (parsed_target.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}
    )
    should_verify = (
        verify_reachability
        if verify_reachability is not None
        else not local_test_endpoint
    )
    if should_verify and not _is_db_reachable(target_uri):
        raise RuntimeError(
            f"Target database endpoint ({redact_credentials(target_uri)}) is not reachable; "
            "refusing to run with unverified schema."
        )

    lock_conn = _acquire_advisory_lock(target_uri) if should_verify else None
    try:
        cfg = get_alembic_config(db_uri)
        logger.info(
            "Applying database migrations to head on %s...",
            redact_credentials(target_uri),
        )
        command.upgrade(cfg, "head")
        logger.info("Database schema successfully upgraded to head revision.")
        return True
    except Exception as e:
        safe_error = redact_credentials(str(e))
        logger.error("Could not apply database migrations: %s", safe_error)
        raise RuntimeError(f"Database migration to head failed: {safe_error}") from e
    finally:
        _release_advisory_lock(lock_conn)


def check_database_migrations(db_uri: str | None = None) -> bool:
    """Checks whether the target database schema matches Alembic head revision."""
    settings = get_settings()
    target_uri = db_uri or settings.postgres_uri
    if not _is_db_reachable(target_uri):
        raise RuntimeError(
            f"Target database endpoint ({redact_credentials(target_uri)}) is not reachable; "
            "cannot verify schema."
        )

    cfg = get_alembic_config(target_uri)
    script = ScriptDirectory.from_config(cfg)
    expected_heads = set(script.get_heads())
    sa_url = cfg.get_main_option("sqlalchemy.url") or target_uri

    connect_args = {"prepare_threshold": None} if sa_url.startswith("postgresql") else {}
    engine = create_engine(sa_url, pool_pre_ping=True, connect_args=connect_args)
    try:
        with engine.connect() as conn:
            context = MigrationContext.configure(conn)
            current_heads = set(context.get_current_heads())
    finally:
        engine.dispose()

    at_head = bool(expected_heads) and current_heads == expected_heads
    if not at_head:
        logger.warning(
            "Database schema mismatch: current=%s expected=%s",
            sorted(current_heads),
            sorted(expected_heads),
        )
    return at_head


class OfflineMigrationInspector:
    """Minimal SQLAlchemy Inspector shim for `alembic --sql` offline DDL generation."""

    def has_table(self, _table_name: str, schema: str | None = None) -> bool:
        return False

    def get_columns(
        self, _table_name: str, schema: str | None = None
    ) -> list[dict[str, object]]:
        return []

    def get_indexes(
        self, _table_name: str, schema: str | None = None
    ) -> list[dict[str, object]]:
        return []


def safe_alembic_inspect(
    sa_module: object,
    bind: object,
    *,
    offline_returns_none: bool = False,
) -> object | None:
    """Return a SQLAlchemy inspector, falling back cleanly during offline `--sql` mode.

    Calls ``sa_module.inspect(bind)`` when online so unit tests patching ``mod.sa.inspect``
    continue to intercept inspection normally, and handles ``NoInspectionAvailable`` or
    ``alembic.context.is_offline_mode()`` gracefully when generating static SQL.
    """
    from sqlalchemy.exc import NoInspectionAvailable

    try:
        from alembic import context as alembic_context

        if alembic_context.is_offline_mode():
            return None if offline_returns_none else OfflineMigrationInspector()
    except (AttributeError, ImportError, NameError, RuntimeError):
        pass
    try:
        inspect_fn = cast(Any, sa_module).inspect
        inspector: object = inspect_fn(bind)
        return inspector
    except NoInspectionAvailable:
        return None if offline_returns_none else OfflineMigrationInspector()
