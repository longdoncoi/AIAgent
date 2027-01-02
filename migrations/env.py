"""Pure-SQLAlchemy Alembic environment (zero imports from src.agentic.*)."""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

pg_uri = (
    os.environ.get("POSTGRES_MIGRATION_URI")
    or os.environ.get("DB__POSTGRES_URI")
    or os.environ.get("POSTGRES_URI")
    or config.get_main_option("sqlalchemy.url")
    or "postgresql://postgres:postgres@localhost:5432/agentic_db"
)
if pg_uri.startswith("postgresql://"):
    pg_uri = pg_uri.replace("postgresql://", "postgresql+psycopg://", 1)
# Escape '%' for configparser interpolation (e.g. URL-encoded DB passwords).
config.set_main_option("sqlalchemy.url", pg_uri.replace("%", "%%"))

target_metadata = None


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
