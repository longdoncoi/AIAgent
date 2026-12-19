---
name: db-migration
description: Use when modifying PostgreSQL schemas, Alembic revisions under migrations/, or LangGraph checkpointer database tables.
---

# Database Migration & Schema Rules

1. **Commands**:
   - Generate: `uv run --no-sync alembic revision --autogenerate -m "<short_desc>"`
   - Apply: `make db-upgrade` (`alembic upgrade head`)
   - Inspect/Rollback: `uv run --no-sync alembic current`, `alembic downgrade -1`
2. **Hard Constraints**:
   - **Revision ID <= 32 chars**: `alembic_version.version_num` is `VARCHAR(32)` in PostgreSQL (longer IDs pass `--sql` offline checks but crash live Postgres with `StringDataRightTruncation`).
   - **Zero-downtime**: Use Expand/Contract (never drop active columns/tables in a single migration).
   - **Least-privilege separation**: Runtime uses `postgres_app_uri` with `AUTO_RUN_MIGRATIONS=false` (read-only `check_database_migrations()` on startup); DDL runs only via `postgres_migration_uri` (`db-migration-job.yaml`, ArgoCD sync-wave `1`).
   - **PgBouncer compatibility**: Pool uses `prepare_threshold=None` (`short_term.py`, `long_term.py`); avoid long table locks in `ALTER TABLE`.
   - **Checkpointer tables**: `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` are pre-seeded in `004_audit_logs_seq_and_checkpoints.py`.
