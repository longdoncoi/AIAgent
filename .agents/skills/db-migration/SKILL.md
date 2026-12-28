---
name: db-migration
description: Plan or verify Alembic revisions, Postgres schema or checkpointer migrations.
---

# Database migration

- Inspect `uv run --no-sync alembic heads` and the relevant predecessor. Record starting revision and an affected query on a disposable database.
- Use `uv run --no-sync alembic revision -m "<purpose>"`. Write operations explicitly while `migrations/env.py` sets `target_metadata = None`. Keep revision IDs ≤32 characters. Offline SQL misses Postgres truncation.
- Expand first, backfill safely and contract only when old readers are gone. Bound locks. Check migration 004 before adding checkpoint tables.
- DDL uses postgres_migration_uri via the migration job. Runtime uses postgres_app_uri and read-only `check_database_migrations()`. Preserve PgBouncer transaction pooling.
- Review offline SQL. On the isolated target, compare `alembic current` and the same query before and after `make db-upgrade`. Verify data counts, compatibility and recovery. Report offline-only gaps. Never test destructive rollback on shared data.
