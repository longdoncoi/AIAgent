"""Add query indexes for long-term memory, audit scoping, and checkpoint owners.

Revision ID: 005_rag_audit_indexes
Revises: 004_audit_seq_checkpoints
Create Date: 2026-12-12 00:00:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "005_rag_audit_indexes"
down_revision: str | None = "004_audit_seq_checkpoints"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_ltm_content_trgm",
        "CREATE INDEX IF NOT EXISTS idx_ltm_content_trgm "
        "ON long_term_memories USING gin (content gin_trgm_ops)",
    ),
    (
        "idx_ltm_content_tsv",
        "CREATE INDEX IF NOT EXISTS idx_ltm_content_tsv "
        "ON long_term_memories USING gin (to_tsvector('simple', content))",
    ),
    (
        "idx_ltm_metadata_gin",
        "CREATE INDEX IF NOT EXISTS idx_ltm_metadata_gin "
        "ON long_term_memories USING gin (metadata jsonb_path_ops)",
    ),
    (
        "idx_checkpoints_metadata_user_id",
        "CREATE INDEX IF NOT EXISTS idx_checkpoints_metadata_user_id "
        "ON checkpoints ((metadata->>'user_id'))",
    ),
    (
        "idx_checkpoints_metadata_owner_id",
        "CREATE INDEX IF NOT EXISTS idx_checkpoints_metadata_owner_id "
        "ON checkpoints ((metadata->>'owner_id'))",
    ),
    (
        "idx_audit_logs_scope_chain",
        "CREATE INDEX IF NOT EXISTS idx_audit_logs_scope_chain "
        "ON audit_logs "
        "((COALESCE(NULLIF(details->>'tenant_id', ''), '__global__')), chain_seq DESC)",
    ),
)


def _is_postgres() -> bool:
    bind = op.get_bind() if hasattr(op, "get_bind") else None
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    """Create the Postgres indexes backing hot-path filters.

    SQLite is only used by development/test configurations and does not
    support these Postgres operators; those deployments create their own
    lightweight indexes in the application bootstrap.
    """
    if not _is_postgres():
        return
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    for _name, ddl in _INDEXES:
        op.execute(ddl)


def downgrade() -> None:
    """Drop the query indexes added by this revision."""
    if not _is_postgres():
        return
    for name, _ddl in reversed(_INDEXES):
        op.execute(f"DROP INDEX IF EXISTS {name}")
