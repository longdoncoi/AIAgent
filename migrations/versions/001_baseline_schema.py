"""Squashed pure-SQLAlchemy baseline schema for AIAgent v2.

Revision ID: 001_baseline_schema
Revises:
Create Date: 2026-12-30 00:00:00.000000

Zero imports from application code (``src.agentic.*``). Fixes duplicate
``checkpoints(thread_id)`` indexes and adds durable ``threads`` ownership
and transactional ``outbox_events`` tables.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "001_baseline_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    # 1. Durable thread ownership registry (replaces fragile Redis-only ownership)
    op.create_table(
        "threads",
        sa.Column("thread_id", sa.String(length=255), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("owner_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_key", sa.String(length=255), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("idx_threads_tenant_owner", "threads", ["tenant_id", "owner_id"])

    # 2. Long-term memory (semantic / episodic / procedural) with trigram + FTS + GIN
    op.create_table(
        "long_term_memories",
        sa.Column("id", sa.String(length=255), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("owner_id", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("idx_ltm_tenant_owner", "long_term_memories", ["tenant_id", "owner_id"])
    op.create_index("idx_ltm_category", "long_term_memories", ["category"])
    op.create_index("idx_ltm_created_at", "long_term_memories", ["created_at"])
    op.execute(
        "CREATE INDEX idx_ltm_content_trgm ON long_term_memories USING gin (content gin_trgm_ops)"
    )
    op.execute(
        "CREATE INDEX idx_ltm_content_tsv ON long_term_memories "
        "USING gin (to_tsvector('simple', content))"
    )
    op.execute("CREATE INDEX idx_ltm_metadata_gin ON long_term_memories USING gin (metadata)")

    # 3. LangGraph AsyncPostgresSaver tables (single thread_id index — no duplicate!)
    op.create_table(
        "checkpoints",
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=255), server_default="", nullable=False),
        sa.Column("checkpoint_id", sa.String(length=255), nullable=False),
        sa.Column("parent_checkpoint_id", sa.String(length=255), nullable=True),
        sa.Column("type", sa.String(length=64), nullable=True),
        sa.Column("checkpoint", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "checkpoint_id"),
    )
    op.create_index("idx_checkpoints_thread_id", "checkpoints", ["thread_id"])
    op.create_index("idx_checkpoints_created_at", "checkpoints", ["created_at"])
    op.execute(
        "CREATE INDEX idx_checkpoints_metadata_owner "
        "ON checkpoints ((metadata->>'owner_id'))"
    )

    op.create_table(
        "checkpoint_blobs",
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=255), server_default="", nullable=False),
        sa.Column("channel", sa.String(length=255), nullable=False),
        sa.Column("version", sa.String(length=255), nullable=False),
        sa.Column("type", sa.String(length=64), nullable=True),
        sa.Column("blob", sa.LargeBinary(), nullable=True),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "channel", "version"),
    )

    op.create_table(
        "checkpoint_writes",
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=255), server_default="", nullable=False),
        sa.Column("checkpoint_id", sa.String(length=255), nullable=False),
        sa.Column("task_id", sa.String(length=255), nullable=False),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("channel", sa.String(length=255), nullable=False),
        sa.Column("type", sa.String(length=64), nullable=True),
        sa.Column("blob", sa.LargeBinary(), nullable=True),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx"),
    )

    # 4. Per-tenant chained HMAC-SHA256 tamper-evident audit log
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), primary_key=True),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("chain_seq", sa.BigInteger(), nullable=False),
        sa.Column("actor_id", sa.String(length=255), nullable=False),
        sa.Column("event_type", sa.String(length=128), nullable=False),
        sa.Column("request_id", sa.String(length=128), server_default="", nullable=False),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("prev_hash", sa.String(length=64), nullable=False),
        sa.Column("entry_hash", sa.String(length=64), nullable=False),
        sa.Column("key_id", sa.String(length=64), server_default="k1", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("tenant_id", "chain_seq", name="uq_audit_logs_tenant_seq"),
    )
    op.create_index("idx_audit_logs_tenant_seq", "audit_logs", ["tenant_id", "chain_seq"])
    op.create_index("idx_audit_logs_created_at", "audit_logs", ["created_at"])

    # 5. Durable chargeback billing ledger
    op.create_table(
        "agent_billing_ledger",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), primary_key=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("client_id", sa.String(length=128), nullable=False),
        sa.Column("department", sa.String(length=128), nullable=False),
        sa.Column("environment", sa.String(length=32), nullable=False),
        sa.Column("model_alias", sa.String(length=64), nullable=False),
        sa.Column("prompt_tokens", sa.BigInteger(), nullable=False),
        sa.Column("completion_tokens", sa.BigInteger(), nullable=False),
        sa.Column("total_cost_usd", sa.Numeric(18, 8), nullable=False),
        sa.Column("cost_source", sa.String(length=16), server_default="estimate", nullable=False),
    )
    op.create_index("idx_billing_recorded_at", "agent_billing_ledger", ["recorded_at"])
    op.create_index(
        "idx_billing_client_env",
        "agent_billing_ledger",
        ["client_id", "environment", "recorded_at"],
    )

    # 6. Transactional outbox for atomic HITL resume, notifications & LTM consolidation
    op.create_table(
        "outbox_events",
        sa.Column("event_id", sa.String(length=64), primary_key=True),
        sa.Column("topic", sa.String(length=64), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), server_default="", nullable=False),
        sa.Column("owner_id", sa.String(length=255), server_default="", nullable=False),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("status", sa.String(length=16), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("idx_outbox_pending", "outbox_events", ["status", "created_at"])
    op.create_index("idx_outbox_tenant_owner", "outbox_events", ["tenant_id", "owner_id"])


def downgrade() -> None:
    op.drop_table("outbox_events")
    op.drop_table("agent_billing_ledger")
    op.drop_table("audit_logs")
    op.drop_table("checkpoint_writes")
    op.drop_table("checkpoint_blobs")
    op.drop_table("checkpoints")
    op.drop_table("long_term_memories")
    op.drop_table("threads")
