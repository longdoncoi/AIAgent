"""Create durable billing usage ledger table.

Revision ID: 006_billing_ledger
Revises: 005_rag_audit_indexes
Create Date: 2026-12-20 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "006_billing_ledger"
down_revision: str | None = "005_rag_audit_indexes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create ``agent_billing_ledger`` so the app role never runs DDL at runtime.

    Idempotent: a table left behind by the old (never reachable) runtime DDL is
    upgraded in place with the ``cost_source`` column and timestamp type.
    """
    from src.agentic.memory.migrations import safe_alembic_inspect

    bind = op.get_bind()
    inspector = safe_alembic_inspect(sa, bind)
    if inspector is not None and inspector.has_table("agent_billing_ledger"):
        columns = {col["name"]: col for col in inspector.get_columns("agent_billing_ledger")}
        recorded_type = str(columns.get("recorded_at", {}).get("type", "")).upper()
        if "DOUBLE" in recorded_type or "FLOAT" in recorded_type:
            op.execute(
                "ALTER TABLE agent_billing_ledger "
                "ALTER COLUMN recorded_at TYPE TIMESTAMP WITH TIME ZONE "
                "USING to_timestamp(recorded_at)"
            )
        if "cost_source" not in columns:
            op.add_column(
                "agent_billing_ledger",
                sa.Column(
                    "cost_source",
                    sa.String(length=16),
                    server_default="estimate",
                    nullable=False,
                ),
            )
        indexes = {idx["name"] for idx in inspector.get_indexes("agent_billing_ledger")}
        if "idx_billing_ledger_recorded_at" not in indexes:
            op.create_index(
                "idx_billing_ledger_recorded_at",
                "agent_billing_ledger",
                ["recorded_at"],
            )
        if "idx_billing_ledger_client_env" not in indexes:
            op.create_index(
                "idx_billing_ledger_client_env",
                "agent_billing_ledger",
                ["client_id", "environment", "recorded_at"],
            )
        return
    op.create_table(
        "agent_billing_ledger",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), primary_key=True),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("client_id", sa.String(length=128), nullable=False),
        sa.Column("department", sa.String(length=128), nullable=False),
        sa.Column("environment", sa.String(length=32), nullable=False),
        sa.Column("model_alias", sa.String(length=64), nullable=False),
        sa.Column("prompt_tokens", sa.BigInteger(), nullable=False),
        sa.Column("completion_tokens", sa.BigInteger(), nullable=False),
        sa.Column("total_cost_usd", sa.Numeric(18, 8), nullable=False),
        # provider = cost reported by LiteLLM; tariff = operator tariff table;
        # estimate = indicative gateway price map (never billing-grade).
        sa.Column(
            "cost_source",
            sa.String(length=16),
            server_default="estimate",
            nullable=False,
        ),
    )
    op.create_index(
        "idx_billing_ledger_recorded_at", "agent_billing_ledger", ["recorded_at"]
    )
    op.create_index(
        "idx_billing_ledger_client_env",
        "agent_billing_ledger",
        ["client_id", "environment", "recorded_at"],
    )


def downgrade() -> None:
    """Drop the billing ledger table."""
    op.drop_index("idx_billing_ledger_client_env", table_name="agent_billing_ledger")
    op.drop_index("idx_billing_ledger_recorded_at", table_name="agent_billing_ledger")
    op.drop_table("agent_billing_ledger")
