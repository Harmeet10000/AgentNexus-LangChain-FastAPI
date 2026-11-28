"""Add durable cancellation status and safe session-list projection.

Revision ID: 0037
Revises: 0036
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0037"
down_revision: str | Sequence[str] | None = "0036"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Additive enum extension. Keep the new terminal fact on flag-off rollback.
    op.execute("ALTER TYPE chat_session_status ADD VALUE IF NOT EXISTS 'cancelled'")
    op.add_column("chat_sessions", sa.Column("tenant_id", sa.String(255), nullable=True))
    op.add_column(
        "chat_sessions",
        sa.Column(
            "document_scope",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column(
        "chat_sessions",
        sa.Column(
            "attention_required", sa.Boolean(), nullable=False, server_default=sa.text("false")
        ),
    )
    op.add_column("chat_sessions", sa.Column("interrupt_reason", sa.String(40), nullable=True))
    op.create_check_constraint(
        "ck_chat_sessions_safe_interrupt_reason",
        "chat_sessions",
        "interrupt_reason IS NULL OR interrupt_reason IN "
        "('clarification_needed', 'plan_approval', 'ocr_reupload', 'human_review_required')",
    )
    op.create_index(
        "ix_chat_sessions_tenant_updated",
        "chat_sessions",
        ["tenant_id", sa.text("updated_at DESC"), sa.text("id DESC")],
    )


def downgrade() -> None:
    # Feature-flag rollback retains status values and summary facts. PostgreSQL
    # cannot safely remove this enum value while rows or older app versions may
    # still use it, and dropping summary columns would discard durable data.
    message = (
        "0037 is additive and rolls back by AGENT_CONSOLE_ENABLED, not by destructive downgrade"
    )
    raise RuntimeError(message)
