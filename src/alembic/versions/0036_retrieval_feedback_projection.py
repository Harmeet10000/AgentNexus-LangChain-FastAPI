"""Add the narrow retrieval feedback queue and terminal decision constraint.

Revision ID: 0036
Revises: 0035
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0036"
down_revision: str | Sequence[str] | None = "0035"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "retrieval_feedback_queue",
        sa.Column("signal_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", sa.String(255), nullable=False),
        sa.Column("user_id", sa.String(255), nullable=True),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("idempotency_key", sa.String(128), nullable=True),
        sa.Column("request_fingerprint", sa.String(64), nullable=True),
        sa.UniqueConstraint(
            "tenant_id", "user_id", "idempotency_key", name="uq_feedback_capture_idempotency"
        ),
    )
    op.create_index(
        "ix_retrieval_feedback_queue_order",
        "retrieval_feedback_queue",
        ["tenant_id", "captured_at", "signal_id"],
    )
    op.create_table(
        "retrieval_feedback_terminal_reviews",
        sa.Column("signal_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("decision", sa.String(16), nullable=False),
        sa.Column("reviewer_id", sa.String(255), nullable=True),
        sa.Column("reason", sa.String(4096), nullable=True),
        sa.Column("provenance_signal_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
    )
    # Deterministic rebuild: one queue row per capture fact, preserving source
    # identity and timestamp. A terminal fact sets status; no payload is copied.
    op.execute(
        """
        INSERT INTO retrieval_feedback_queue
            (signal_id, tenant_id, user_id, captured_at, kind, status)
        SELECT a.entity_id::uuid,
               a.metadata_->>'tenant_id',
               a.user_id,
               a.created_at,
               a.metadata_->>'kind',
               CASE WHEN EXISTS (
                   SELECT 1 FROM audit_logs r
                   WHERE r.entity_type = 'retrieval_feedback'
                     AND r.entity_id = a.entity_id
                     AND r.action IN ('retrieval_feedback.promoted', 'retrieval_feedback.rejected')
               ) THEN 'reviewed' ELSE 'pending' END
        FROM audit_logs a
        WHERE a.entity_type = 'retrieval_feedback'
          AND a.action = 'retrieval_feedback.captured'
          AND a.metadata_ ? 'tenant_id'
          AND a.metadata_ ? 'kind'
        ON CONFLICT (signal_id) DO NOTHING
        """
    )
    op.execute(
        """
        INSERT INTO retrieval_feedback_terminal_reviews
            (signal_id, decision, reviewer_id, reason, provenance_signal_id, decided_at)
        SELECT DISTINCT ON (a.entity_id)
               a.entity_id::uuid,
               CASE WHEN a.action = 'retrieval_feedback.promoted' THEN 'promote' ELSE 'reject' END,
               a.user_id,
               a.metadata_->>'reason',
               COALESCE(a.metadata_->>'provenance_signal_id', a.entity_id)::uuid,
               a.created_at
        FROM audit_logs a
        WHERE a.entity_type = 'retrieval_feedback'
          AND a.action IN ('retrieval_feedback.promoted', 'retrieval_feedback.rejected')
          AND EXISTS (SELECT 1 FROM retrieval_feedback_queue q WHERE q.signal_id = a.entity_id::uuid)
        ORDER BY a.entity_id, a.created_at, a.id
        ON CONFLICT (signal_id) DO NOTHING
        """
    )


def downgrade() -> None:
    op.drop_table("retrieval_feedback_terminal_reviews")
    op.drop_index("ix_retrieval_feedback_queue_order", table_name="retrieval_feedback_queue")
    op.drop_table("retrieval_feedback_queue")
