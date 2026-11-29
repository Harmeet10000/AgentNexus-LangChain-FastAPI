"""Persist exact retry identities and idempotent recovery evidence.

Revision ID: 0039
Revises: 0038
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0039"
down_revision: str | Sequence[str] | None = "0038"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STATES = ("deleting", "deleted", "recovering", "recovered")
_STAGES = (
    "started",
    "canonical_visibility_committed",
    "graph_inactive",
    "cache_purged",
    "idempotency_purged",
    "tombstone_recorded",
    "deletion_complete",
    "expiry_graph_purged",
    "original_purged",
    "expiry_cache_purged",
    "expiry_idempotency_purged",
    "hard_tombstone_recorded",
    "purge_complete",
    "canonical_restored",
    "graph_active",
)


def upgrade() -> None:
    op.add_column("documents", sa.Column("deletion_min_version", sa.Integer()))
    op.add_column("documents", sa.Column("deletion_max_version", sa.Integer()))
    op.add_column(
        "documents",
        sa.Column("deletion_graph_partitions", postgresql.JSONB(astext_type=sa.Text())),
    )
    op.add_column(
        "documents",
        sa.Column(
            "deletion_idempotent_recovery_count",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
    )
    op.add_column("documents", sa.Column("deletion_last_recovered_stage", sa.String(32)))
    op.create_check_constraint(
        "ck_documents_deletion_state_closed",
        "documents",
        "deletion_state IS NULL OR deletion_state IN "
        "('deleting', 'deleted', 'recovering', 'recovered')",
    )
    stage_values = ", ".join(f"'{stage}'" for stage in _STAGES)
    op.create_check_constraint(
        "ck_documents_deletion_stage_closed",
        "documents",
        f"deletion_stage IS NULL OR deletion_stage IN ({stage_values})",
    )
    op.create_check_constraint(
        "ck_documents_deletion_recovered_stage_closed",
        "documents",
        "deletion_last_recovered_stage IS NULL OR deletion_last_recovered_stage IN "
        "('graph_inactive', 'cache_purged', 'idempotency_purged', 'tombstone_recorded', "
        "'expiry_graph_purged', 'original_purged')",
    )
    op.create_check_constraint(
        "ck_documents_deletion_version_range",
        "documents",
        "(deletion_min_version IS NULL AND deletion_max_version IS NULL) OR "
        "(deletion_min_version IS NOT NULL AND deletion_max_version IS NOT NULL "
        "AND deletion_min_version <= deletion_max_version)",
    )
    op.create_check_constraint(
        "ck_documents_deletion_recovery_count_nonnegative",
        "documents",
        "deletion_idempotent_recovery_count >= 0",
    )


def downgrade() -> None:
    # These columns contain the only durable evidence needed to resume safely.
    # Refuse to discard it while any lifecycle row could still be retried.
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (
                SELECT 1 FROM documents
                WHERE deletion_state IN ('deleting', 'deleted', 'recovering')
                  AND (deletion_stage IS NOT NULL OR deletion_idempotent_recovery_count > 0
                       OR deletion_min_version IS NOT NULL)
            ) THEN
                RAISE EXCEPTION '0039 downgrade refused: resumable deletion metadata exists';
            END IF;
        END $$
        """
    )
    op.drop_constraint("ck_documents_deletion_recovery_count_nonnegative", "documents")
    op.drop_constraint("ck_documents_deletion_version_range", "documents")
    op.drop_constraint("ck_documents_deletion_recovered_stage_closed", "documents")
    op.drop_constraint("ck_documents_deletion_stage_closed", "documents")
    op.drop_constraint("ck_documents_deletion_state_closed", "documents")
    op.drop_column("documents", "deletion_last_recovered_stage")
    op.drop_column("documents", "deletion_idempotent_recovery_count")
    op.drop_column("documents", "deletion_graph_partitions")
    op.drop_column("documents", "deletion_max_version")
    op.drop_column("documents", "deletion_min_version")
