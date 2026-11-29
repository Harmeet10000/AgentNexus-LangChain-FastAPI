"""Add authoritative soft-delete visibility and bounded purge metadata.

Revision ID: 0038
Revises: 0037
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0038"
down_revision: str | Sequence[str] | None = "0037"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("deleted_at", sa.DateTime(timezone=True)))
    op.add_column("documents", sa.Column("purge_after", sa.DateTime(timezone=True)))
    op.add_column("documents", sa.Column("deletion_state", sa.String(32)))
    op.add_column("documents", sa.Column("deletion_stage", sa.String(32)))
    op.add_column("documents", sa.Column("deletion_actor_id", sa.String(255)))
    op.add_column("chunks", sa.Column("deleted_at", sa.DateTime(timezone=True)))
    op.create_table(
        "document_deletion_graph_identities",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", sa.String(255), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("graph_edge_uuid", sa.String(64), nullable=False),
        sa.Column("graph_group_id", sa.String(512), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "tenant_id", "document_id", "graph_edge_uuid", name="uq_deletion_graph_edge"
        ),
    )
    op.create_index(
        "ix_deletion_graph_identity_expiry",
        "document_deletion_graph_identities",
        ["expires_at", "tenant_id", "id"],
    )
    op.create_index(
        "ix_documents_deleted_purge_after",
        "documents",
        ["purge_after", "tenant_id", "id"],
        postgresql_where=sa.text("deleted_at IS NOT NULL"),
    )
    op.execute(
        """
        CREATE FUNCTION inherit_document_deletion_marker() RETURNS trigger AS $$
        DECLARE
            parent_deleted_at timestamptz;
        BEGIN
            SELECT deleted_at INTO parent_deleted_at
            FROM documents
            WHERE id = NEW.document_id AND tenant_id = NEW.tenant_id
            FOR UPDATE;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'chunk parent is missing or belongs to another tenant';
            END IF;
            NEW.deleted_at := parent_deleted_at;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
        """
    )
    op.execute(
        """
        CREATE TRIGGER chunks_inherit_document_deletion_marker
        BEFORE INSERT OR UPDATE ON chunks
        FOR EACH ROW EXECUTE FUNCTION inherit_document_deletion_marker()
        """
    )


def downgrade() -> None:
    # Removing these markers would make retained content visible again. Refuse
    # to downgrade while any soft-deleted document exists; the operator must
    # recover it or complete the approved purge lifecycle first.
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (
                SELECT 1 FROM documents
                WHERE deleted_at IS NOT NULL OR purge_after IS NOT NULL
                   OR deletion_state IN ('deleting', 'deleted', 'recovering')
            ) OR EXISTS (
                SELECT 1 FROM chunks WHERE deleted_at IS NOT NULL
            ) OR EXISTS (
                SELECT 1 FROM document_deletion_graph_identities
            ) THEN
                RAISE EXCEPTION '0038 downgrade refused: soft-deleted document content is retained';
            END IF;
        END $$
        """
    )
    op.drop_index("ix_documents_deleted_purge_after", table_name="documents")
    op.execute("DROP TRIGGER chunks_inherit_document_deletion_marker ON chunks")
    op.execute("DROP FUNCTION inherit_document_deletion_marker()")
    op.drop_index(
        "ix_deletion_graph_identity_expiry", table_name="document_deletion_graph_identities"
    )
    op.drop_table("document_deletion_graph_identities")
    op.drop_column("chunks", "deleted_at")
    op.drop_column("documents", "deletion_stage")
    op.drop_column("documents", "deletion_actor_id")
    op.drop_column("documents", "deletion_state")
    op.drop_column("documents", "purge_after")
    op.drop_column("documents", "deleted_at")
