"""Align the statute lookup index with its descending year query.

Revision 0030 replaced the tenant-scoped statute index but recreated
``instrument_year`` as an ascending column. The ORM and lookup both require
``DESC NULLS LAST`` so PostgreSQL can satisfy the requested ordering directly
from the index.

Revision ID: 0035
Revises: 0034
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0035"
down_revision: str | tuple[str, ...] | None = "0034"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.drop_index(index_name="ix_chunks_instrument_section", table_name="chunks")
    op.create_index(
        index_name="ix_chunks_instrument_section",
        table_name="chunks",
        columns=[
            "tenant_id",
            "instrument_name",
            "section_ref",
            sa.text(text="instrument_year DESC NULLS LAST"),
        ],
        unique=False,
        postgresql_where=sa.text(text="instrument_name IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(index_name="ix_chunks_instrument_section", table_name="chunks")
    op.create_index(
        index_name="ix_chunks_instrument_section",
        table_name="chunks",
        columns=["tenant_id", "instrument_name", "section_ref", "instrument_year"],
        unique=False,
        postgresql_where=sa.text(text="instrument_name IS NOT NULL"),
    )
