"""Add the Cognee operation-record columns to its shared platform table.

Cognee 1.5.x stores non-pipeline operation telemetry in ``pipeline_runs``. The
application owns the public Alembic ledger, so Cognee's own migration runner
cannot be pointed at this database: its revision chain is different and would
try to interpret the application's current revision as one of its own. Keep
the small additive compatibility surface in the application's chain instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

revision: str = "0040"
down_revision: str | Sequence[str] | None = "0039"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS: tuple[tuple[str, Any], ...] = (
    ("user_id", sa.UUID()),
    ("tenant_id", sa.UUID()),
    ("operation_name", sa.String()),
    ("started_at", sa.DateTime(timezone=True)),
    ("ended_at", sa.DateTime(timezone=True)),
    ("outcome", sa.String()),
    ("error_class", sa.String()),
    ("tokens_in", sa.Integer()),
    ("tokens_out", sa.Integer()),
    ("origin", sa.String()),
    ("session_id", sa.String()),
    ("parent_operation_id", sa.UUID()),
    ("background", sa.Boolean()),
    ("error_message", sa.String()),
)

_INDEXES: tuple[tuple[str, str], ...] = (
    ("ix_pipeline_runs_user_id", "user_id"),
    ("ix_pipeline_runs_operation_name", "operation_name"),
    ("ix_pipeline_runs_outcome", "outcome"),
    ("ix_pipeline_runs_session_id", "session_id"),
    ("ix_pipeline_runs_parent_operation_id", "parent_operation_id"),
)


def upgrade() -> None:
    """Bring an existing Cognee table to the operation-record shape.

    A fresh database may not have ``pipeline_runs`` yet; Cognee creates its
    tables when its first memory operation runs, so this migration is a
    deliberate no-op in that case.
    """
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "pipeline_runs" not in inspector.get_table_names():
        return

    existing_columns = {column["name"] for column in inspector.get_columns("pipeline_runs")}
    for name, column_type in _COLUMNS:
        if name not in existing_columns:
            op.add_column("pipeline_runs", sa.Column(name, column_type, nullable=True))

    inspector = sa.inspect(bind)
    existing_indexes = {index["name"] for index in inspector.get_indexes("pipeline_runs")}
    for index_name, column_name in _INDEXES:
        if index_name not in existing_indexes:
            op.create_index(index_name, "pipeline_runs", [column_name])


def downgrade() -> None:
    """Leave Cognee-owned telemetry intact on application downgrade."""
