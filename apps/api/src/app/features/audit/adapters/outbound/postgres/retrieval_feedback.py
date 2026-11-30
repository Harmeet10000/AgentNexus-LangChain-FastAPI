"""Postgres snapshot adapter for retrieval-feedback evaluation refreshes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from app.features.audit.application.dto.record import RecordAuditEntryOutput

from .models import AuditLog

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


_CAPTURED_ACTION = "retrieval_feedback.captured"
_PROMOTED_ACTION = "retrieval_feedback.promoted"
_REJECTED_ACTION = "retrieval_feedback.rejected"


async def load_retrieval_feedback_audit_snapshot(
    session: AsyncSession,
) -> tuple[RecordAuditEntryOutput, ...]:
    """Read feedback audit facts in one statement-level MVCC snapshot."""
    rows = (
        (
            await session.execute(
                select(AuditLog)
                .where(
                    AuditLog.entity_type == "retrieval_feedback",
                    AuditLog.action.in_((_CAPTURED_ACTION, _PROMOTED_ACTION, _REJECTED_ACTION)),
                )
                .order_by(AuditLog.created_at.asc(), AuditLog.id.asc())
            )
        )
        .scalars()
        .all()
    )
    return tuple(
        RecordAuditEntryOutput(
            id=row.id,
            entity_type=row.entity_type,
            entity_id=row.entity_id,
            action=row.action,
            user_id=row.user_id,
            ip_address=row.ip_address,
            user_agent=row.user_agent,
            changes=dict(row.changes),
            metadata_=dict(row.metadata_),
            created_at=row.created_at,
        )
        for row in rows
    )


__all__ = ["load_retrieval_feedback_audit_snapshot"]
