"""Deterministically rebuild the narrow feedback projection from audit facts."""

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.audit.adapters.outbound.postgres.models import AuditLog

from .retrieval_feedback_models import RetrievalFeedbackQueue, RetrievalFeedbackTerminalReview


async def reconcile_retrieval_feedback_projection(session: AsyncSession) -> int:
    """Idempotently repair queue rows and terminal state from immutable audit facts.

    Capture payload stays in ``audit_logs``. Legacy idempotency values remain
    NULL, and when legacy history contains multiple terminal facts the earliest
    audit fact is the deterministic winner.
    """
    captures = (
        await session.execute(
            select(AuditLog)
            .where(
                AuditLog.entity_type == "retrieval_feedback",
                AuditLog.action == "retrieval_feedback.captured",
                AuditLog.metadata_.has_key("tenant_id"),
                AuditLog.metadata_.has_key("kind"),
            )
            .order_by(AuditLog.created_at, AuditLog.id)
        )
    ).scalars()
    count = 0
    for fact in captures:
        signal_id = fact.entity_id
        await session.execute(
            insert(RetrievalFeedbackQueue)
            .values(
                signal_id=signal_id,
                tenant_id=fact.metadata_["tenant_id"],
                user_id=fact.user_id,
                captured_at=fact.created_at,
                kind=fact.metadata_["kind"],
                status="pending",
            )
            .on_conflict_do_nothing(index_elements=[RetrievalFeedbackQueue.signal_id])
        )
        count += 1

    reviews = (
        await session.execute(
            select(AuditLog)
            .where(
                AuditLog.entity_type == "retrieval_feedback",
                AuditLog.action.in_(("retrieval_feedback.promoted", "retrieval_feedback.rejected")),
            )
            .order_by(AuditLog.created_at, AuditLog.id)
        )
    ).scalars()
    for fact in reviews:
        signal_id = fact.entity_id
        if not signal_id:
            continue
        decision = "promote" if fact.action.endswith("promoted") else "reject"
        await session.execute(
            insert(RetrievalFeedbackTerminalReview)
            .values(
                signal_id=signal_id,
                decision=decision,
                reviewer_id=fact.user_id,
                reason=fact.metadata_.get("reason"),
                provenance_signal_id=fact.metadata_.get("provenance_signal_id", signal_id),
                decided_at=fact.created_at,
            )
            .on_conflict_do_nothing(index_elements=[RetrievalFeedbackTerminalReview.signal_id])
        )
        count += 1

    await session.execute(
        update(RetrievalFeedbackQueue)
        .where(
            RetrievalFeedbackQueue.signal_id.in_(select(RetrievalFeedbackTerminalReview.signal_id))
        )
        .values(status="reviewed")
    )
    await session.flush()
    return count
