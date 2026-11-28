"""Narrow persistence projection for retrieval feedback coordination."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, Index, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column

from database.base import Base


class RetrievalFeedbackQueue(Base):
    """Tenant-keyed index; content remains in the immutable audit fact."""

    __tablename__ = "retrieval_feedback_queue"
    __table_args__ = (
        Index("ix_retrieval_feedback_queue_order", "tenant_id", "captured_at", "signal_id"),
        UniqueConstraint(
            "tenant_id", "user_id", "idempotency_key", name="uq_feedback_capture_idempotency"
        ),
    )

    signal_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(255), nullable=False)
    user_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    request_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)


class RetrievalFeedbackTerminalReview(Base):
    """Unique terminal decision slot used to serialize reviewer races."""

    __tablename__ = "retrieval_feedback_terminal_reviews"

    signal_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    reviewer_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reason: Mapped[str | None] = mapped_column(String(4096), nullable=True)
    provenance_signal_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
