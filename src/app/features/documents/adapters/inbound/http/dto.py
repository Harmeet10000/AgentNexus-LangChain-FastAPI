"""DTOs for unified document deletion."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.features.documents.application.retrieval.feedback import (
    FeedbackDifficulty,
    FeedbackDocumentKind,
    FeedbackEvidencePolicy,
    RetrievalFeedbackDecision,
    RetrievalFeedbackKind,
)

_READ_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


class DocumentDeletionResponse(BaseModel):
    """Content-free receipt for a policy-gated deletion attempt (read model).

    Mirrors the machinery's ``DocumentDeletionOutcome``: the idempotency
    verdict (``deleted`` vs ``already_deleted``), the authenticated actor, and
    per-kind removal counts. No document content survives into this payload —
    the tombstone is the only deletion record the policy retains.
    """

    model_config = _READ_MODEL_CONFIG

    doc_id: str
    tenant_id: str
    outcome: Literal["deleted", "already_deleted"]
    actor_id: str
    removed: dict[str, int] = Field(default_factory=dict)


class DeletionPolicyState(BaseModel):
    """The named deletion-policy constants and whether the gate is open.

    The windows are configuration (``DELETION_SOFT_WINDOW_DAYS`` /
    ``AUDIT_TOMBSTONE_RETENTION_DAYS``), never code literals, so a client can
    see the exact policy a delete decision rides on.
    """

    model_config = _READ_MODEL_CONFIG

    approved: bool
    soft_window_days: int
    tombstone_retention_days: int


class DocumentDeletionStatusResponse(BaseModel):
    """What the deletion machinery tracks for one document (read model).

    Deletion executes synchronously — there is no in-flight state to expose.
    ``deleted`` is the tenant-scoped tombstone's existence; every other
    tombstone field is an honest ``None`` until a tombstone exists, so a
    not-yet-deleted (or unknown) document reads identically and leaks nothing.
    """

    model_config = _READ_MODEL_CONFIG

    doc_id: str
    deleted: bool
    policy_gate: DeletionPolicyState
    event_type: str | None = None
    actor_id: str | None = None
    deleted_at: datetime | None = None
    version_range: list[int] | None = None
    retention_days: int | None = None


class DocumentRecoveryResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    doc_id: str
    tenant_id: str
    outcome: Literal["recovered", "already_recovered"]
    actor_id: str


class RetrievalFeedbackCaptureRequest(BaseModel):
    """Content-bounded console signal; answer text and evidence text are forbidden."""

    model_config = _READ_MODEL_CONFIG

    query: str = Field(min_length=1, max_length=8192)
    kind: RetrievalFeedbackKind
    served_chunk_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    served_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=50)
    evidence_policy: FeedbackEvidencePolicy


class RetrievalFeedbackReviewRequest(BaseModel):
    """Reviewer decision and the expectations required for promotion."""

    model_config = _READ_MODEL_CONFIG

    signal_id: UUID
    decision: RetrievalFeedbackDecision
    expected_chunk_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    expected_document_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=50)
    document_kind: FeedbackDocumentKind | None = None
    difficulty: FeedbackDifficulty | None = None
    notes: str | None = Field(default=None, max_length=4096)
    jurisdiction: str | None = Field(default=None, max_length=128)
