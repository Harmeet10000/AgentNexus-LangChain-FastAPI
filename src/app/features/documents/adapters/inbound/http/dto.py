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
from app.features.documents.application.retrieval.queue import (
    QueueKind,
    QueueStatus,
    RetrievalFeedbackQueueItem,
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
    """Capture only against a server-issued, result-specific context."""

    model_config = _READ_MODEL_CONFIG

    capture_token: str = Field(min_length=1, max_length=65536)
    kind: RetrievalFeedbackKind
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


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
    reason: str | None = Field(default=None, min_length=1, max_length=4096)


class RetrievalFeedbackQueueRequest(BaseModel):
    """Strict, bounded filters for a tenant-authorized feedback queue read."""

    model_config = _READ_MODEL_CONFIG

    kind: QueueKind | None = None
    status: QueueStatus | None = None
    captured_from: datetime | None = None
    captured_to: datetime | None = None
    cursor: str | None = Field(default=None, min_length=1, max_length=4096)
    # HTTP query values arrive as strings; Pydantic performs the transport
    # conversion while the bounds and extra-field policy stay strict.
    limit: int = Field(default=50, ge=1, le=100)


class RetrievalFeedbackQueueItemResponse(BaseModel):
    """HTTP allowlist for captured queue data; answer/evidence are absent."""

    model_config = _READ_MODEL_CONFIG

    signal_id: UUID
    kind: QueueKind
    query: str
    served_chunk_ids: tuple[str, ...]
    served_document_ids: tuple[str, ...]
    evidence_policy: FeedbackEvidencePolicy
    captured_at: datetime
    status: QueueStatus

    @classmethod
    def from_queue_item(
        cls, item: RetrievalFeedbackQueueItem
    ) -> "RetrievalFeedbackQueueItemResponse":
        return cls.model_validate(item.model_dump())


class RetrievalFeedbackQueueResponse(BaseModel):
    """One API queue page and its cursor state."""

    model_config = _READ_MODEL_CONFIG

    items: tuple[RetrievalFeedbackQueueItemResponse, ...]
    next_cursor: str | None = Field(serialization_alias="nextCursor")
    has_more: bool = Field(serialization_alias="hasMore")
