"""Application contracts for tenant-scoped retrieval feedback."""

from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True)


class RetrievalFeedbackKind(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CITATION_CLICKED = "citation_clicked"


class RetrievalFeedbackDecision(StrEnum):
    PROMOTE = "promote"
    REJECT = "reject"


type FeedbackEvidencePolicy = Literal["mechanically_verified", "graph_indexed_only"]
type FeedbackDocumentKind = Literal["contracts", "filings", "judgments", "statutes"]
type FeedbackDifficulty = Literal["easy", "medium", "hard"]


class RetrievalFeedbackSignal(BaseModel):
    """Content-bounded receipt for one captured signal."""

    model_config = _MODEL_CONFIG

    signal_id: UUID
    status: Literal["pending_review", "reviewed"] = "pending_review"
    kind: RetrievalFeedbackKind
    query: str
    served_chunk_ids: tuple[str, ...]
    served_document_ids: tuple[str, ...]
    evidence_policy: FeedbackEvidencePolicy


class RetrievalFeedbackReview(BaseModel):
    """Immutable receipt for a human review decision."""

    model_config = _MODEL_CONFIG

    signal_id: UUID
    decision: RetrievalFeedbackDecision
    status: Literal["promoted", "rejected"]
    reviewer_id: str


__all__ = [
    "FeedbackDifficulty",
    "FeedbackDocumentKind",
    "FeedbackEvidencePolicy",
    "RetrievalFeedbackDecision",
    "RetrievalFeedbackKind",
    "RetrievalFeedbackReview",
    "RetrievalFeedbackSignal",
]
