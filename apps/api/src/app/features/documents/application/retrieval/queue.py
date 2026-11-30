"""Application contracts for retrieval-feedback queue reads."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

type QueueStatus = Literal["pending", "reviewed"]
type QueueKind = Literal["accepted", "rejected", "citation_clicked"]
type EvidencePolicy = Literal["mechanically_verified", "graph_indexed_only"]


class RetrievalFeedbackQueueItem(BaseModel):
    """The content-bounded fields permitted in the review queue."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    signal_id: UUID
    captured_at: datetime
    kind: QueueKind
    status: QueueStatus
    query: str
    served_chunk_ids: tuple[str, ...]
    served_document_ids: tuple[str, ...]
    evidence_policy: EvidencePolicy


class RetrievalFeedbackQueuePage(BaseModel):
    """One stable page and the opaque cursor for its successor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[RetrievalFeedbackQueueItem, ...]
    next_cursor: str | None


__all__ = [
    "EvidencePolicy",
    "QueueKind",
    "QueueStatus",
    "RetrievalFeedbackQueueItem",
    "RetrievalFeedbackQueuePage",
]
