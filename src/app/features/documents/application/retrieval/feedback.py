"""Tenant-scoped retrieval feedback capture and review.

Feedback is persisted as append-only audit facts.  Capture never changes an
evaluation gate; a distinct reviewer decision is the only fact that can be
projected into a golden-set candidate by the evaluation adapter.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict
from returns.result import Failure, Success

from app.features.audit.public import ListAuditEntriesInput, RecordAuditEntryInput
from app.features.documents.domain.errors import (
    DocumentConflictError,
    DocumentDatabaseError,
    DocumentNotFoundError,
    DocumentValidationError,
)

if TYPE_CHECKING:
    from app.features.audit.public import AuditReader, AuditRecorder, RecordAuditEntryOutput
    from app.features.documents.domain.errors import DocumentResult


_ENTITY_TYPE = "retrieval_feedback"
_CAPTURED_ACTION = "retrieval_feedback.captured"
_PROMOTED_ACTION = "retrieval_feedback.promoted"
_REJECTED_ACTION = "retrieval_feedback.rejected"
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
    status: Literal["pending_review"] = "pending_review"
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


class RetrievalFeedbackService:
    """Capture feedback candidates and append review decisions."""

    def __init__(self, *, recorder: AuditRecorder, reader: AuditReader) -> None:
        self._recorder = recorder
        self._reader = reader

    async def capture(
        self,
        *,
        tenant_id: str,
        user_id: str,
        allowed_document_ids: tuple[str, ...],
        query: str,
        kind: RetrievalFeedbackKind,
        served_chunk_ids: tuple[str, ...],
        served_document_ids: tuple[str, ...],
        evidence_policy: FeedbackEvidencePolicy,
    ) -> DocumentResult[RetrievalFeedbackSignal]:
        """Persist only the query and identifiers already allowed by the audit contract."""
        allowed = set(allowed_document_ids)
        if any(document_id not in allowed for document_id in served_document_ids):
            return Failure(
                DocumentValidationError(
                    message="Feedback contains an out-of-scope document identifier",
                    details={"field": "served_document_ids"},
                    source="retrieval_feedback",
                )
            )
        if not served_chunk_ids and not served_document_ids:
            return Failure(
                DocumentValidationError(
                    message="Feedback must identify at least one served result",
                    details={"field": "served_identifiers"},
                    source="retrieval_feedback",
                )
            )

        signal = RetrievalFeedbackSignal(
            signal_id=uuid4(),
            kind=kind,
            query=query,
            served_chunk_ids=served_chunk_ids,
            served_document_ids=served_document_ids,
            evidence_policy=evidence_policy,
        )
        result = await self._recorder.record(
            RecordAuditEntryInput(
                entity_type=_ENTITY_TYPE,
                entity_id=str(signal.signal_id),
                action=_CAPTURED_ACTION,
                user_id=user_id,
                metadata_={
                    "tenant_id": tenant_id,
                    "query": query,
                    "kind": kind.value,
                    "served_chunk_ids": list(served_chunk_ids),
                    "served_document_ids": list(served_document_ids),
                    "evidence_policy": evidence_policy,
                },
            )
        )
        if isinstance(result, Failure):
            return Failure(_audit_failure("capture", result.failure().details))
        return Success(signal)

    async def review(
        self,
        *,
        signal_id: UUID,
        tenant_id: str,
        reviewer_id: str,
        decision: RetrievalFeedbackDecision,
        expected_chunk_ids: tuple[str, ...],
        expected_document_ids: tuple[str, ...],
        document_kind: FeedbackDocumentKind | None,
        difficulty: FeedbackDifficulty | None,
        notes: str | None,
        jurisdiction: str | None,
    ) -> DocumentResult[RetrievalFeedbackReview]:
        """Append one review fact; only promotion carries a golden-query projection."""
        listed = await self._reader.list(
            ListAuditEntriesInput(
                entity_type=_ENTITY_TYPE,
                entity_id=str(signal_id),
                limit=20,
            )
        )
        if isinstance(listed, Failure):
            return Failure(_audit_failure("review_read", listed.failure().details))

        entries = listed.unwrap().entries
        capture = next((entry for entry in entries if entry.action == _CAPTURED_ACTION), None)
        if capture is None or capture.metadata_.get("tenant_id") != tenant_id:
            return Failure(
                DocumentNotFoundError(
                    message="Retrieval feedback signal not found",
                    details={"signal_id": str(signal_id)},
                    source="retrieval_feedback",
                )
            )
        if any(entry.action in {_PROMOTED_ACTION, _REJECTED_ACTION} for entry in entries):
            return Failure(
                DocumentConflictError(
                    message="Retrieval feedback signal has already been reviewed",
                    details={"signal_id": str(signal_id)},
                    source="retrieval_feedback",
                )
            )
        missing_expectations = not expected_chunk_ids or not expected_document_ids
        missing_classification = document_kind is None or difficulty is None or notes is None
        if decision is RetrievalFeedbackDecision.PROMOTE and (
            missing_expectations or missing_classification
        ):
            return Failure(
                DocumentValidationError(
                    message="Promotion requires reviewed expectations and classification",
                    details={"signal_id": str(signal_id)},
                    source="retrieval_feedback",
                )
            )

        action = (
            _PROMOTED_ACTION if decision is RetrievalFeedbackDecision.PROMOTE else _REJECTED_ACTION
        )
        metadata: dict[str, object] = {
            "tenant_id": tenant_id,
            "decision": decision.value,
            "provenance_signal_id": str(signal_id),
        }
        if decision is RetrievalFeedbackDecision.PROMOTE:
            metadata["golden_query"] = {
                "query": capture.metadata_["query"],
                "expected_chunk_ids": list(expected_chunk_ids),
                "expected_document_ids": list(expected_document_ids),
                "evidence_policy": capture.metadata_["evidence_policy"],
                "document_kind": document_kind,
                "difficulty": difficulty,
                "notes": notes,
                "jurisdiction": jurisdiction,
            }

        recorded = await self._recorder.record(
            RecordAuditEntryInput(
                entity_type=_ENTITY_TYPE,
                entity_id=str(signal_id),
                action=action,
                user_id=reviewer_id,
                metadata_=metadata,
            )
        )
        if isinstance(recorded, Failure):
            return Failure(_audit_failure("review_write", recorded.failure().details))
        return Success(
            RetrievalFeedbackReview(
                signal_id=signal_id,
                decision=decision,
                status=(
                    "promoted" if decision is RetrievalFeedbackDecision.PROMOTE else "rejected"
                ),
                reviewer_id=reviewer_id,
            )
        )


def _audit_failure(
    operation: str, details: dict[str, object] | None
) -> DocumentDatabaseError:
    return DocumentDatabaseError(
        message="Unable to persist retrieval feedback",
        details={"operation": operation, **(details or {})},
        source="retrieval_feedback",
    )


def is_retrieval_feedback_entry(entry: RecordAuditEntryOutput) -> bool:
    """Public narrow predicate used by the evaluation projection adapter."""
    return entry.entity_type == _ENTITY_TYPE


__all__ = [
    "FeedbackDifficulty",
    "FeedbackDocumentKind",
    "FeedbackEvidencePolicy",
    "RetrievalFeedbackDecision",
    "RetrievalFeedbackKind",
    "RetrievalFeedbackReview",
    "RetrievalFeedbackService",
    "RetrievalFeedbackSignal",
    "is_retrieval_feedback_entry",
]
