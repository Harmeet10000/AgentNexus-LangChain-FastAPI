"""Tenant-scoped retrieval feedback capture and review.

Feedback is persisted as append-only audit facts.  Capture never changes an
evaluation gate; a distinct reviewer decision is the only fact that can be
projected into a golden-set candidate by the evaluation adapter.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict
from returns.result import Failure, Success
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.features.audit.public import ListAuditEntriesInput, RecordAuditEntryInput
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_models import (
    RetrievalFeedbackQueue,
    RetrievalFeedbackTerminalReview,
)
from app.features.documents.domain.errors import (
    DocumentConflictError,
    DocumentDatabaseError,
    DocumentNotFoundError,
    DocumentValidationError,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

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


class RetrievalFeedbackService:
    """Capture feedback candidates and append review decisions."""

    def __init__(
        self, *, recorder: AuditRecorder, reader: AuditReader, session: AsyncSession | None = None
    ) -> None:
        self._recorder = recorder
        self._reader = reader
        self._session = session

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
        idempotency_key: str | None = None,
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

        fingerprint = _capture_fingerprint(
            query=query,
            kind=kind,
            served_chunk_ids=served_chunk_ids,
            served_document_ids=served_document_ids,
            evidence_policy=evidence_policy,
        )
        if idempotency_key is not None and self._session is not None:
            existing = await self._session.scalar(
                select(RetrievalFeedbackQueue).where(
                    RetrievalFeedbackQueue.tenant_id == tenant_id,
                    RetrievalFeedbackQueue.user_id == user_id,
                    RetrievalFeedbackQueue.idempotency_key == idempotency_key,
                )
            )
            if existing is not None:
                return await self._replay_capture(existing, fingerprint)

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
        if self._session is not None:
            try:
                self._session.add(
                    RetrievalFeedbackQueue(
                        signal_id=signal.signal_id,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        captured_at=result.unwrap().created_at,
                        kind=kind.value,
                        status="pending",
                        idempotency_key=idempotency_key,
                        request_fingerprint=fingerprint if idempotency_key is not None else None,
                    )
                )
                await self._session.flush()
            except IntegrityError as exc:
                await self._session.rollback()
                exc.add_note("operation=retrieval_feedback.capture_queue_insert")
                winner = await self._session.scalar(
                    select(RetrievalFeedbackQueue).where(
                        RetrievalFeedbackQueue.tenant_id == tenant_id,
                        RetrievalFeedbackQueue.user_id == user_id,
                        RetrievalFeedbackQueue.idempotency_key == idempotency_key,
                    )
                )
                if winner is not None and winner.request_fingerprint == fingerprint:
                    return await self._replay_capture(winner, fingerprint)
                return Failure(_feedback_conflict("Idempotency key was concurrently used"))
            except SQLAlchemyError as exc:
                await self._session.rollback()
                exc.add_note("operation=retrieval_feedback.capture_queue_insert")
                return Failure(
                    _audit_failure("capture_queue_write", {"error_type": type(exc).__name__})
                )
        return Success(signal)

    async def _replay_capture(
        self,
        queue_item: RetrievalFeedbackQueue,
        fingerprint: str,
    ) -> DocumentResult[RetrievalFeedbackSignal]:
        if queue_item.request_fingerprint != fingerprint:
            return Failure(_feedback_conflict("Idempotency key was reused with another request"))
        listed = await self._reader.list(
            ListAuditEntriesInput(
                entity_type=_ENTITY_TYPE,
                entity_id=str(queue_item.signal_id),
                limit=20,
            )
        )
        if isinstance(listed, Failure):
            return Failure(_audit_failure("capture_replay_read", listed.failure().details))
        fact = next(
            (item for item in listed.unwrap().entries if item.action == _CAPTURED_ACTION), None
        )
        if fact is None:
            return Failure(_audit_failure("capture_replay_missing_fact", None))
        status: Literal["pending_review", "reviewed"] = (
            "pending_review" if queue_item.status == "pending" else "reviewed"
        )
        return Success(_signal_from_fact(fact, status=status))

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
        reason: str | None = None,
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
        if reason is None:
            reason = notes or "Reviewer submitted this decision without an explicit reason."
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
            "reason": reason,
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

        queue_row = None
        if self._session is not None:
            queue_row = await self._session.scalar(
                select(RetrievalFeedbackQueue)
                .where(
                    RetrievalFeedbackQueue.signal_id == signal_id,
                    RetrievalFeedbackQueue.tenant_id == tenant_id,
                )
                .with_for_update()
            )
            if queue_row is None:
                return Failure(
                    DocumentNotFoundError(
                        message="Retrieval feedback signal not found",
                        details={"signal_id": str(signal_id)},
                        source="retrieval_feedback",
                    )
                )
            if queue_row.status != "pending":
                return Failure(
                    _feedback_conflict("Retrieval feedback signal has already been reviewed")
                )
            self._session.add(
                RetrievalFeedbackTerminalReview(
                    signal_id=signal_id,
                    decision=decision.value,
                    reviewer_id=reviewer_id,
                    reason=reason,
                    provenance_signal_id=signal_id,
                    decided_at=datetime.now(UTC),
                )
            )
            queue_row.status = "reviewed"
            try:
                await self._session.flush()
            except IntegrityError as exc:
                await self._session.rollback()
                exc.add_note("operation=retrieval_feedback.review_claim")
                return Failure(
                    _feedback_conflict("Retrieval feedback signal has already been reviewed")
                )
            except SQLAlchemyError as exc:
                await self._session.rollback()
                exc.add_note("operation=retrieval_feedback.review_claim")
                return Failure(_audit_failure("review_claim", {"error_type": type(exc).__name__}))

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


def _audit_failure(operation: str, details: dict[str, object] | None) -> DocumentDatabaseError:
    return DocumentDatabaseError(
        message="Unable to persist retrieval feedback",
        details={"operation": operation, **(details or {})},
        source="retrieval_feedback",
    )


def _capture_fingerprint(
    *,
    query: str,
    kind: RetrievalFeedbackKind,
    served_chunk_ids: tuple[str, ...],
    served_document_ids: tuple[str, ...],
    evidence_policy: FeedbackEvidencePolicy,
) -> str:
    canonical = json.dumps(
        [query, kind.value, served_chunk_ids, served_document_ids, evidence_policy],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _signal_from_fact(
    fact: RecordAuditEntryOutput,
    *,
    status: Literal["pending_review", "reviewed"] = "pending_review",
) -> RetrievalFeedbackSignal:
    chunk_ids = cast("list[object]", fact.metadata_["served_chunk_ids"])
    document_ids = cast("list[object]", fact.metadata_["served_document_ids"])
    evidence_policy = cast("FeedbackEvidencePolicy", fact.metadata_["evidence_policy"])
    return RetrievalFeedbackSignal(
        signal_id=UUID(fact.entity_id),
        status=status,
        kind=RetrievalFeedbackKind(str(fact.metadata_["kind"])),
        query=str(fact.metadata_["query"]),
        served_chunk_ids=tuple(str(value) for value in chunk_ids),
        served_document_ids=tuple(str(value) for value in document_ids),
        evidence_policy=evidence_policy,
    )


def _feedback_conflict(message: str) -> DocumentConflictError:
    return DocumentConflictError(
        message=message,
        details={"operation": "retrieval_feedback"},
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
