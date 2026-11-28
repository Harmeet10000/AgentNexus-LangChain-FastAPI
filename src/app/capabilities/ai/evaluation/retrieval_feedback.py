"""Project reviewed retrieval-feedback facts into an evaluation golden set."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import select

from app.capabilities.ai.evaluation.schema import (
    AnnotatorRoles,
    GoldenItemProvenance,
    GoldenQuery,
    GoldenSet,
)
from app.features.audit.adapters.outbound.postgres.models import AuditLog
from app.features.audit.application.dto.record import RecordAuditEntryOutput

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

_CAPTURED_ACTION = "retrieval_feedback.captured"
_PROMOTED_ACTION = "retrieval_feedback.promoted"
_REJECTED_ACTION = "retrieval_feedback.rejected"


class RetrievalFeedbackRefreshExport(BaseModel):
    """Versioned, immutable evaluation input produced from one audit snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal["retrieval-feedback-export/v1"] = "retrieval-feedback-export/v1"
    export_version: str
    source_snapshot_sha256: str
    source_golden_set_version: str
    candidate_set: GoldenSet
    promoted_case_ids: tuple[str, ...]


def promote_reviewed_feedback(
    golden_set: GoldenSet,
    entries: Iterable[RecordAuditEntryOutput],
) -> GoldenSet:
    """Return a new set containing only explicitly promoted feedback.

    The input ``GoldenSet`` is frozen and is never mutated.  Captures without a
    matching promotion fact, and rejected facts, cannot affect the result.
    """
    ordered = tuple(entries)
    captures = _capture_facts(ordered)
    existing_case_ids = {query.case_id for query in golden_set.queries if query.case_id}
    promoted: list[GoldenQuery] = []
    for entry in sorted(ordered, key=lambda item: (item.created_at, str(item.id))):
        if not _valid_promotion(entry, captures.get(entry.entity_id)):
            continue
        payload = entry.metadata_.get("golden_query")
        if not isinstance(payload, dict):
            continue
        case_id = f"direct_answer-feedback-{entry.entity_id}"
        if case_id in existing_case_ids:
            continue
        try:
            promoted.append(
                _to_golden_query(case_id, entry.entity_id, cast("dict[str, Any]", payload))
            )
        except (KeyError, TypeError, ValueError, ValidationError):
            continue
        existing_case_ids.add(case_id)
    if not promoted:
        return golden_set
    return golden_set.model_copy(update={"queries": [*golden_set.queries, *promoted]})


def build_retrieval_feedback_refresh_export(
    *,
    golden_set: GoldenSet,
    audit_snapshot: tuple[RecordAuditEntryOutput, ...],
    export_version: str,
) -> RetrievalFeedbackRefreshExport:
    """Build a reproducible candidate input without mutating gates or source data.

    ``audit_snapshot`` must be collected in one database snapshot by the caller;
    this pure projection pins its identity and never writes the checked-in set.
    """
    if not export_version.strip():
        error_message = "export_version must not be blank"
        raise ValueError(error_message)
    candidate_set = promote_reviewed_feedback(golden_set, audit_snapshot)
    case_ids = tuple(
        sorted(
            query.case_id
            for query in candidate_set.queries
            if query.case_id is not None and query.case_id.startswith("direct_answer-feedback-")
        )
    )
    candidate_set = candidate_set.model_copy(
        update={"version": f"{golden_set.version}+{export_version}"}
    )
    return RetrievalFeedbackRefreshExport(
        export_version=export_version,
        source_snapshot_sha256=_snapshot_digest(audit_snapshot),
        source_golden_set_version=golden_set.version,
        candidate_set=candidate_set,
        promoted_case_ids=case_ids,
    )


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


def _capture_facts(
    entries: tuple[RecordAuditEntryOutput, ...],
) -> dict[str, RecordAuditEntryOutput]:
    captures: dict[str, RecordAuditEntryOutput] = {}
    for entry in sorted(entries, key=lambda item: (item.created_at, str(item.id))):
        if entry.entity_type == "retrieval_feedback" and entry.action == _CAPTURED_ACTION:
            captures.setdefault(entry.entity_id, entry)
    return captures


def _valid_promotion(
    entry: RecordAuditEntryOutput,
    capture: RecordAuditEntryOutput | None,
) -> bool:
    if (
        capture is None
        or entry.entity_type != "retrieval_feedback"
        or entry.action != _PROMOTED_ACTION
        or not entry.user_id
    ):
        return False
    metadata = entry.metadata_
    payload = metadata.get("golden_query")
    tenant_id = metadata.get("tenant_id")
    reason = metadata.get("reason")
    if metadata.get("decision") != "promote":
        return False
    if metadata.get("provenance_signal_id") != entry.entity_id:
        return False
    if not isinstance(tenant_id, str) or not tenant_id:
        return False
    if tenant_id != capture.metadata_.get("tenant_id"):
        return False
    if not isinstance(reason, str) or not reason.strip() or not isinstance(payload, dict):
        return False
    return (
        payload.get("query") == capture.metadata_.get("query")
        and payload.get("evidence_policy") == capture.metadata_.get("evidence_policy")
        and bool(payload.get("expected_chunk_ids"))
        and bool(payload.get("expected_document_ids"))
        and bool(payload.get("notes"))
    )


def _snapshot_digest(entries: tuple[RecordAuditEntryOutput, ...]) -> str:
    facts = [
        [
            str(entry.id),
            entry.entity_type,
            entry.entity_id,
            entry.action,
            entry.created_at.astimezone(UTC).isoformat(),
        ]
        for entry in sorted(entries, key=lambda item: (item.created_at, str(item.id)))
        if entry.entity_type == "retrieval_feedback"
        and entry.action in {_CAPTURED_ACTION, _PROMOTED_ACTION, _REJECTED_ACTION}
    ]
    return hashlib.sha256(json.dumps(facts, separators=(",", ":")).encode()).hexdigest()


def _to_golden_query(case_id: str, signal_id: str, payload: dict[str, Any]) -> GoldenQuery:
    return GoldenQuery(
        query=str(payload["query"]),
        expected_chunk_ids=[str(value) for value in payload["expected_chunk_ids"]],
        expected_document_ids=[str(value) for value in payload["expected_document_ids"]],
        jurisdiction=(str(payload["jurisdiction"]) if payload.get("jurisdiction") else None),
        document_kind=payload["document_kind"],
        difficulty=payload["difficulty"],
        notes=f"{payload['notes']} [feedback provenance: {signal_id}]",
        awaiting_sme_expansion=False,
        case_type="direct_answer",
        case_id=case_id,
        measurement_family="retrieval",
        grader="deterministic",
        expected_evidence_policy=payload["evidence_policy"],
        provenance=GoldenItemProvenance(
            source_type="synthetic",
            source_reference=f"retrieval-feedback:{signal_id}",
            permission_status="synthetic_owned",
            license_terms_status="not_required",
            is_public=False,
            is_synthetic=True,
            human_review_status="engineer_reviewed",
            annotators=AnnotatorRoles(
                engineer_relevance="retrieval-feedback-reviewer",
                legal_sme_entailment="pending-sme",
            ),
            quality_tier="candidate",
        ),
    )


__all__ = [
    "RetrievalFeedbackRefreshExport",
    "build_retrieval_feedback_refresh_export",
    "load_retrieval_feedback_audit_snapshot",
    "promote_reviewed_feedback",
]
