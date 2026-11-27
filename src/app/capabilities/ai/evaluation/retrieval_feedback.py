"""Project reviewed retrieval-feedback facts into an evaluation golden set."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from app.capabilities.ai.evaluation.schema import (
    AnnotatorRoles,
    GoldenItemProvenance,
    GoldenQuery,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any

    from app.capabilities.ai.evaluation.schema import GoldenSet
    from app.features.audit.public import RecordAuditEntryOutput


_CAPTURED_ACTION = "retrieval_feedback.captured"
_PROMOTED_ACTION = "retrieval_feedback.promoted"


def promote_reviewed_feedback(
    golden_set: GoldenSet,
    entries: Iterable[RecordAuditEntryOutput],
) -> GoldenSet:
    """Return a new set containing only explicitly promoted feedback.

    The input ``GoldenSet`` is frozen and is never mutated.  Captures without a
    matching promotion fact, and rejected facts, cannot affect the result.
    """
    ordered = tuple(entries)
    captures = {
        entry.entity_id: entry
        for entry in ordered
        if entry.entity_type == "retrieval_feedback" and entry.action == _CAPTURED_ACTION
    }
    existing_case_ids = {query.case_id for query in golden_set.queries if query.case_id}
    promoted: list[GoldenQuery] = []
    for entry in sorted(ordered, key=lambda item: (item.created_at, str(item.id))):
        if entry.entity_type != "retrieval_feedback" or entry.action != _PROMOTED_ACTION:
            continue
        capture = captures.get(entry.entity_id)
        payload = entry.metadata_.get("golden_query")
        if capture is None or not isinstance(payload, dict):
            continue
        case_id = f"direct_answer-feedback-{entry.entity_id}"
        if case_id in existing_case_ids:
            continue
        promoted.append(
            _to_golden_query(case_id, entry.entity_id, cast("dict[str, Any]", payload))
        )
        existing_case_ids.add(case_id)
    if not promoted:
        return golden_set
    return golden_set.model_copy(update={"queries": [*golden_set.queries, *promoted]})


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


__all__ = ["promote_reviewed_feedback"]
