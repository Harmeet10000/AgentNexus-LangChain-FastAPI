from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.capabilities.ai.evaluation.retrieval_feedback import (
    build_retrieval_feedback_refresh_export,
)
from app.capabilities.ai.evaluation.schema import GoldenQuery, GoldenSet
from app.features.audit.application.dto.record import RecordAuditEntryOutput


def _base_set() -> GoldenSet:
    return GoldenSet(
        version="legal_retrieval_v2",
        queries=[
            GoldenQuery(
                query="existing source query",
                expected_chunk_ids=["source-chunk"],
                expected_document_ids=["source-document"],
                document_kind="contracts",
                difficulty="easy",
                notes="checked-in source case",
                awaiting_sme_expansion=False,
            )
        ],
    )


def _capture(signal_id: str, *, tenant_id: str = "tenant-a") -> RecordAuditEntryOutput:
    return RecordAuditEntryOutput(
        id=uuid4(),
        entity_type="retrieval_feedback",
        entity_id=signal_id,
        action="retrieval_feedback.captured",
        user_id="search-user",
        metadata_={
            "tenant_id": tenant_id,
            "query": "candidate query",
            "kind": "rejected",
            "served_chunk_ids": ["served-chunk"],
            "served_document_ids": ["served-document"],
            "evidence_policy": "mechanically_verified",
        },
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )


def _promotion(
    signal_id: str,
    *,
    audit_id=None,
    tenant_id: str = "tenant-a",
    created_at: datetime | None = None,
    decision: str = "promote",
    provenance_signal_id: str | None = None,
    reason: str = "Reviewed against the served evidence.",
) -> RecordAuditEntryOutput:
    return RecordAuditEntryOutput(
        id=audit_id or uuid4(),
        entity_type="retrieval_feedback",
        entity_id=signal_id,
        action=(
            "retrieval_feedback.promoted"
            if decision == "promote"
            else "retrieval_feedback.rejected"
        ),
        user_id="reviewer-a",
        metadata_={
            "tenant_id": tenant_id,
            "decision": decision,
            "provenance_signal_id": provenance_signal_id or signal_id,
            "reason": reason,
            "golden_query": {
                "query": "candidate query",
                "expected_chunk_ids": ["expected-chunk"],
                "expected_document_ids": ["expected-document"],
                "evidence_policy": "mechanically_verified",
                "document_kind": "contracts",
                "difficulty": "medium",
                "notes": "Reviewer accepted this candidate.",
                "jurisdiction": "CA",
            },
        },
        created_at=created_at or datetime(2025, 1, 2, tzinfo=UTC),
    )


def test_refresh_exports_only_valid_promotions_and_preserves_frozen_source() -> None:
    base = _base_set()
    promoted_id = str(uuid4())
    rejected_id = str(uuid4())
    unreviewed_id = str(uuid4())
    wrong_tenant_id = str(uuid4())
    snapshot = (
        _capture(promoted_id),
        _promotion(promoted_id),
        _capture(rejected_id),
        _promotion(rejected_id, decision="reject"),
        _capture(unreviewed_id),
        _capture(wrong_tenant_id),
        _promotion(wrong_tenant_id, tenant_id="tenant-b"),
        _promotion(str(uuid4())),  # A terminal fact without its capture is invalid.
    )

    export = build_retrieval_feedback_refresh_export(
        golden_set=base,
        audit_snapshot=snapshot,
        export_version="operator-run-2025-01",
    )

    assert export.format_version == "retrieval-feedback-export/v1"
    assert export.source_golden_set_version == "legal_retrieval_v2"
    assert export.candidate_set.version == "legal_retrieval_v2+operator-run-2025-01"
    assert export.promoted_case_ids == (f"direct_answer-feedback-{promoted_id}",)
    assert len(export.candidate_set.queries) == 2
    assert base.version == "legal_retrieval_v2"
    assert len(base.queries) == 1
    candidate = export.candidate_set.queries[-1]
    assert candidate.provenance is not None
    assert candidate.provenance.quality_tier == "candidate"
    assert candidate.provenance.human_review_status == "engineer_reviewed"
    assert candidate.provenance.annotators.legal_sme_entailment == "pending-sme"
    assert candidate.case_id == f"direct_answer-feedback-{promoted_id}"


def test_refresh_deduplicates_case_ids_and_snapshot_digest_is_order_independent() -> None:
    base = _base_set()
    signal_id = str(uuid4())
    capture = _capture(signal_id)
    first_promotion = _promotion(
        signal_id,
        audit_id=UUID(int=11),
        created_at=datetime(2025, 1, 2, tzinfo=UTC),
        reason="First immutable reviewer fact.",
    )
    later_duplicate = _promotion(
        signal_id,
        audit_id=UUID(int=12),
        created_at=datetime(2025, 1, 2, tzinfo=UTC) + timedelta(seconds=1),
        reason="Duplicate must not produce another case.",
    )
    snapshot = (capture, later_duplicate, first_promotion)

    forward = build_retrieval_feedback_refresh_export(
        golden_set=base,
        audit_snapshot=snapshot,
        export_version="refresh-v1",
    )
    reverse = build_retrieval_feedback_refresh_export(
        golden_set=base,
        audit_snapshot=tuple(reversed(snapshot)),
        export_version="refresh-v1",
    )

    assert forward.promoted_case_ids == (f"direct_answer-feedback-{signal_id}",)
    assert len(forward.candidate_set.queries) == 2
    assert forward.source_snapshot_sha256 == reverse.source_snapshot_sha256
    assert forward.candidate_set.queries[-1].notes.endswith(signal_id + "]")


def test_invalid_promotion_provenance_is_not_projected() -> None:
    base = _base_set()
    signal_id = str(uuid4())
    export = build_retrieval_feedback_refresh_export(
        golden_set=base,
        audit_snapshot=(
            _capture(signal_id),
            _promotion(signal_id, provenance_signal_id=str(uuid4())),
        ),
        export_version="refresh-v1",
    )

    assert export.promoted_case_ids == ()
    assert export.candidate_set.queries == base.queries
