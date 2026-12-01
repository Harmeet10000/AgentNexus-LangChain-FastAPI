from pathlib import Path

import pytest
from returns.result import Success

from app.capabilities.ai.evaluation.schema import (
    GoldenProvenanceManifest,
    GoldenSetProvenanceError,
    load_golden_set,
    load_validated_golden_set,
    manifest_path_for,
    validate_golden_set,
)

SEED_PILOT = Path("evals/golden/legal_retrieval_seed_pilot_v1.jsonl")


@pytest.mark.asyncio
async def test_seed_golden_set_is_valid_and_covers_all_families() -> None:
    path = Path("evals/golden/legal_retrieval_v1.jsonl")

    result = await load_golden_set(path)

    assert isinstance(result, Success)
    golden_set = result.unwrap()
    assert golden_set.version == "legal_retrieval_v1"
    assert {query.document_kind for query in golden_set.queries} == {
        "contracts",
        "statutes",
        "judgments",
        "filings",
    }
    assert all(query.awaiting_sme_expansion for query in golden_set.queries)


@pytest.mark.asyncio
async def test_seed_pilot_keeps_candidate_labels_and_corpus_bounded_abstentions() -> None:
    manifest = GoldenProvenanceManifest.model_validate_json(
        manifest_path_for(SEED_PILOT).read_text(encoding="utf-8")
    )
    result = await load_validated_golden_set(SEED_PILOT)

    assert isinstance(result, Success)
    golden_set = result.unwrap()
    assert golden_set.version == "legal_retrieval_seed_pilot_v1"
    assert len(golden_set.queries) == 4
    assert manifest.sme_requirements is not None
    assert manifest.sme_requirements.adjudication_status == "pending_sme"
    assert manifest.sme_requirements.named_adjudicator is None
    assert all(
        query.awaiting_sme_expansion
        and query.provenance is not None
        and query.provenance.quality_tier == "candidate"
        and query.provenance.human_review_status == "pending"
        and query.provenance.adjudication is not None
        and query.provenance.adjudication.status == "pending_sme"
        and query.provenance.adjudication.adjudicator is None
        for query in golden_set.queries
    )
    assert {
        (
            query.document_kind,
            query.expected_evidence_status,
            query.expected_abstention,
            tuple(query.expected_chunk_ids),
            tuple(query.expected_document_ids),
        )
        for query in golden_set.queries
    } == {
        ("contracts", "ok", False, ("SRC-01:p116:c04",), ("SRC-01",)),
        (
            "statutes",
            "ok",
            False,
            ("SYN-01:p1:c03", "SYN-01:p1:c04", "SYN-01:p1:c05"),
            ("SYN-01",),
        ),
        ("judgments", "no_evidence", True, (), ()),
        ("filings", "no_evidence", True, (), ()),
    }


@pytest.mark.asyncio
async def test_seed_pilot_cannot_promote_a_pending_sme_row_to_release() -> None:
    result = await load_validated_golden_set(SEED_PILOT)
    assert isinstance(result, Success)
    golden_set = result.unwrap()
    row = golden_set.queries[0]
    assert row.provenance is not None
    provenance = row.provenance.model_copy(
        update={"quality_tier": "release", "human_review_status": "engineer_reviewed"}
    )
    promoted = row.model_copy(update={"provenance": provenance})
    attempted_release = golden_set.model_copy(
        update={"queries": [promoted, *golden_set.queries[1:]]}
    )

    with pytest.raises(
        GoldenSetProvenanceError, match="release-quality case requires adjudication status"
    ):
        validate_golden_set(attempted_release)
