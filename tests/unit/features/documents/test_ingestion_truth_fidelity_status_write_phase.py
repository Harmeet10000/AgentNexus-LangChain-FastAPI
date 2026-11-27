"""Status surfacing: persisted truth decodes round-trip; write-phase failures are honest."""

from __future__ import annotations

import pytest

from app.capabilities.extraction.langextract.service import ExtractionSucceeded
from app.features.documents.application.commands import upload_document as document_ingest
from app.features.documents.application.commands.upload_document import (
    _write_extracted_clause_episodes,
)
from app.features.documents.domain.fidelity import (
    ChunkPlausibilityVerdict,
    GraphRelationshipsStatus,
)


class _SucceedingWriter:
    async def write_clause_episode(self, clause_text: str, metadata: object) -> str:
        del clause_text, metadata
        return "episode-1"


class _Idempotency:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}

    async def get(self, key: str) -> object | None:
        return self.values.get(key)

    async def set(self, key: str, result: object, **_kwargs: object) -> None:
        self.values[key] = result


def test_status_response_decodes_persisted_truth() -> None:
    from app.features.documents.application.commands.upload_document import (
        _fidelity_metrics_from_metadata,
        _relationship_state_from_metadata,
    )

    metadata = {
        "graph_relationships": {
            "status": "skipped_not_implemented",
            "reason": "relationship_extraction_not_implemented",
            "relationships_attempted": 0,
            "relationships_succeeded": 0,
        },
        "fidelity": {
            "fidelity_schema_version": "fidelity_v1",
            "source_coverage_ratio": 0.9,
            "chunk_plausibility": {"verdict": "plausible", "chunk_count": 3},
        },
    }
    state = _relationship_state_from_metadata(metadata)
    assert state is not None
    assert state.status is GraphRelationshipsStatus.SKIPPED_NOT_IMPLEMENTED
    fidelity = _fidelity_metrics_from_metadata(metadata)
    assert fidelity is not None
    assert fidelity.source_coverage_ratio == pytest.approx(0.9)
    assert fidelity.chunk_plausibility.verdict is ChunkPlausibilityVerdict.PLAUSIBLE


def test_status_response_returns_none_for_absent_or_invalid_metadata() -> None:
    from app.features.documents.application.commands.upload_document import (
        _fidelity_metrics_from_metadata,
        _relationship_state_from_metadata,
    )

    assert _relationship_state_from_metadata({}) is None
    assert _fidelity_metrics_from_metadata({"fidelity": "garbage"}) is None
    assert _relationship_state_from_metadata({"graph_relationships": {"status": 1}}) is None


async def test_failed_edge_write_fails_the_write_phase() -> None:
    """A graph outage failing an edge write must fail the phase.

    Clause-only success would leave a complete checkpoint that hides
    permanently-missing relationships; deterministic edge ids make the
    retry's rewrites idempotent.
    """
    import langextract as lx

    from app.capabilities.extraction.langextract.relationships import RelationshipPassResult
    from app.features.agent_saul.domain.state import (
        Citation,
        LegalRelationship,
        RelationshipType,
    )

    extraction = lx.data.Extraction(
        extraction_class="payment",
        extraction_text="Payment is due.",
        char_interval=lx.data.CharInterval(start_pos=0, end_pos=15),
    )
    outcome = ExtractionSucceeded(
        documents=(lx.data.AnnotatedDocument(text="Payment is due.", extractions=[extraction]),)
    )
    segments = document_ingest._extract_clause_segments(outcome, document_id="doc-1")
    edges = [
        LegalRelationship(
            edge_id="edge-1",
            from_node="Acme Corp",
            relationship=RelationshipType.OBLIGES,
            to_node="GlobalTech Ltd",
            clause_id="2.1",
            citation=Citation(claim="test", source="clause 2.1", confidence=0.9),
            contract_index=0,
        )
    ]

    class _ClauseOkEdgeFailsWriter:
        async def write_clause_episode(self, clause_text: str, metadata: object) -> str:
            del clause_text, metadata
            return "episode-1"

        async def write_relationship_edge(self, edge: object) -> str:
            del edge
            message = "graph down"
            raise RuntimeError(message)

    result = await _write_extracted_clause_episodes(
        segments=segments,
        relationships=edges,
        edge_spans={},
        relationship_pass=RelationshipPassResult(
            ran=True,
            budget=ExtractionSucceeded(documents=()).budget,
        ),
        graph_writer=_ClauseOkEdgeFailsWriter(),
        idempotency=_Idempotency(),
        document_id="doc-1",
        user_id="tenant-1",
        jurisdiction="India",
        document_type="contract",
    )
    assert result.success is False
    assert result.relationships.status is GraphRelationshipsStatus.FAILED


async def test_provider_failure_fails_the_write_phase_for_retry() -> None:
    """A relationship provider outage must not complete the checkpoint.

    The write results are empty when the provider fails; only the FAILED
    relationship state carries the truth, so the phase success must consult
    it — otherwise later attempts skip the missing edges forever.
    """
    import langextract as lx

    from app.capabilities.extraction.langextract.relationships import RelationshipPassResult

    extraction = lx.data.Extraction(
        extraction_class="payment",
        extraction_text="Payment is due.",
        char_interval=lx.data.CharInterval(start_pos=0, end_pos=15),
    )
    outcome = ExtractionSucceeded(
        documents=(lx.data.AnnotatedDocument(text="Payment is due.", extractions=[extraction]),)
    )
    segments = document_ingest._extract_clause_segments(outcome, document_id="doc-1")
    result = await _write_extracted_clause_episodes(
        segments=segments,
        relationships=[],
        edge_spans={},
        relationship_pass=RelationshipPassResult(
            ran=True,
            provider_error="provider_unavailable",
            budget=ExtractionSucceeded(documents=()).budget,
        ),
        graph_writer=_SucceedingWriter(),
        idempotency=_Idempotency(),
        document_id="doc-1",
        user_id="tenant-1",
        jurisdiction="India",
        document_type="contract",
    )
    assert result.success is False
    assert result.relationships.status is GraphRelationshipsStatus.FAILED
