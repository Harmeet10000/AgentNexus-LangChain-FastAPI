"""Ingestion truthfulness tests: relationship-phase states and fidelity metrics.

Regression net for the ``all([])`` vacuity defect: a relationship phase that
never ran must surface as ``skipped_not_implemented``/``not_attempted`` — never
as success.  Also covers the persisted fidelity metrics, their explicit
unavailable states, and the zero-chunk untruthful-success detection.

Sibling modules split the remaining concerns by domain:
``test_ingestion_truth_fidelity_clause_identity.py``,
``test_ingestion_truth_fidelity_source_coverage.py``,
``test_ingestion_truth_fidelity_table_preservation.py``,
``test_ingestion_truth_fidelity_plausibility.py``,
``test_ingestion_truth_fidelity_degradation_warnings.py``,
``test_ingestion_truth_fidelity_checkpoint_reuse.py``,
``test_ingestion_truth_fidelity_status_write_phase.py`` and
``test_ingestion_truth_fidelity_checkpoint_retry.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import langextract as lx
from returns.result import Success

from app.capabilities.extraction.langextract.service import (
    AsyncExtractionService,
    ExtractionSucceeded,
)
from app.features.documents.application.commands import upload_document as document_ingest
from app.features.documents.application.commands.upload_document import (
    _write_extracted_clause_episodes,
    process_document_ingestion,
)
from app.features.documents.application.ingestion.chunking.classification import (
    ClassifiedDocument,
    ParsedDocument,
    PreparedChunk,
)
from app.features.documents.application.ingestion.dto import IngestionJob
from app.features.documents.domain.fidelity import (
    GraphRelationshipsState,
    GraphRelationshipsStatus,
    aggregate_relationship_states,
)

if TYPE_CHECKING:
    from typing import Any

    from app.capabilities.extraction.langextract.service import ExtractionRequest


# ---------------------------------------------------------------------------
# Fakes


class _ObjectStore:
    async def get_object(self, *, key: str) -> Success[bytes]:
        del key
        return Success(b"fixture")


class _Repo:
    def __init__(self) -> None:
        self.status_calls: list[dict[str, Any]] = []
        self.chunk_rows: list[dict[str, Any]] = []

    async def update_document_status(self, **kwargs: Any) -> Success[None]:
        self.status_calls.append(kwargs)
        return Success(None)

    async def store_chunks(self, command: object) -> Success[None]:
        self.chunk_rows = list(cast("Any", command).chunks)
        return Success(None)


def _job() -> IngestionJob:
    return IngestionJob(
        document_id="00000000-0000-0000-0000-000000000001",
        user_id="tenant-1",
        tenant_id="personal:tenant-1",
        filename="fixture.md",
        content_type="text/markdown",
        object_uri="s3://bucket/fixture.md",
    )


def _markdown() -> str:
    return "# Terms\n\nPayment is due in thirty days.\n\nTermination requires notice."


def _chunk(content: str, index: int = 0) -> PreparedChunk:
    return PreparedChunk(chunk_index=index, chunk_kind="generic", content=content)


async def _run_ingestion(
    monkeypatch: Any,
    provider: object,
    *,
    graph_writer: object | None = None,
    idempotency: object | None = None,
    chunks: list[PreparedChunk] | None = None,
) -> tuple[_Repo, Any]:
    repo = _Repo()

    async def parse_document(**_kwargs: object) -> ParsedDocument:
        return ParsedDocument(title="Fixture", markdown=_markdown(), page_count=1)

    async def segment_chunks(
        **_kwargs: object,
    ) -> tuple[list[PreparedChunk], list[object]]:
        return list(
            chunks if chunks is not None else [_chunk("Payment is due in thirty days.")]
        ), []

    async def embed_chunks(**kwargs: object) -> list[dict[str, object]]:
        outcome = cast("Any", kwargs["extraction_outcome"])
        return [
            {
                "id": f"10000000-0000-0000-0000-00000000000{index}",
                "chunk_index": index,
                "custom_metadata": document_ingest._extraction_metadata(outcome),
            }
            for index in range(len(cast("Any", kwargs["chunks"])))
        ]

    class RecordingProvider:
        def extract(self, request: ExtractionRequest) -> tuple[lx.data.AnnotatedDocument, ...]:
            del request
            return cast("Any", provider)()

    monkeypatch.setattr(document_ingest, "parse_document", parse_document)
    monkeypatch.setattr(
        document_ingest,
        "classify_document",
        lambda **_kwargs: ClassifiedDocument(document_kind="generic"),
    )
    monkeypatch.setattr(document_ingest, "segment_chunks", segment_chunks)
    monkeypatch.setattr(document_ingest, "_embed_chunks", embed_chunks)

    runtime = SimpleNamespace(
        object_store=_ObjectStore(),
        repo=repo,
        graphiti=None,
        llm=object(),
        extraction=AsyncExtractionService(RecordingProvider()),
        graph_writer=graph_writer,
        idempotency=idempotency,
    )
    result = await process_document_ingestion(job=_job(), runtime=cast("Any", runtime))
    return repo, result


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


# ---------------------------------------------------------------------------
# Relationship-phase truth through the pipeline


async def test_relationship_phase_reports_succeeded_with_zero_valid_edges(
    monkeypatch: Any,
) -> None:
    """A pass that ran and found no valid edges is succeeded-with-zero, not a skip.

    The hermetic provider emits only a pass-1-style clause extraction, so the
    second pass runs, finds no ``relationship``-class candidates, and the
    persisted truth is a real success over zero attempted writes.
    """
    extraction = lx.data.Extraction(
        extraction_class="payment",
        extraction_text="Payment is due in thirty days.",
        char_interval=lx.data.CharInterval(start_pos=14, end_pos=44),
        attributes={"clause_id": "4.1"},
    )

    def extract() -> tuple[lx.data.AnnotatedDocument, ...]:
        return (lx.data.AnnotatedDocument(text=_markdown(), extractions=[extraction]),)

    repo, result = await _run_ingestion(
        monkeypatch,
        extract,
        graph_writer=_SucceedingWriter(),
        idempotency=_Idempotency(),
    )

    assert result.unwrap()["graph_relationships_status"] == "succeeded"
    for status_call in repo.status_calls:
        if "metadata_" not in status_call or "graph_relationships" not in status_call.get(
            "metadata_", {}
        ):
            continue
        persisted = status_call["metadata_"]["graph_relationships"]
        assert persisted["status"] == "succeeded"
        assert persisted["relationships_attempted"] == 0
        assert persisted["relationships_succeeded"] == 0


async def test_relationship_phase_not_attempted_without_segments(
    monkeypatch: Any,
) -> None:
    repo, result = await _run_ingestion(monkeypatch, lambda: ())

    assert result.unwrap()["graph_relationships_status"] == "not_attempted"
    persisted = repo.status_calls[-1]["metadata_"]["graph_relationships"]
    assert persisted["status"] == "not_attempted"


async def test_zero_chunks_for_non_empty_document_is_not_a_success(
    monkeypatch: Any,
) -> None:
    """Untruthful-success fixture: empty chunk output must degrade, not complete."""
    repo, result = await _run_ingestion(monkeypatch, lambda: (), chunks=[])

    payload = result.unwrap()
    assert payload["status"] == "completed_with_warnings"
    fidelity = repo.status_calls[-1]["metadata_"]["fidelity"]
    assert fidelity["chunk_plausibility"]["verdict"] == "implausible"
    assert "zero chunks" in fidelity["chunk_plausibility"]["reason"]
    # Fidelity arrives only after chunking; the pre-chunking checkpoint must not
    # pretend it exists yet.
    assert "fidelity" not in repo.status_calls[0]["metadata_"]


async def test_write_phase_reports_succeeded_zero_edge_pass_with_clause_counts() -> None:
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
            budget=outcome.budget,
        ),
        graph_writer=_SucceedingWriter(),
        idempotency=_Idempotency(),
        document_id="doc-1",
        user_id="tenant-1",
        jurisdiction="India",
        document_type="contract",
    )
    assert result.success is True
    assert result.clause_writes_attempted == 1
    assert result.clause_writes_succeeded == 1
    assert result.relationships.status is GraphRelationshipsStatus.SUCCEEDED
    assert result.relationships.relationships_attempted == 0


async def test_provider_error_on_ran_pass_is_failed_not_succeeded() -> None:
    """A provider outage must surface as FAILED, never succeeded-with-zero.

    ``run_relationship_pass`` returns ``ran=True`` WITH ``provider_error`` on
    provider failure; the empty write results must not collapse into a
    successful pass with zero edges.
    """
    from app.capabilities.extraction.langextract.relationships import RelationshipPassResult

    extraction = lx.data.Extraction(
        extraction_class="payment",
        extraction_text="Payment is due.",
        char_interval=lx.data.CharInterval(start_pos=0, end_pos=15),
    )
    outcome = ExtractionSucceeded(
        documents=(lx.data.AnnotatedDocument(text="Payment is due.", extractions=[extraction]),)
    )
    result = await _write_extracted_clause_episodes(
        segments=document_ingest._extract_clause_segments(outcome, document_id="doc-1"),
        relationships=[],
        edge_spans={},
        relationship_pass=RelationshipPassResult(
            ran=True,
            provider_error="provider_error",
            budget=outcome.budget,
        ),
        graph_writer=_SucceedingWriter(),
        idempotency=_Idempotency(),
        document_id="doc-1",
        user_id="tenant-1",
        jurisdiction="India",
        document_type="contract",
    )

    assert result.relationships.status is GraphRelationshipsStatus.FAILED
    assert result.relationships.reason == "relationship_provider_error:provider_error"
    assert result.relationships.relationships_attempted == 0
    assert result.relationships.relationships_succeeded == 0


# ---------------------------------------------------------------------------
# Aggregate relationship states


def test_aggregate_relationship_states_prefers_failure() -> None:
    failed = GraphRelationshipsState(
        status=GraphRelationshipsStatus.FAILED,
        reason="graph_write_failed",
        relationships_attempted=2,
    )
    skipped = GraphRelationshipsState(
        status=GraphRelationshipsStatus.SKIPPED_NOT_IMPLEMENTED,
        reason="relationship_extraction_not_implemented",
    )
    aggregate = aggregate_relationship_states([skipped, failed])
    assert aggregate.status is GraphRelationshipsStatus.FAILED
    assert aggregate.relationships_attempted == 2


def test_aggregate_relationship_states_distinct_empty_cases() -> None:
    skipped = GraphRelationshipsState(
        status=GraphRelationshipsStatus.SKIPPED_NOT_IMPLEMENTED,
        reason="relationship_extraction_not_implemented",
    )
    not_attempted = GraphRelationshipsState(
        status=GraphRelationshipsStatus.NOT_ATTEMPTED,
        reason="no_clause_segments_extracted",
    )
    assert aggregate_relationship_states([]).status is GraphRelationshipsStatus.NOT_ATTEMPTED
    assert (
        aggregate_relationship_states([not_attempted]).status
        is GraphRelationshipsStatus.NOT_ATTEMPTED
    )
    assert (
        aggregate_relationship_states([skipped]).status
        is GraphRelationshipsStatus.SKIPPED_NOT_IMPLEMENTED
    )
