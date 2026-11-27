"""Checkpoint reuse: a retry rehydrates persisted relationship truth and budget ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from returns.result import Success

from app.capabilities.extraction.langextract.service import AsyncExtractionService
from app.features.documents.application.ingestion.dto import IngestionJob
from app.features.documents.domain.fidelity import GraphRelationshipsStatus

if TYPE_CHECKING:
    from typing import Any


def _job() -> IngestionJob:
    return IngestionJob(
        document_id="00000000-0000-0000-0000-000000000001",
        user_id="tenant-1",
        tenant_id="personal:tenant-1",
        filename="fixture.md",
        content_type="text/markdown",
        object_uri="s3://bucket/fixture.md",
    )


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


class _Idempotency:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}

    async def get(self, key: str) -> object | None:
        return self.values.get(key)

    async def set(self, key: str, result: object, **_kwargs: object) -> None:
        self.values[key] = result


async def test_checkpoint_reuse_restores_persisted_relationship_state() -> None:
    """A retry rehydrating the checkpoint must not overwrite the truth it carries."""
    from types import SimpleNamespace

    from returns.result import Success as _Success

    from app.features.documents.application.commands.upload_document import (
        _extract_document_knowledge,
    )
    from app.features.documents.application.ingestion.chunking.classification import (
        ContractBoundary,
    )

    class _CheckpointRepo:
        async def fetch_status(self, **_kwargs: object) -> _Success[dict[str, Any]]:
            return _Success(
                {
                    "document_metadata": {
                        "knowledge_extraction": "complete",
                        "knowledge_extraction_document_version": 1,
                        "knowledge_extraction_classes": ["payment"],
                        "graph_relationships": {
                            "status": "skipped_not_implemented",
                            "reason": "relationship_extraction_not_implemented",
                            "relationships_attempted": 0,
                            "relationships_succeeded": 0,
                        },
                    }
                }
            )

    runtime = SimpleNamespace(repo=_CheckpointRepo(), extraction=object())
    _outcome, state = await _extract_document_knowledge(
        runtime=cast("Any", runtime),
        job=_job(),
        boundaries=[
            ContractBoundary(
                contract_index=0,
                markdown="clause",
                start_char=0,
                end_char=6,
            )
        ],
        jurisdiction=None,
        document_type="generic",
    )
    assert state.status is GraphRelationshipsStatus.SKIPPED_NOT_IMPLEMENTED
    assert state.reason == "relationship_extraction_not_implemented"


async def test_checkpoint_reuse_restores_persisted_budget_ledger() -> None:
    """A retry resumes on the persisted cumulative ledger, including the share.

    The rehydrated budget must carry the checkpointed counters — shared and
    relationship-share alike — so a retried pass spends against the same
    ledger instead of minting fresh headroom.
    """
    from types import SimpleNamespace

    from returns.result import Success as _Success

    from app.capabilities.extraction.langextract.service import (
        ExtractionSucceeded as _ExtractionSucceeded,
    )
    from app.features.documents.application.commands.upload_document import (
        _extract_document_knowledge,
    )
    from app.features.documents.application.ingestion.chunking.classification import (
        ContractBoundary,
    )

    class _CheckpointRepo:
        async def fetch_status(self, **_kwargs: object) -> _Success[dict[str, Any]]:
            return _Success(
                {
                    "document_metadata": {
                        "knowledge_extraction": "complete",
                        "knowledge_extraction_document_version": 1,
                        "knowledge_extraction_classes": ["payment"],
                        "extraction_budget": {
                            "model_calls": 5,
                            "max_model_calls": 24,
                            "input_tokens": 40_000,
                            "max_input_tokens": 200_000,
                            "output_tokens": 8_000,
                            "max_output_tokens": 100_000,
                            "cost_estimate_usd": 0.5,
                            "max_cost_usd": 10.0,
                            "relationship_model_calls": 2,
                            "relationship_max_model_calls": 8,
                            "relationship_input_tokens": 10_000,
                            "relationship_max_input_tokens": 50_000,
                            "relationship_output_tokens": 3_000,
                            "relationship_max_output_tokens": 25_000,
                            "relationship_cost_estimate_usd": 0.1,
                            "relationship_max_cost_usd": 2.5,
                        },
                        "graph_relationships": {
                            "status": "succeeded",
                            "reason": None,
                            "relationships_attempted": 3,
                            "relationships_succeeded": 3,
                        },
                    }
                }
            )

    runtime = SimpleNamespace(repo=_CheckpointRepo(), extraction=object())
    outcome, state = await _extract_document_knowledge(
        runtime=cast("Any", runtime),
        job=_job(),
        boundaries=[
            ContractBoundary(contract_index=0, markdown="clause", start_char=0, end_char=6)
        ],
        jurisdiction=None,
        document_type="generic",
    )

    assert isinstance(outcome, _ExtractionSucceeded)
    assert outcome.budget.model_calls == 5
    assert outcome.budget.input_tokens == 40_000
    assert outcome.budget.cost_estimate_usd == pytest.approx(0.5)
    assert outcome.budget.relationship_model_calls == 2
    assert outcome.budget.relationship_input_tokens == 10_000
    assert outcome.budget.relationship_output_tokens == 3_000
    assert outcome.budget.relationship_cost_estimate_usd == pytest.approx(0.1)
    # The persisted relationship-phase truth rides the same checkpoint.
    assert state.status is GraphRelationshipsStatus.SUCCEEDED
    assert state.relationships_attempted == 3
    assert state.relationships_succeeded == 3


async def test_checkpoint_reuse_falls_back_to_not_attempted_without_state() -> None:
    from types import SimpleNamespace

    from returns.result import Success as _Success

    from app.features.documents.application.commands.upload_document import (
        _extract_document_knowledge,
    )
    from app.features.documents.application.ingestion.chunking.classification import (
        ContractBoundary,
    )

    class _LegacyCheckpointRepo:
        async def fetch_status(self, **_kwargs: object) -> _Success[dict[str, Any]]:
            return _Success(
                {
                    "document_metadata": {
                        "knowledge_extraction": "complete",
                        "knowledge_extraction_document_version": 1,
                    }
                }
            )

    runtime = SimpleNamespace(repo=_LegacyCheckpointRepo(), extraction=object())
    _outcome, state = await _extract_document_knowledge(
        runtime=cast("Any", runtime),
        job=_job(),
        boundaries=[
            ContractBoundary(contract_index=0, markdown="clause", start_char=0, end_char=6)
        ],
        jurisdiction=None,
        document_type="generic",
    )
    assert state.status is GraphRelationshipsStatus.NOT_ATTEMPTED
    assert state.reason == "knowledge_extraction_checkpoint_reused"


async def test_later_boundary_extraction_failure_keeps_earlier_states() -> None:
    from types import SimpleNamespace

    import langextract as lx

    from app.capabilities.extraction.langextract.service import ExtractionFailed
    from app.features.documents.application.commands.upload_document import (
        _extract_document_knowledge,
    )
    from app.features.documents.application.ingestion.chunking.classification import (
        ContractBoundary,
    )

    class _SwitchProvider:
        """Succeeds for boundary 0, raises (provider error) for boundary 1."""

        def extract(self, request: Any) -> tuple[Any, ...]:
            if request.contract_index == 0:
                return (
                    lx.data.AnnotatedDocument(
                        text="clause one",
                        extractions=[
                            lx.data.Extraction(
                                extraction_class="payment",
                                extraction_text="clause one",
                                char_interval=lx.data.CharInterval(start_pos=0, end_pos=10),
                            )
                        ],
                    ),
                )
            message = "provider down"
            raise RuntimeError(message)

    class _Writer:
        async def write_clause_episode(self, clause_text: str, metadata: object) -> str:
            del clause_text, metadata
            return "episode-1"

    runtime = SimpleNamespace(
        repo=_Repo(),
        extraction=AsyncExtractionService(_SwitchProvider()),
        graph_writer=_Writer(),
        idempotency=_Idempotency(),
    )
    boundaries = [
        ContractBoundary(contract_index=0, markdown="clause one", start_char=0, end_char=10),
        ContractBoundary(contract_index=1, markdown="clause two", start_char=0, end_char=10),
    ]
    outcome, state = await _extract_document_knowledge(
        runtime=cast("Any", runtime),
        job=_job(),
        boundaries=boundaries,
        jurisdiction=None,
        document_type="generic",
    )
    assert isinstance(outcome, ExtractionFailed)
    # Mandatory clause extraction runs for every boundary before any optional
    # relationship work, so a later boundary's extraction failure means no
    # relationship pass ran at all — the honest aggregate is not_attempted
    # carrying the extraction-failure reason.
    assert state.status is GraphRelationshipsStatus.NOT_ATTEMPTED
    assert state.reason is not None
    assert state.reason.startswith("knowledge_extraction_failed:")
