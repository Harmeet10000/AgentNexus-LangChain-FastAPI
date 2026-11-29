"""Evidence DTO boundary tests: one definition and transport-free application imports."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args

from app.features.documents.application.evidence.dto import (
    EvidenceRef,
    EvidenceSearchItem,
    EvidenceSearchRequest,
    EvidenceSearchResponse,
)
from app.features.documents.public import (
    EvidenceSearchRequest as PublicEvidenceSearchRequest,
)
from app.features.documents.public import (
    EvidenceSearchResponse as PublicEvidenceSearchResponse,
)

_MOVED_NAMES = {
    "QualityWarningDTO",
    "EvidenceStatus",
    "IngestionState",
    "EvidencePolicy",
    "EvidenceRef",
    "EvidenceCoverage",
    "EvidenceResultEnvelope",
    "EVIDENCE_STATUS_RETRYABLE",
    "evidence_status_retryable",
    "EvidenceSearchRequest",
    "EvidenceSearchItem",
    "EvidenceSearchResponse",
    "EvidenceReadItem",
    "EvidenceReadResponse",
    "IngestionDocumentState",
    "IngestionStateResponse",
}
_APP_ROOT = Path(__file__).parents[4] / "apps/api/src/app/features/documents/application"
_API_DTO = Path(__file__).parents[4] / "apps/api/src/app/features/documents/api/http/dto.py"
_SOUL_DEEP_RESEARCH = (
    Path(__file__).parents[4] / "apps/api/src/app/features/agent_saul/graph/deep_research.py"
)


def _api_imports_for_moved_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "app.features.documents.adapters.inbound.http.dto"
            and node.names
        ):
            names.update(alias.name for alias in node.names)
    return names


def test_moved_evidence_models_have_one_definition() -> None:
    assert EvidenceSearchResponse.__module__ == "app.features.documents.application.evidence.dto"
    assert PublicEvidenceSearchResponse is EvidenceSearchResponse
    assert PublicEvidenceSearchRequest is EvidenceSearchRequest
    assert get_args(EvidenceSearchResponse.model_fields["items"].annotation) == (
        EvidenceSearchItem,
    )
    assert EvidenceSearchItem.model_fields["evidence"].annotation is EvidenceRef
    assert set(EvidenceSearchRequest.model_fields) == {
        "query",
        "limit",
        "candidate_limit",
        "jurisdiction",
        "contract_type",
        "contract_index",
        "clause_type",
        "document_kind",
        "require_graph_indexed",
    }
    assert set(EvidenceSearchResponse.model_fields) == {
        "status",
        "evidence_policy",
        "coverage",
        "request_id",
        "message",
        "retryable",
        "warnings",
        "items",
    }


def test_evidence_models_serialize_the_existing_wire_shape() -> None:
    ref = EvidenceRef(
        evidence_id="evh-1",
        chunk_id="chunk-1",
        document_id="doc-1",
        document_version=3,
        page_no=2,
        graph_indexed=False,
        retrieval_method="hybrid_rrf",
        score=0.9,
        rank=1,
        checkpoint_id="checkpoint-1",
    )
    request = EvidenceSearchRequest(query="termination obligations")
    response = EvidenceSearchResponse(
        status="ok",
        evidence_policy="mechanically_verified",
        items=[
            EvidenceSearchItem(
                evidence=ref,
                document_title="Tenancy Agreement",
                snippet="The tenant may terminate after notice.",
                chunk_index=0,
                chunk_kind="generic",
            )
        ],
    )

    assert request.model_dump(mode="json") == {
        "query": "termination obligations",
        "limit": 5,
        "candidate_limit": 50,
        "jurisdiction": None,
        "contract_type": None,
        "contract_index": None,
        "clause_type": None,
        "document_kind": None,
        "require_graph_indexed": False,
    }
    assert response.model_dump(mode="json") == {
        "status": "ok",
        "evidence_policy": "mechanically_verified",
        "coverage": {
            "documents_requested": 0,
            "documents_ready": 0,
            "documents_with_warnings": 0,
            "documents_failed": 0,
            "documents_not_ready": 0,
            "graph_indexed_documents": 0,
            "graph_unavailable_documents": 0,
        },
        "request_id": None,
        "message": None,
        "retryable": False,
        "warnings": [],
        "items": [
            {
                "evidence": {
                    "evidence_id": "evh-1",
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "document_version": 3,
                    "contract_index": None,
                    "pipeline_version": None,
                    "page_no": 2,
                    "graph_indexed": False,
                    "graph_indexed_at": None,
                    "retrieval_method": "hybrid_rrf",
                    "score": 0.9,
                    "rank": 1,
                    "run_id": None,
                    "thread_id": None,
                    "checkpoint_id": "checkpoint-1",
                },
                "document_title": "Tenancy Agreement",
                "snippet": "The tenant may terminate after notice.",
                "chunk_index": 0,
                "contract_index": None,
                "chunk_kind": "generic",
                "clause_type": None,
                "metadata": {},
            }
        ],
    }


def test_documents_application_does_not_import_api_dto_for_moved_family() -> None:
    for path in _APP_ROOT.rglob("*.py"):
        assert not _api_imports_for_moved_names(path) & _MOVED_NAMES


def test_agent_saul_deep_research_imports_documents_public() -> None:
    tree = ast.parse(_SOUL_DEEP_RESEARCH.read_text(encoding="utf-8"))
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "app.features.documents.public"
            and node.names
        ):
            imported_names.update(alias.name for alias in node.names)
    assert imported_names == {
        "EvidenceSearchRequest",
        "EvidenceSearchResponse",
        # The ToolRuntime[ToolRuntimeContext] parameterization needs the
        # canonical context schema the public seam already re-exports.
        "ToolRuntimeContext",
        "trusted_tool_context",
    }
