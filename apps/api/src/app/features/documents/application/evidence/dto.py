"""Application-owned evidence DTOs.

These models are the transport-neutral seam for Agent Saul deep research and
other non-HTTP callers.  The HTTP dto module deliberately imports from here;
production code must not reverse the dependency.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_READ_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, from_attributes=True)
_STRICT_CONFIG = ConfigDict(extra="forbid")

EvidenceStatus = Literal[
    "ok",
    "no_evidence",
    "index_not_ready",
    "ingestion_failed",
    "failed",
    "unauthorized",
    "invalid_handle",
    "stale_version",
    "expired",
    "transient_failure",
    "timeout",
    "budget_exhausted",
]
IngestionState = Literal[
    "ready",
    "completed_with_warnings",
    "index_not_ready",
    "failed",
    "unauthorized",
]
EvidencePolicy = Literal["mechanically_verified", "graph_indexed_only"]


class QualityWarningDTO(BaseModel):
    model_config = _READ_MODEL_CONFIG

    stage: str
    code: str
    message: str
    severity: Literal["info", "warning", "error"]


class EvidenceRef(BaseModel):
    """A versioned, scoped reference to an exact persisted chunk."""

    model_config = _READ_MODEL_CONFIG

    evidence_id: str
    chunk_id: str
    document_id: str
    document_version: int
    # ``None`` means legacy or boundary unknown; it is not contract 0.
    contract_index: int | None = None
    pipeline_version: str | None = None
    page_no: int
    graph_indexed: bool
    graph_indexed_at: datetime | None = None
    retrieval_method: str
    score: float
    rank: int
    run_id: str | None = None
    thread_id: str | None = None
    checkpoint_id: str = ""


class EvidenceCoverage(BaseModel):
    """Coverage metadata that prevents an empty result being mistaken for proof."""

    model_config = _READ_MODEL_CONFIG

    documents_requested: int = 0
    documents_ready: int = 0
    documents_with_warnings: int = 0
    documents_failed: int = 0
    documents_not_ready: int = 0
    graph_indexed_documents: int = 0
    graph_unavailable_documents: int = 0


class EvidenceResultEnvelope(BaseModel):
    """Common status/provenance envelope for evidence operations.

    Harden 5.6: the typed availability vocabulary plus truthful retryability.
    Provenance rides in `evidence_policy`, `request_id`, and the per-item
    `EvidenceRef` (document/pipeline version, page, contract, graph state);
    `retryable` is derived from the status — a transient outage or deadline is
    retryable, a valid negative (`no_evidence`), an authorization boundary,
    and an exhausted per-run budget are not.
    """

    model_config = _READ_MODEL_CONFIG

    status: EvidenceStatus
    evidence_policy: EvidencePolicy
    coverage: EvidenceCoverage = Field(default_factory=EvidenceCoverage)
    request_id: str | None = None
    message: str | None = None
    retryable: bool = False
    warnings: list[QualityWarningDTO] = Field(default_factory=list)


#: Harden 5.6: empty-result ambiguity is resolved by status, and retryability
#: is a status-level fact, not a per-response judgment call.
EVIDENCE_STATUS_RETRYABLE: dict[str, bool] = {
    "ok": False,
    "no_evidence": False,
    "index_not_ready": False,
    "ingestion_failed": False,
    "failed": False,
    "unauthorized": False,
    "invalid_handle": False,
    "stale_version": False,
    "expired": False,
    "transient_failure": True,
    "timeout": True,
    "budget_exhausted": False,
}


def evidence_status_retryable(status: str) -> bool:
    """The canonical retryability for an evidence status."""
    return EVIDENCE_STATUS_RETRYABLE.get(status, False)


class EvidenceSearchRequest(BaseModel):
    model_config = _STRICT_CONFIG

    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=50)
    candidate_limit: int = Field(default=50, ge=1, le=200)
    jurisdiction: str | None = None
    contract_type: str | None = None
    contract_index: int | None = Field(default=None, ge=0)
    clause_type: str | None = None
    document_kind: str | None = None
    require_graph_indexed: bool = False


class EvidenceSearchItem(BaseModel):
    model_config = _READ_MODEL_CONFIG

    evidence: EvidenceRef
    document_title: str
    snippet: str
    chunk_index: int
    contract_index: int | None = None
    chunk_kind: str
    clause_type: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class EvidenceSearchResponse(EvidenceResultEnvelope):
    items: list[EvidenceSearchItem] = Field(default_factory=list)


class EvidenceReadItem(BaseModel):
    model_config = _READ_MODEL_CONFIG

    evidence: EvidenceRef
    document_title: str
    content: str
    preamble: str = ""
    contract_index: int | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class EvidenceReadResponse(EvidenceResultEnvelope):
    items: list[EvidenceReadItem] = Field(default_factory=list)


class IngestionDocumentState(BaseModel):
    model_config = _READ_MODEL_CONFIG

    document_id: str
    state: IngestionState
    status: str
    chunk_count: int = 0
    warning_count: int = 0
    graph_indexed_chunk_count: int = 0
    document_version: int | None = None
    pipeline_version: str | None = None
    graph_indexed_at: datetime | None = None


class IngestionStateResponse(EvidenceResultEnvelope):
    documents: list[IngestionDocumentState] = Field(default_factory=list)
