"""Transport-neutral legacy documents query/search/upload DTOs.

These models are the application-owned seam for legacy document search, RAG,
ask, upload, and status responses.  HTTP request/response DTOs import from
here; the API HTTP DTO module is the only consumer that used to own them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.features.documents.application.evidence.dto import (
    EvidenceCoverage,
    EvidencePolicy,
    QualityWarningDTO,
)
from app.features.documents.domain.constants import (
    DEFAULT_PAGE_SIZE,
    DEFAULT_RAG_TOKEN_BUDGET,
    MAX_PAGE_SIZE,
)
from app.features.documents.domain.fidelity import (
    GraphRelationshipsState,
    IngestionFidelityMetrics,
)

_STRICT_CONFIG = ConfigDict(extra="forbid")
_READ_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


class SearchMetadataFilter(BaseModel):
    model_config = _STRICT_CONFIG

    metadata_: dict[str, object] = Field(default_factory=dict)
    document_ids: list[str] = Field(default_factory=list)
    document_kind: str | None = None
    jurisdiction: str | None = None
    contract_type: str | None = None
    contract_index: int | None = Field(default=None, ge=0)
    parties: list[str] = Field(default_factory=list)
    clause_type: str | None = None
    require_graphiti_verified: bool = False


class UnifiedSearchRequest(BaseModel):
    model_config = _STRICT_CONFIG

    query: str = Field(min_length=1)
    limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
    candidate_limit: int = Field(default=50, ge=1, le=200)
    metadata_filter: SearchMetadataFilter = Field(default_factory=SearchMetadataFilter)
    bypass_cache: bool = False


class DocumentSearchResultItem(BaseModel):
    model_config = _READ_MODEL_CONFIG

    chunk_id: str
    document_id: str
    document_version: int = 1
    contract_index: int | None = None
    pipeline_version: str | None = None
    title: str
    content: str
    chunk_index: int
    chunk_kind: str
    clause_type: str | None = None
    chunk_metadata: dict[str, object]
    quality_warnings: list[QualityWarningDTO] = Field(default_factory=list)
    graphiti_verified: bool = False
    graph_indexed: bool = False
    graph_indexed_at: str | None = None
    score: float
    rank: int
    feedback_capture_token: str | None = None


class UnifiedSearchResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    items: list[DocumentSearchResultItem]
    cache_hit: bool = False


class RagContextSectionResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    document_id: str
    contract_index: int | None = None
    title: str
    content: str
    chunk_indices: list[int]
    chunk_metadata: dict[str, object]


class UnifiedRagRequest(UnifiedSearchRequest):
    max_tokens: int = Field(default=DEFAULT_RAG_TOKEN_BUDGET, ge=1, le=20_000)


class UnifiedRagResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    items: list[DocumentSearchResultItem]
    context: list[RagContextSectionResponse]
    cache_hit: bool = False


class UnifiedAskRequest(BaseModel):
    model_config = _STRICT_CONFIG

    query: str = Field(min_length=1)
    doc_ids_filter: list[str] = Field(default_factory=list)
    jurisdiction: str | None = None
    contract_type: str | None = None
    contract_index: int | None = Field(default=None, ge=0)
    clause_type: str | None = None
    bypass_cache: bool = False


class LegalCitationResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    chunk_id: str
    clause_type: str
    claim: str
    document_id: str | None = None
    document_version: int | None = None
    contract_index: int | None = None
    pipeline_version: str | None = None
    page_no: int | None = None


class UnifiedAskResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    answer: str
    citations: list[LegalCitationResponse]
    confidence: Literal["high", "medium", "uncertain"]
    evidence_policy: EvidencePolicy = "mechanically_verified"
    coverage: EvidenceCoverage = Field(default_factory=EvidenceCoverage)
    warnings: list[QualityWarningDTO] = Field(default_factory=list)
    cache_hit: bool = False


class DocumentUploadResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    doc_id: str
    status: str
    task_id: str | None = None
    duplicate: bool = False
    object_uri: str | None = None
    document_kind: str | None = None
    chunk_count: int | None = None
    warning_count: int = 0
    warnings: list[QualityWarningDTO] = Field(default_factory=list)


class DocumentStatusResponse(BaseModel):
    model_config = _READ_MODEL_CONFIG

    doc_id: str
    status: str
    object_uri: str
    title: str
    document_kind: str
    chunk_count: int
    verified_chunk_count: int
    warning_count: int
    document_version: int | None = None
    pipeline_version: str | None = None
    graph_indexed_at: datetime | None = None
    warnings: list[QualityWarningDTO] = Field(default_factory=list)
    # Typed ingestion truth.  ``None`` means the record predates the metric or
    # its persisted payload was invalid — an honest absence, not a default.
    graph_relationships: GraphRelationshipsState | None = None
    fidelity: IngestionFidelityMetrics | None = None
