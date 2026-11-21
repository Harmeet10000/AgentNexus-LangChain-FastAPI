"""DTOs for unified document ingestion and retrieval."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal

from graphiti_core.graphiti import Graphiti
from langchain_core.language_models import (
    BaseChatModel,
)
from pydantic import BaseModel, ConfigDict, Field

from app.extraction.langextract.service import AsyncExtractionService
from app.features.documents.adapters.persistence.postgres.document_repository import (
    DocumentRepository,
)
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
from app.utils.storage import (
    StorageService,
)

_STRICT_CONFIG = ConfigDict(extra="forbid")
_READ_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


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


class DocumentDeletionResponse(BaseModel):
    """Content-free receipt for a policy-gated deletion attempt (read model).

    Mirrors the machinery's ``DocumentDeletionOutcome``: the idempotency
    verdict (``deleted`` vs ``already_deleted``), the authenticated actor, and
    per-kind removal counts. No document content survives into this payload —
    the tombstone is the only deletion record the policy retains.
    """

    model_config = _READ_MODEL_CONFIG

    doc_id: str
    tenant_id: str
    outcome: Literal["deleted", "already_deleted"]
    actor_id: str
    removed: dict[str, int] = Field(default_factory=dict)


class DeletionPolicyState(BaseModel):
    """The named deletion-policy constants and whether the gate is open.

    The windows are configuration (``DELETION_SOFT_WINDOW_DAYS`` /
    ``AUDIT_TOMBSTONE_RETENTION_DAYS``), never code literals, so a client can
    see the exact policy a delete decision rides on.
    """

    model_config = _READ_MODEL_CONFIG

    approved: bool
    soft_window_days: int
    tombstone_retention_days: int


class DocumentDeletionStatusResponse(BaseModel):
    """What the deletion machinery tracks for one document (read model).

    Deletion executes synchronously — there is no in-flight state to expose.
    ``deleted`` is the tenant-scoped tombstone's existence; every other
    tombstone field is an honest ``None`` until a tombstone exists, so a
    not-yet-deleted (or unknown) document reads identically and leaks nothing.
    """

    model_config = _READ_MODEL_CONFIG

    doc_id: str
    deleted: bool
    policy_gate: DeletionPolicyState
    event_type: str | None = None
    actor_id: str | None = None
    deleted_at: datetime | None = None
    version_range: list[int] | None = None
    retention_days: int | None = None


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


class IngestionJob(BaseModel):
    """Identity/data cluster for one document ingestion job (read model)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    user_id: str
    tenant_id: str = ""
    document_version: int = Field(default=1, ge=1)
    attempt: int = Field(default=0, ge=0)
    task_id: str | None = None
    filename: str
    content_type: str
    object_uri: str


class IngestionRuntime(BaseModel):
    """Runtime services for document ingestion (explicit per-call dependencies)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    object_store: StorageService
    repo: DocumentRepository
    graphiti: Graphiti | None = None
    llm: BaseChatModel
    extraction: AsyncExtractionService | None = None
    graph_writer: object | None = None
    idempotency: object | None = None
    transaction_checkpoint: Callable[[], Awaitable[None]] | None = None
