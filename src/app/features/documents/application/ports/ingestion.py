"""Application-owned persistence ports for document upload and ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from app.platform.messaging.bus import TransactionScope

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from app.features.documents.domain.entities.document import DocumentEntity
    from app.features.documents.domain.errors import DocumentResult


class DocumentTransaction(TransactionScope, Protocol):
    """Caller-owned transaction capabilities required by document workflows."""

    async def commit(self) -> None: ...


class DocumentTransactionalRepository(Protocol):
    @property
    def session(self) -> DocumentTransaction: ...


class DocumentUploadRepository(DocumentTransactionalRepository, Protocol):
    """Persistence capabilities required by upload and status commands."""

    async def get_document_by_user_hash(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        content_hash: str,
    ) -> DocumentResult[DocumentEntity | None]: ...

    async def create_document(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        title: str,
        source_uri: str | None,
        object_uri: str,
        content_hash: str,
        document_kind: str,
        status: str,
        jurisdiction: str | None,
        contract_type: str | None,
        parties: list[object],
        metadata_: dict[str, object],
    ) -> DocumentResult[DocumentEntity]: ...

    async def fetch_status(
        self,
        *,
        user_id: str,
        document_id: str,
        tenant_id: str | None = None,
    ) -> DocumentResult[dict[str, Any] | None]: ...


@dataclass(frozen=True)
class IngestionChunk:
    """Semantic, embedded chunk value before persistence mapping."""

    chunk_id: str
    chunk_index: int
    document_version: int
    contract_index: int | None
    chunk_kind: str
    content: str
    preamble: str
    locus: str | None
    clause_type: str | None
    page_no: int
    embedding: list[float]
    metadata: dict[str, object]
    custom_metadata: dict[str, object]
    quality_warnings: list[dict[str, object]]
    graph_episode_id: str | None = None
    graph_verified: bool = False


@dataclass(frozen=True)
class StoreDocumentChunks:
    """Semantic chunk batch awaiting persistence by an outbound adapter."""

    document_id: str
    user_id: str
    tenant_id: str | None
    chunks: Sequence[IngestionChunk]


class DocumentIngestionRepository(DocumentTransactionalRepository, Protocol):
    """Persistence capabilities required by resumable ingestion."""

    async def lock_document_for_graph_write(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[bool]: ...

    async def update_document_status(
        self,
        *,
        document_id: str,
        status: str,
        title: str | None = None,
        document_kind: str | None = None,
        jurisdiction: str | None = None,
        contract_type: str | None = None,
        parties: list[object] | None = None,
        metadata_: dict[str, object] | None = None,
        structural_tree: dict[str, object] | None = None,
        extraction_incomplete: bool | None = None,
        ingestion_identity: dict[str, object] | None = None,
    ) -> DocumentResult[None]: ...

    async def store_chunks(self, command: StoreDocumentChunks) -> DocumentResult[None]: ...

    async def analyze_chunks(self) -> DocumentResult[None]: ...

    async def ingestion_status_age(
        self,
        *,
        document_id: str,
        tenant_id: str,
    ) -> DocumentResult[tuple[str, float] | None]: ...


class DocumentIngestionRepositoryFactory(Protocol):
    """Bind a job-scoped transaction to the ingestion repository port."""

    def __call__(self, session: Any) -> DocumentIngestionRepository: ...


class TransactionCheckpoint(Protocol):
    """Commit one caller-owned ingestion checkpoint transaction."""

    async def __call__(self) -> None: ...
