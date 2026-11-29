"""Postgres adapter for resumable document ingestion persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, override

from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.features.documents.application.ports.ingestion import (
    DocumentIngestionRepository,
)
from app.features.documents.domain.constants import CANONICAL_PIPELINE_VERSION
from app.kernel.tenancy import personal_tenant_id

if TYPE_CHECKING:
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.features.documents.application.ports.ingestion import StoreDocumentChunks
    from app.features.documents.domain.errors import DocumentResult


class PostgresDocumentIngestionRepository(DocumentIngestionRepository):
    """Map semantic ingestion commands onto the existing Postgres repository."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._repository = DocumentRepository(session)

    @property
    @override
    def session(self) -> AsyncSession:
        return self._session

    @override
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
    ) -> DocumentResult[None]:
        return await self._repository.update_document_status(
            document_id=document_id,
            status=status,
            title=title,
            document_kind=document_kind,
            jurisdiction=jurisdiction,
            contract_type=contract_type,
            parties=parties,
            metadata_=metadata_,
            structural_tree=structural_tree,
            extraction_incomplete=extraction_incomplete,
            ingestion_identity=ingestion_identity,
        )

    @override
    async def store_chunks(self, command: StoreDocumentChunks) -> DocumentResult[None]:
        return await self._repository.upsert_chunks(_build_chunk_rows(command))

    @override
    async def lock_document_for_graph_write(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[bool]:
        return await self._repository.lock_document_for_graph_write(
            tenant_id=tenant_id, document_id=document_id
        )

    @override
    async def analyze_chunks(self) -> DocumentResult[None]:
        return await self._repository.analyze_chunks()

    @override
    async def ingestion_status_age(
        self,
        *,
        document_id: str,
        tenant_id: str,
    ) -> DocumentResult[tuple[str, float] | None]:
        return await self._repository.ingestion_status_age(
            document_id=document_id,
            tenant_id=tenant_id,
        )


def _build_chunk_rows(command: StoreDocumentChunks) -> list[dict[str, Any]]:
    tenant_id = (
        command.tenant_id if command.tenant_id is not None else personal_tenant_id(command.user_id)
    )
    now = datetime.now(tz=UTC)
    return [
        {
            "id": chunk.chunk_id,
            "chunk_index": chunk.chunk_index,
            "document_id": command.document_id,
            "user_id": command.user_id,
            "tenant_id": tenant_id,
            "document_version": chunk.document_version,
            "contract_index": (
                int(chunk.contract_index)
                if isinstance(chunk.contract_index, int)
                and not isinstance(chunk.contract_index, bool)
                and chunk.contract_index >= 0
                else None
            ),
            "chunk_kind": chunk.chunk_kind,
            "content": chunk.content,
            "preamble": chunk.preamble,
            "locus": chunk.locus or None,
            "clause_type": chunk.clause_type,
            "page_no": chunk.page_no,
            "embedding": chunk.embedding,
            "metadata_": chunk.metadata,
            "custom_metadata": chunk.custom_metadata,
            "quality_warnings": chunk.quality_warnings,
            "graphiti_episode_id": chunk.graph_episode_id,
            "graphiti_verified": chunk.graph_verified,
            "pipeline_version": CANONICAL_PIPELINE_VERSION,
            "graph_indexed_at": now if chunk.graph_verified else None,
            "updated_at": now,
        }
        for chunk in command.chunks
    ]
