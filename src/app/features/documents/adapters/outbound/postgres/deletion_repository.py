"""Postgres adapter for policy-gated document deletion persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from returns.result import Failure, Success

from app.features.documents.application.commands.delete_document import (
    DeletionDocumentRecord,
    DeletionInventory,
    DocumentDeletionRepository,
)
from app.features.documents.domain.errors import DocumentNotFoundError

if TYPE_CHECKING:
    from app.features.documents.adapters.outbound.postgres.document_repository import (
        DocumentRepository,
    )
    from app.features.documents.domain.errors import DocumentResult


class PostgresDocumentDeletionRepository(DocumentDeletionRepository):
    """Map Postgres records into the application's content-free projections."""

    def __init__(self, repository: DocumentRepository) -> None:
        self._repository = repository

    @override
    async def load_document_for_deletion(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentResult[DeletionDocumentRecord]:
        result = await self._repository.get_document_by_id(
            user_id=tenant_id,
            document_id=document_id,
            tenant_id=tenant_id,
        )
        if isinstance(result, Failure):
            return Failure(result.failure())
        document = result.unwrap()
        if document is None:
            return Failure(
                DocumentNotFoundError(
                    message="Document not found for the given tenant and document ID",
                    details={"tenant_id": tenant_id, "document_id": document_id},
                    source="document_deletion_repository_adapter",
                )
            )
        return Success(
            DeletionDocumentRecord(
                document_id=str(document.id),
                tenant_id=document.tenant_id,
                object_uri=document.object_uri,
                user_id=document.user_id,
            )
        )

    @override
    async def collect_deletion_inventory(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentResult[DeletionInventory]:
        result = await self._repository.collect_deletion_inventory(
            tenant_id=tenant_id,
            document_id=document_id,
        )
        if isinstance(result, Failure):
            return Failure(result.failure())
        inventory = result.unwrap()
        return Success(
            DeletionInventory(
                chunk_count=inventory.chunk_count,
                min_document_version=inventory.min_document_version,
                max_document_version=inventory.max_document_version,
                graphiti_episode_ids=inventory.graphiti_episode_ids,
                graphiti_partitions=inventory.graphiti_partitions,
            )
        )

    @override
    async def delete_document_artifacts(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentResult[int]:
        return await self._repository.delete_document_artifacts(
            tenant_id=tenant_id,
            document_id=document_id,
        )
