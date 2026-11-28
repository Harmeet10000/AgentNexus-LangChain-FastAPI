"""Postgres adapter for policy-gated document deletion persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from returns.result import Failure, Success
from sqlalchemy import delete, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from app.features.documents.adapters.outbound.postgres.models import (
    DocumentDeletionGraphIdentity,
    UnifiedChunk,
    UnifiedDocument,
)
from app.features.documents.application.commands.delete_document import (
    DeletionDocumentRecord,
    DeletionInventory,
    DeletionStage,
    DeletionState,
    DocumentDeletionRepository,
    GraphEdgeIdentity,
    deletion_stage_at_least,
)
from app.features.documents.domain.errors import DocumentDatabaseError, DocumentNotFoundError
from app.utils.sql_binds import uuid_param


def _partitions(value: list[list[int | None]] | None) -> tuple[tuple[int, int | None], ...]:
    if value is None:
        return ()
    partitions: list[tuple[int, int | None]] = []
    for version, contract_index in value:
        if version is None:
            raise ValueError
        partitions.append((version, contract_index))
    return tuple(partitions)


def _deletion_state(value: str | None) -> DeletionState | None:
    return DeletionState(value) if value is not None else None


def _deletion_stage(value: str | None) -> DeletionStage | None:
    return DeletionStage(value) if value is not None else None


if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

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
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument).where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                )
            )
            document = result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            exc.add_note("operation=load_document_for_deletion")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to load the document for deletion",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )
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
                deleted_at=document.deleted_at,
                purge_after=document.purge_after,
                actor_id=document.deletion_actor_id,
                deletion_state=_deletion_state(document.deletion_state),
                deletion_stage=_deletion_stage(document.deletion_stage),
                min_document_version=document.deletion_min_version,
                max_document_version=document.deletion_max_version,
                graphiti_partitions=_partitions(document.deletion_graph_partitions),
                idempotent_recovery_count=document.deletion_idempotent_recovery_count,
                last_idempotent_recovery_stage=_deletion_stage(
                    document.deletion_last_recovered_stage
                ),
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
        try:
            await self._repository.session.execute(
                delete(DocumentDeletionGraphIdentity).where(
                    DocumentDeletionGraphIdentity.tenant_id == tenant_id,
                    DocumentDeletionGraphIdentity.document_id
                    == uuid_param("document_id", document_id),
                )
            )
            result = await self._repository.delete_document_artifacts(
                tenant_id=tenant_id,
                document_id=document_id,
            )
            if isinstance(result, Failure):
                return Failure(result.failure())
            await self._repository.session.commit()
        except SQLAlchemyError as exc:
            exc.add_note("operation=purge_document_deletion_artifacts")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to purge document deletion artifacts",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )
        else:
            return result

    @override
    async def soft_delete_document(
        self,
        *,
        tenant_id: str,
        document_id: str,
        deleted_at: datetime,
        purge_after: datetime,
        actor_id: str,
    ) -> DocumentResult[bool]:
        """Atomically make the parent and every canonical chunk version invisible."""
        try:
            result = await self._repository.session.execute(
                update(UnifiedDocument)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                    UnifiedDocument.deleted_at.is_(None),
                    or_(
                        UnifiedDocument.deletion_state.is_(None),
                        UnifiedDocument.deletion_state == DeletionState.RECOVERED.value,
                    ),
                )
                .values(
                    deleted_at=deleted_at,
                    purge_after=purge_after,
                    deletion_state=DeletionState.DELETING.value,
                    deletion_stage=DeletionStage.CANONICAL_VISIBILITY_COMMITTED.value,
                    deletion_actor_id=actor_id,
                    deletion_min_version=None,
                    deletion_max_version=None,
                    deletion_graph_partitions=None,
                    deletion_last_recovered_stage=None,
                )
            )
            if not result.rowcount:
                return Success(False)
            await self._repository.session.execute(
                update(UnifiedChunk)
                .where(
                    UnifiedChunk.tenant_id == tenant_id,
                    UnifiedChunk.document_id == uuid_param("document_id", document_id),
                    UnifiedChunk.deleted_at.is_(None),
                )
                .values(deleted_at=deleted_at)
            )
            await self._repository.session.execute(
                delete(DocumentDeletionGraphIdentity).where(
                    DocumentDeletionGraphIdentity.tenant_id == tenant_id,
                    DocumentDeletionGraphIdentity.document_id
                    == uuid_param("document_id", document_id),
                )
            )
            await self._repository.session.flush()
            await self._repository.session.commit()
            return Success(True)
        except SQLAlchemyError as exc:
            exc.add_note("operation=soft_delete_document")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to mark the document deleted",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def restore_soft_deleted_document(
        self, *, tenant_id: str, document_id: str, now: datetime
    ) -> DocumentResult[bool]:
        """Restore a tenant-owned document only while its recovery deadline is open."""
        try:
            result = await self._repository.session.execute(
                update(UnifiedDocument)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                    UnifiedDocument.deleted_at.is_not(None),
                    UnifiedDocument.purge_after > now,
                    UnifiedDocument.deletion_state == DeletionState.DELETED.value,
                    UnifiedDocument.deletion_stage.in_(
                        (
                            DeletionStage.TOMBSTONE_RECORDED.value,
                            DeletionStage.DELETION_COMPLETE.value,
                        )
                    ),
                )
                .values(
                    deleted_at=None,
                    purge_after=None,
                    deletion_state=DeletionState.RECOVERING.value,
                    deletion_stage=DeletionStage.CANONICAL_RESTORED.value,
                )
            )
            if not result.rowcount:
                already_restored = await self._repository.session.execute(
                    select(UnifiedDocument.id).where(
                        UnifiedDocument.tenant_id == tenant_id,
                        UnifiedDocument.id == uuid_param("document_id", document_id),
                        UnifiedDocument.deleted_at.is_(None),
                    )
                )
                if already_restored.scalar_one_or_none() is None:
                    return Success(False)
            await self._repository.session.execute(
                update(UnifiedChunk)
                .where(
                    UnifiedChunk.tenant_id == tenant_id,
                    UnifiedChunk.document_id == uuid_param("document_id", document_id),
                )
                .values(deleted_at=None)
            )
            await self._repository.session.flush()
            await self._repository.session.commit()
            return Success(True)
        except SQLAlchemyError as exc:
            exc.add_note("operation=restore_soft_deleted_document")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to restore the document",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def checkpoint_deletion(
        self,
        *,
        tenant_id: str,
        document_id: str,
        stage: DeletionStage,
        state: DeletionState | None = None,
    ) -> DocumentResult[None]:
        try:
            selected = await self._repository.session.execute(
                select(UnifiedDocument.deletion_stage, UnifiedDocument.deletion_state)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                )
                .with_for_update()
            )
            row = selected.one_or_none()
            if row is None:
                return Failure(
                    DocumentNotFoundError(
                        message="Document not found for the given tenant and document ID",
                        details={"tenant_id": tenant_id, "document_id": document_id},
                        source="document_deletion_repository_adapter",
                    )
                )
            current = DeletionStage(row.deletion_stage) if row.deletion_stage else None
            if (
                stage not in {DeletionStage.CANONICAL_RESTORED, DeletionStage.GRAPH_ACTIVE}
                and current is not None
                and current not in {DeletionStage.CANONICAL_RESTORED, DeletionStage.GRAPH_ACTIVE}
                and current is not stage
                and deletion_stage_at_least(current, stage)
            ):
                return Failure(
                    DocumentDatabaseError(
                        message="Document deletion stage cannot move backwards",
                        details={"document_id": document_id},
                        source="postgres_document_deletion_repository",
                    )
                )
            values: dict[str, str] = {"deletion_stage": stage.value}
            if state is not None:
                values["deletion_state"] = state.value
            await self._repository.session.execute(
                update(UnifiedDocument)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                )
                .values(**values)
            )
            await self._repository.session.commit()
            return Success(None)
        except (SQLAlchemyError, ValueError) as exc:
            exc.add_note("operation=checkpoint_document_deletion")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to checkpoint the document lifecycle",
                    details={"document_id": document_id, "stage": stage.value},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def lock_deletion_for_resume(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[DeletionDocumentRecord]:
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                )
                .with_for_update()
            )
            document = result.scalar_one_or_none()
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
                    deleted_at=document.deleted_at,
                    purge_after=document.purge_after,
                    actor_id=document.deletion_actor_id,
                    deletion_state=_deletion_state(document.deletion_state),
                    deletion_stage=_deletion_stage(document.deletion_stage),
                    min_document_version=document.deletion_min_version,
                    max_document_version=document.deletion_max_version,
                    graphiti_partitions=_partitions(document.deletion_graph_partitions),
                    idempotent_recovery_count=document.deletion_idempotent_recovery_count,
                    last_idempotent_recovery_stage=_deletion_stage(
                        document.deletion_last_recovered_stage
                    ),
                )
            )
        except (SQLAlchemyError, ValueError) as exc:
            exc.add_note("operation=lock_deletion_for_resume")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to lock the document deletion lifecycle",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def checkpoint_deletion_inventory(
        self, *, tenant_id: str, document_id: str, inventory: DeletionInventory
    ) -> DocumentResult[None]:
        try:
            await self._repository.session.execute(
                update(UnifiedDocument)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                    UnifiedDocument.deletion_state.in_(
                        (DeletionState.DELETING.value, DeletionState.DELETED.value)
                    ),
                    UnifiedDocument.deletion_min_version.is_(None),
                )
                .values(
                    deletion_min_version=inventory.min_document_version,
                    deletion_max_version=inventory.max_document_version,
                    deletion_graph_partitions=[
                        list(partition) for partition in inventory.graphiti_partitions
                    ],
                )
            )
            await self._repository.session.commit()
            return Success(None)
        except SQLAlchemyError as exc:
            exc.add_note("operation=checkpoint_deletion_inventory")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to persist deletion version identities",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def record_idempotent_recovery(
        self, *, tenant_id: str, document_id: str, stage: DeletionStage
    ) -> DocumentResult[bool]:
        try:
            selected = await self._repository.session.execute(
                select(
                    UnifiedDocument.deletion_last_recovered_stage,
                    UnifiedDocument.deletion_idempotent_recovery_count,
                )
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                    UnifiedDocument.deletion_state.in_(
                        (DeletionState.DELETING.value, DeletionState.DELETED.value)
                    ),
                )
                .with_for_update()
            )
            row = selected.one_or_none()
            if row is None:
                return Failure(
                    DocumentDatabaseError(
                        message="Document lifecycle changed before idempotent recovery",
                        details={"document_id": document_id},
                        source="postgres_document_deletion_repository",
                    )
                )
            recovered = row.deletion_last_recovered_stage == stage.value
            await self._repository.session.execute(
                update(UnifiedDocument)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                )
                .values(
                    deletion_idempotent_recovery_count=(
                        row.deletion_idempotent_recovery_count + int(recovered)
                    ),
                    deletion_last_recovered_stage=stage.value,
                )
            )
            await self._repository.session.commit()
            return Success(recovered)
        except SQLAlchemyError as exc:
            exc.add_note("operation=record_idempotent_deletion_recovery")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to record idempotent deletion recovery",
                    details={"document_id": document_id, "stage": stage.value},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def get_deletion_state(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[DeletionState | None]:
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument.deletion_state).where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                )
            )
            raw_state = result.scalar_one_or_none()
            return Success(DeletionState(raw_state) if raw_state is not None else None)
        except (SQLAlchemyError, ValueError) as exc:
            exc.add_note("operation=get_document_deletion_state")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to load the document lifecycle state",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def lock_document_for_recovery_graph_write(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[bool]:
        """Fence graph activation against a concurrent delete transition."""
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument.id)
                .where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                    UnifiedDocument.deleted_at.is_(None),
                    UnifiedDocument.deletion_state.in_(("recovering", "recovered")),
                )
                .with_for_update()
            )
            return Success(result.scalar_one_or_none() is not None)
        except SQLAlchemyError as exc:
            exc.add_note("operation=lock_document_for_recovery_graph_write")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to fence graph activation during recovery",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def finish_recovery_graph_write(self) -> DocumentResult[None]:
        try:
            await self._repository.session.commit()
            return Success(None)
        except SQLAlchemyError as exc:
            exc.add_note("operation=finish_recovery_graph_write")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to finish the document recovery graph transition",
                    details={},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def record_graph_invalidation_identities(
        self,
        *,
        tenant_id: str,
        document_id: str,
        identities: Sequence[GraphEdgeIdentity],
        expires_at: datetime,
    ) -> DocumentResult[int]:
        if not identities:
            return Success(0)
        try:
            statement = insert(DocumentDeletionGraphIdentity).values(
                [
                    {
                        "tenant_id": tenant_id,
                        "document_id": uuid_param("document_id", document_id),
                        "graph_edge_uuid": identity.edge_uuid,
                        "graph_group_id": identity.group_id,
                        "expires_at": expires_at,
                    }
                    for identity in identities
                ]
            )
            result = await self._repository.session.execute(
                statement.on_conflict_do_nothing(constraint="uq_deletion_graph_edge")
            )
            await self._repository.session.flush()
            await self._repository.session.commit()
            return Success(int(result.rowcount or 0))
        except SQLAlchemyError as exc:
            exc.add_note("operation=record_graph_invalidation_identities")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to retain graph invalidation identities",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def list_graph_invalidation_identities(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[tuple[GraphEdgeIdentity, ...]]:
        try:
            result = await self._repository.session.execute(
                select(DocumentDeletionGraphIdentity).where(
                    DocumentDeletionGraphIdentity.tenant_id == tenant_id,
                    DocumentDeletionGraphIdentity.document_id
                    == uuid_param("document_id", document_id),
                )
            )
            return Success(
                tuple(
                    GraphEdgeIdentity(edge_uuid=row.graph_edge_uuid, group_id=row.graph_group_id)
                    for row in result.scalars().all()
                )
            )
        except SQLAlchemyError as exc:
            exc.add_note("operation=list_graph_invalidation_identities")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to load graph invalidation identities",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def clear_graph_invalidation_identities(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[int]:
        try:
            result = await self._repository.session.execute(
                delete(DocumentDeletionGraphIdentity).where(
                    DocumentDeletionGraphIdentity.tenant_id == tenant_id,
                    DocumentDeletionGraphIdentity.document_id
                    == uuid_param("document_id", document_id),
                )
            )
            await self._repository.session.commit()
            return Success(int(result.rowcount or 0))
        except SQLAlchemyError as exc:
            exc.add_note("operation=clear_graph_invalidation_identities")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to clear graph invalidation identities",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def is_soft_deleted_recoverable(
        self, *, tenant_id: str, document_id: str, now: datetime
    ) -> DocumentResult[bool]:
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument.id).where(
                    UnifiedDocument.tenant_id == tenant_id,
                    UnifiedDocument.id == uuid_param("document_id", document_id),
                    (UnifiedDocument.deleted_at.is_(None))
                    | (
                        UnifiedDocument.deleted_at.is_not(None)
                        & (UnifiedDocument.purge_after > now)
                    ),
                )
            )
            return Success(result.scalar_one_or_none() is not None)
        except SQLAlchemyError as exc:
            exc.add_note("operation=is_soft_deleted_recoverable")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to check the document recovery window",
                    details={"document_id": document_id},
                    source="postgres_document_deletion_repository",
                )
            )

    async def list_expired_soft_deletions(
        self, *, now: datetime, limit: int = 100
    ) -> DocumentResult[tuple[DeletionDocumentRecord, ...]]:
        """Return a bounded batch of due documents for the maintenance worker."""
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument)
                .where(
                    UnifiedDocument.deleted_at.is_not(None),
                    UnifiedDocument.purge_after <= now,
                    UnifiedDocument.deletion_state == DeletionState.DELETED.value,
                    UnifiedDocument.deletion_stage.in_(
                        (
                            DeletionStage.TOMBSTONE_RECORDED.value,  # legacy completed lifecycle
                            DeletionStage.DELETION_COMPLETE.value,
                            DeletionStage.EXPIRY_GRAPH_PURGED.value,
                            DeletionStage.ORIGINAL_PURGED.value,
                            DeletionStage.EXPIRY_CACHE_PURGED.value,
                            DeletionStage.EXPIRY_IDEMPOTENCY_PURGED.value,
                            DeletionStage.HARD_TOMBSTONE_RECORDED.value,
                        )
                    ),
                )
                .order_by(UnifiedDocument.purge_after, UnifiedDocument.id)
                .limit(limit)
            )
            rows = result.scalars().all()
            return Success(
                tuple(
                    DeletionDocumentRecord(
                        document_id=str(row.id),
                        tenant_id=row.tenant_id,
                        object_uri=row.object_uri,
                        user_id=row.user_id,
                        deleted_at=row.deleted_at,
                        purge_after=row.purge_after,
                        actor_id=row.deletion_actor_id,
                        deletion_state=_deletion_state(row.deletion_state),
                        deletion_stage=_deletion_stage(row.deletion_stage),
                        min_document_version=row.deletion_min_version,
                        max_document_version=row.deletion_max_version,
                        graphiti_partitions=_partitions(row.deletion_graph_partitions),
                        idempotent_recovery_count=row.deletion_idempotent_recovery_count,
                        last_idempotent_recovery_stage=_deletion_stage(
                            row.deletion_last_recovered_stage
                        ),
                    )
                    for row in rows
                )
            )
        except SQLAlchemyError as exc:
            exc.add_note("operation=list_expired_soft_deletions")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to list expired document deletions",
                    details={},
                    source="postgres_document_deletion_repository",
                )
            )

    @override
    async def list_incomplete_deletions(
        self, *, limit: int = 50
    ) -> DocumentResult[tuple[DeletionDocumentRecord, ...]]:
        """Load a bounded batch of durable transitions that need retry."""
        try:
            result = await self._repository.session.execute(
                select(UnifiedDocument)
                .where(UnifiedDocument.deletion_state == DeletionState.DELETING.value)
                .order_by(UnifiedDocument.deleted_at, UnifiedDocument.id)
                .limit(limit)
            )
            return Success(
                tuple(
                    DeletionDocumentRecord(
                        document_id=str(row.id),
                        tenant_id=row.tenant_id,
                        object_uri=row.object_uri,
                        user_id=row.user_id,
                        deleted_at=row.deleted_at,
                        purge_after=row.purge_after,
                        actor_id=row.deletion_actor_id,
                        deletion_state=_deletion_state(row.deletion_state),
                        deletion_stage=_deletion_stage(row.deletion_stage),
                        min_document_version=row.deletion_min_version,
                        max_document_version=row.deletion_max_version,
                        graphiti_partitions=_partitions(row.deletion_graph_partitions),
                        idempotent_recovery_count=row.deletion_idempotent_recovery_count,
                        last_idempotent_recovery_stage=_deletion_stage(
                            row.deletion_last_recovered_stage
                        ),
                    )
                    for row in result.scalars().all()
                )
            )
        except SQLAlchemyError as exc:
            exc.add_note("operation=list_incomplete_document_deletions")
            await self._repository.session.rollback()
            return Failure(
                DocumentDatabaseError(
                    message="Unable to list incomplete document deletions",
                    details={},
                    source="postgres_document_deletion_repository",
                )
            )
