"""Audit-log-backed deletion tombstone adapter."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from returns.result import Failure, Success

from app.features.audit.public import (
    ListAuditEntriesInput,
    RecordAuditEntryInput,
)
from app.features.documents.application.commands.delete_document import (
    DELETION_TOMBSTONE_ACTION,
    DeletionTombstone,
)
from app.features.documents.domain.errors import DocumentDatabaseError
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from app.features.audit.public import AuditReader, AuditRecorder, RecordAuditEntryOutput
    from app.features.documents.domain.errors import DocumentResult


class _TombstoneMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: str
    tenant_id: str
    version_range: tuple[int, int]
    retention_days: int
    timestamp: datetime


_tombstone_metadata_adapter = TypeAdapter(_TombstoneMetadata)


class AuditLogDeletionTombstoneStore:
    """Records content-free deletion tombstones in append-only audit rows."""

    def __init__(self, *, recorder: AuditRecorder, reader: AuditReader) -> None:
        self._recorder = recorder
        self._reader = reader

    async def record(self, tombstone: DeletionTombstone) -> DocumentResult[None]:
        result = await self._recorder.record(
            RecordAuditEntryInput(
                entity_type="document",
                entity_id=tombstone.document_id,
                action=DELETION_TOMBSTONE_ACTION,
                user_id=tombstone.actor_id,
                changes={},
                metadata_={
                    "event_type": tombstone.event_type,
                    "tenant_id": tombstone.tenant_id,
                    "version_range": list(tombstone.version_range),
                    "retention_days": tombstone.retention_days,
                    "timestamp": tombstone.timestamp.isoformat(),
                },
            )
        )
        if isinstance(result, Failure):
            return Failure(
                DocumentDatabaseError(
                    message="Failed to record the deletion tombstone",
                    details={"document_id": tombstone.document_id},
                    source="audit_log_deletion_tombstone_store",
                )
            )
        return Success(None)

    async def exists(self, *, tenant_id: str, document_id: str) -> bool:
        latest = await self.latest(tenant_id=tenant_id, document_id=document_id)
        return latest is not None and latest.event_type in {"soft_delete", "hard_purge"}

    async def latest(self, *, tenant_id: str, document_id: str) -> DeletionTombstone | None:
        entries = await self._tenant_tombstone_entries(tenant_id=tenant_id, document_id=document_id)
        if not entries:
            return None
        entry = entries[0]
        try:
            metadata = _tombstone_metadata_adapter.validate_python(entry.metadata_)
        except ValidationError:
            logger.bind(document_id=document_id, entry_id=str(entry.id)).warning(
                "deletion_tombstone_payload_unreadable"
            )
            return None
        return DeletionTombstone(
            document_id=document_id,
            tenant_id=tenant_id,
            event_type=metadata.event_type,
            actor_id=str(entry.user_id),
            version_range=metadata.version_range,
            retention_days=metadata.retention_days,
            timestamp=metadata.timestamp,
        )

    async def _tenant_tombstone_entries(
        self, *, tenant_id: str, document_id: str
    ) -> list[RecordAuditEntryOutput]:
        result = await self._reader.list(
            ListAuditEntriesInput(
                entity_type="document",
                entity_id=document_id,
                action=DELETION_TOMBSTONE_ACTION,
                limit=1000,
            )
        )
        if isinstance(result, Failure):
            logger.bind(document_id=document_id, error=str(result.failure())).warning(
                "deletion_tombstone_lookup_failed"
            )
            return []
        return [
            entry
            for entry in result.unwrap().entries
            if entry.action == DELETION_TOMBSTONE_ACTION
            and isinstance(entry.metadata_, dict)
            and entry.metadata_.get("tenant_id") == tenant_id
        ]
