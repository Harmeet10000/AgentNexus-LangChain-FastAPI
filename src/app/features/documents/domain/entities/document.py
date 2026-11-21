"""Pure document entities and ingestion lifecycle vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final
from uuid import UUID


class DocumentStatus(StrEnum):
    """Typed queued-ingestion lifecycle status."""

    RECEIVED = "received"
    PROCESSING = "processing"
    PARSED = "parsed"
    STORED_POSTGRES = "stored_postgres"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    QUOTA_EXHAUSTED = "quota_exhausted"


DOCUMENT_STATUS_VALUES: Final[frozenset[str]] = frozenset(status.value for status in DocumentStatus)

TERMINAL_DOCUMENT_STATUSES: Final[frozenset[str]] = frozenset(
    {
        DocumentStatus.COMPLETED.value,
        DocumentStatus.COMPLETED_WITH_WARNINGS.value,
        DocumentStatus.FAILED.value,
    }
)

FAILURE_REASON_METADATA_KEYS: Final[tuple[str, ...]] = (
    "knowledge_extraction_failure",
    "ingestion_error",
    "extraction_failure_reason",
)

EXTRACTION_FAILURE_UNRECORDED: Final[str] = "EXTRACTION_FAILURE_UNRECORDED"


@dataclass(frozen=True, slots=True)
class DocumentEntity:
    """Persistence-neutral document read model returned to application code."""

    id: UUID
    tenant_id: str
    user_id: str
    title: str
    source_uri: str | None
    object_uri: str
    content_hash: str
    document_kind: str
    status: str
    jurisdiction: str | None
    contract_type: str | None
    parties: tuple[object, ...]
    metadata_: dict[str, object]
    structural_tree: dict[str, object]
    extraction_incomplete: bool
    created_at: datetime
    updated_at: datetime
