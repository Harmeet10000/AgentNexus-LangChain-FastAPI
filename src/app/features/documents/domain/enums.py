"""Canonical document lifecycle vocabulary and status metadata keys."""

from enum import StrEnum
from typing import Final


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
