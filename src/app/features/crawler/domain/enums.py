"""Crawler domain enumerations."""

from enum import StrEnum


class CrawlJobStatus(StrEnum):
    """Durable lifecycle states for a crawler job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
