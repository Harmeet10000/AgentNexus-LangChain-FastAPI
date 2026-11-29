"""Durable crawler job entity."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.features.crawler.domain.enums import CrawlJobStatus


class CrawlJob(BaseModel):
    """Public durable crawler-job representation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    crawl_id: str
    status: CrawlJobStatus
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    total_pages: int = 0
    successful_pages: int = 0
    failed_pages: int = 0
    next_page_cursor: str | None = None
    error_message: str | None = None
    content_truncated: bool = False
