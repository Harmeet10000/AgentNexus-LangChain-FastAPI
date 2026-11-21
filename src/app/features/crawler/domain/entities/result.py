"""Crawler result entities."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CrawlResultItem(BaseModel):
    """Single crawl result."""

    model_config = ConfigDict(extra="forbid")

    url: str
    page_id: str | None = None
    success: bool
    title: str | None = None
    markdown: str | None = None
    html: str | None = None
    summary: str | None = None
    extracted_data: dict[str, Any] | None = None
    word_count: int | None = None
    crawl_time_ms: int | None = None
    cached: bool = False
    error_message: str | None = None
    processing_errors: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    content_truncated: bool = False
    chunks: list["CrawlChunk"] = Field(default_factory=list)


class CrawlChunk(BaseModel):
    """Bounded content chunk returned when explicitly requested."""

    model_config = ConfigDict(extra="forbid")

    text: str
    index: int
    headers: str
    char_count: int
    word_count: int
    token_count: int | None = None
    content_hash: str | None = None
    truncated: bool = False
