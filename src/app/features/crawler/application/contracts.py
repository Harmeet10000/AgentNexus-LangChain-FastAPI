"""Crawler application commands and result contracts.

These models are shared by the HTTP adapter, worker entry point, application
service, and persistence adapters.  They live inside the application boundary
so none of those inner layers depends on the HTTP transport package.
"""

import json
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.features.crawler.domain.constants import CrawlMode, SchemaType
from app.features.crawler.domain.entities.result import CrawlChunk, CrawlResultItem
from app.features.crawler.domain.validator import sanitize_url, validate_url


class CrawlRequest(BaseModel):
    """Command to crawl a URL."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=4096, description="URL to crawl")
    mode: CrawlMode = Field(default=CrawlMode.MARKDOWN, description="Output mode")
    max_depth: int = Field(default=1, ge=1, le=5, description="Recursion depth (1 = single page)")
    max_pages: int = Field(default=10, ge=1, le=50, description="Max pages for recursive crawl")
    use_proxy: bool = Field(default=False, description="Use proxy for crawling")
    bypass_cache: bool = Field(default=False, description="Bypass cache")
    extract_structured: bool = Field(default=False, description="Extract structured data")
    schema_type: SchemaType | None = Field(default=None, description="Predefined schema type")
    custom_schema: dict[str, Any] | None = Field(default=None, description="Custom JSON schema")
    summary: bool = Field(default=False, description="Generate summary using Gemini")
    timeout: int = Field(default=30, ge=5, le=120, description="Timeout in seconds")
    max_output_chars: int = Field(default=12_000, ge=256, le=100_000)
    max_total_output_chars: int = Field(default=100_000, ge=1_024, le=500_000)
    max_links: int = Field(default=100, ge=0, le=1_000)
    include_chunks: bool = False
    chunk_size: int = Field(default=1_000, ge=256, le=8_000)
    max_chunks: int = Field(default=100, ge=1, le=500)

    @field_validator("url")
    @classmethod
    def validate_url_value(cls, value: str) -> str:
        normalized = sanitize_url(value)
        valid, message = validate_url(normalized)
        if not valid:
            raise ValueError(message)
        return normalized

    @model_validator(mode="after")
    def validate_extraction_schema(self) -> Self:
        if not self.extract_structured:
            return self
        if self.schema_type is None and self.custom_schema is None:
            message = "extract_structured requires schema_type or custom_schema"
            raise ValueError(message)
        if self.schema_type == SchemaType.CUSTOM and self.custom_schema is None:
            message = "custom schema_type requires custom_schema"
            raise ValueError(message)
        if self.schema_type not in {None, SchemaType.CUSTOM} and self.custom_schema is not None:
            message = "custom_schema requires schema_type=custom"
            raise ValueError(message)
        if self.custom_schema is not None:
            if self.custom_schema.get("type") != "object":
                message = "custom_schema must describe a JSON object"
                raise ValueError(message)
            try:
                schema_size = len(json.dumps(self.custom_schema, separators=(",", ":")))
            except (TypeError, ValueError) as exc:
                message = "custom_schema must be JSON serializable"
                raise ValueError(message) from exc
            if schema_size > 32_000:
                message = "custom_schema is too large"
                raise ValueError(message)
        return self


class CrawlResponse(BaseModel):
    """Result of a crawl operation."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    crawl_id: str | None = None
    query_url: str
    results: list[CrawlResultItem]
    total_pages: int
    successful_pages: int
    failed_pages: int
    total_word_count: int
    processing_time_ms: int
    content_truncated: bool = False


class CrawlResult(BaseModel):
    """Provider-neutral page returned by the crawler gateway."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    url: str
    success: bool
    markdown: str | None = None
    html: str | None = None
    title: str | None = None
    links: list[dict[str, Any]] | None = None
    error_message: str | None = None
    crawl_time_ms: int | None = None
    word_count: int | None = None
    cached: bool = False


class CrawlJobPageList(BaseModel):
    """Paginated durable page results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    crawl_id: str
    items: list[CrawlResultItem]
    next_cursor: str | None = None


class CrawlJobChunk(BaseModel):
    """A chunk plus its page identity for retrieval-oriented consumers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    crawl_id: str
    page_id: str
    page_url: str
    chunk: CrawlChunk


class CrawlJobChunkList(BaseModel):
    """Paginated chunks across a completed crawl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    crawl_id: str
    items: list[CrawlJobChunk]
    next_cursor: str | None = None


class CrawlJobSearchResponse(BaseModel):
    """Bounded text search over persisted crawl chunks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    crawl_id: str
    query: str
    items: list[CrawlJobChunk]


class SearchRequest(BaseModel):
    """Command to search the web."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500, description="Search query")
    max_results: int = Field(default=10, ge=1, le=20, description="Max results")
    include_answer: bool = Field(default=True, description="Include AI answer")


class SearchResultItem(BaseModel):
    """Single search result."""

    model_config = ConfigDict(extra="forbid")

    url: str
    title: str
    content: str
    score: float
    published_date: str | None = None


class SearchResponse(BaseModel):
    """Result of a search operation."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    query: str
    answer: str | None = None
    results: list[SearchResultItem]
    total_results: int


class RateLimitInfo(BaseModel):
    """Rate limit information."""

    model_config = ConfigDict(extra="forbid")

    remaining_minute: int
    remaining_hour: int
