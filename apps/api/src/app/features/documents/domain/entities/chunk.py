"""Pure chunk read model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime
    from uuid import UUID


@dataclass(frozen=True, slots=True)
class ChunkEntity:
    """Persistence-neutral searchable chunk projection."""

    id: UUID
    tenant_id: str
    document_id: UUID
    user_id: str
    document_version: int
    contract_index: int | None
    pipeline_version: str
    chunk_index: int
    chunk_kind: str
    content: str
    preamble: str
    locus: str | None
    clause_type: str | None
    page_no: int
    embedding: tuple[float, ...] | None
    metadata_: dict[str, object]
    custom_metadata: dict[str, object]
    quality_warnings: tuple[object, ...]
    graphiti_episode_id: str | None
    graphiti_verified: bool
    graph_indexed_at: datetime | None
    search_text: str
    created_at: datetime
    updated_at: datetime
    instrument_name: str | None
    section_ref: str | None
    instrument_year: int | None
