"""Pure document entity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime
    from uuid import UUID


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
