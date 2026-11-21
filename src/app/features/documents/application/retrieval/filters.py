"""Persistence-neutral shaping of document retrieval filters."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any


def build_search_filter_params(*, metadata_filter: dict[str, Any]) -> dict[str, Any]:
    """Normalize application filters into the stable retrieval parameter shape."""
    raw_document_ids = metadata_filter.get("document_ids")
    document_ids = list(raw_document_ids) if raw_document_ids is not None else []
    parties = metadata_filter.get("parties") or []
    chunk_ids = metadata_filter.get("chunk_ids") or []
    return {
        "document_ids": document_ids,
        "scope_bound": bool(
            metadata_filter.get("scope_bound", raw_document_ids is not None)
        ),
        "chunk_ids": chunk_ids,
        "document_kind": metadata_filter.get("document_kind"),
        "jurisdiction": metadata_filter.get("jurisdiction"),
        "contract_type": metadata_filter.get("contract_type"),
        "contract_index": metadata_filter.get("contract_index"),
        "clause_type": metadata_filter.get("clause_type"),
        "require_graphiti_verified": bool(metadata_filter.get("require_graphiti_verified")),
        "tenant_id": metadata_filter.get("tenant_id"),
        "metadata_filter": json.dumps(metadata_filter.get("metadata_", {})),
        "parties_filter": json.dumps(parties),
    }
