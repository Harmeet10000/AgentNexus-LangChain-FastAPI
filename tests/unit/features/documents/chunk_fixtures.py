"""Canonical ingestion commands used by Postgres chunk-adapter tests."""

from typing import Any

from app.features.documents.application.ports.ingestion import (
    IngestionChunk,
    StoreDocumentChunks,
)


def store_document_chunks(
    *,
    document_id: str,
    user_id: str,
    chunks: list[dict[str, Any]],
    tenant_id: str | None = None,
) -> StoreDocumentChunks:
    return StoreDocumentChunks(
        document_id=document_id,
        user_id=user_id,
        tenant_id=tenant_id,
        chunks=tuple(
            IngestionChunk(
                chunk_id=str(
                    chunk.get(
                        "id",
                        f"00000000-0000-0000-0000-{index + 1:012d}",
                    )
                ),
                chunk_index=int(chunk.get("chunk_index", index)),
                document_version=int(chunk.get("document_version", 1)),
                contract_index=chunk.get("contract_index"),
                chunk_kind=str(chunk.get("chunk_kind", "generic")),
                content=str(chunk["content"]),
                preamble=str(chunk.get("preamble", "")),
                locus=chunk.get("locus"),
                clause_type=chunk.get("clause_type"),
                page_no=int(chunk.get("page_no", 0)),
                embedding=list(chunk.get("embedding", [])),
                metadata=dict(chunk.get("metadata_", {})),
                custom_metadata=dict(chunk.get("custom_metadata", {})),
                quality_warnings=list(chunk.get("quality_warnings", [])),
                graph_episode_id=chunk.get("graphiti_episode_id"),
                graph_verified=bool(chunk.get("graphiti_verified", False)),
            )
            for index, chunk in enumerate(chunks)
        ),
    )
