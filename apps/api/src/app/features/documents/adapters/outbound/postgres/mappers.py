"""Explicit mappings from Postgres rows to pure document-domain entities."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.features.documents.domain.entities.chunk import ChunkEntity
from app.features.documents.domain.entities.document import DocumentEntity

if TYPE_CHECKING:
    from .models import UnifiedChunk, UnifiedDocument


def to_document_entity(model: UnifiedDocument) -> DocumentEntity:
    return DocumentEntity(
        id=model.id,
        tenant_id=model.tenant_id,
        user_id=model.user_id,
        title=model.title,
        source_uri=model.source_uri,
        object_uri=model.object_uri,
        content_hash=model.content_hash,
        document_kind=model.document_kind,
        status=model.status,
        jurisdiction=model.jurisdiction,
        contract_type=model.contract_type,
        parties=tuple(model.parties),
        metadata_=dict(model.metadata_),
        structural_tree=dict(model.structural_tree),
        extraction_incomplete=model.extraction_incomplete,
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


def to_chunk_entity(model: UnifiedChunk) -> ChunkEntity:
    return ChunkEntity(
        id=model.id,
        tenant_id=model.tenant_id,
        document_id=model.document_id,
        user_id=model.user_id,
        document_version=model.document_version,
        contract_index=model.contract_index,
        pipeline_version=model.pipeline_version,
        chunk_index=model.chunk_index,
        chunk_kind=model.chunk_kind,
        content=model.content,
        preamble=model.preamble,
        locus=model.locus,
        clause_type=model.clause_type,
        page_no=model.page_no,
        embedding=tuple(model.embedding) if model.embedding is not None else None,
        metadata_=dict(model.metadata_),
        custom_metadata=dict(model.custom_metadata),
        quality_warnings=tuple(model.quality_warnings),
        graphiti_episode_id=model.graphiti_episode_id,
        graphiti_verified=model.graphiti_verified,
        graph_indexed_at=model.graph_indexed_at,
        search_text=model.search_text,
        created_at=model.created_at,
        updated_at=model.updated_at,
        instrument_name=model.instrument_name,
        section_ref=model.section_ref,
        instrument_year=model.instrument_year,
    )
