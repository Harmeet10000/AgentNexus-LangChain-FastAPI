"""SQLAlchemy table models for the documents Postgres adapter."""

from __future__ import annotations

from datetime import datetime  # noqa: TC003 — SQLAlchemy resolves annotations at runtime
from uuid import UUID  # noqa: TC003 — SQLAlchemy resolves annotations at runtime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import (  # noqa: TC002 — SQLAlchemy resolves mapped annotations at runtime
    Mapped,
    mapped_column,
    relationship,
)

from app.capabilities.retrieval.embeddings import CHUNK_EMBEDDING_DIM
from app.kernel.clock import utc_now
from app.kernel.ids import new_uuid
from database.base import Base


class UnifiedDocument(Base):
    """Single retrieval-truth parent row for uploaded or ingested documents."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "deletion_state IS NULL OR deletion_state IN "
            "('deleting', 'deleted', 'recovering', 'recovered')",
            name="ck_documents_deletion_state_closed",
        ),
        CheckConstraint(
            "deletion_stage IS NULL OR deletion_stage IN "
            "('started', 'canonical_visibility_committed', 'graph_inactive', 'cache_purged', "
            "'idempotency_purged', 'tombstone_recorded', 'deletion_complete', "
            "'expiry_graph_purged', 'original_purged', 'expiry_cache_purged', "
            "'expiry_idempotency_purged', 'hard_tombstone_recorded', 'purge_complete', "
            "'canonical_restored', 'graph_active')",
            name="ck_documents_deletion_stage_closed",
        ),
        CheckConstraint(
            "deletion_last_recovered_stage IS NULL OR deletion_last_recovered_stage IN "
            "('graph_inactive', 'cache_purged', 'idempotency_purged', 'tombstone_recorded', "
            "'expiry_graph_purged', 'original_purged')",
            name="ck_documents_deletion_recovered_stage_closed",
        ),
        CheckConstraint(
            "(deletion_min_version IS NULL AND deletion_max_version IS NULL) OR "
            "(deletion_min_version IS NOT NULL AND deletion_max_version IS NOT NULL "
            "AND deletion_min_version <= deletion_max_version)",
            name="ck_documents_deletion_version_range",
        ),
        CheckConstraint(
            "deletion_idempotent_recovery_count >= 0",
            name="ck_documents_deletion_recovery_count_nonnegative",
        ),
        UniqueConstraint("tenant_id", "content_hash", name="uq_documents_tenant_content_hash"),
        Index("ix_documents_user_id", "user_id"),
        Index("ix_documents_tenant_id", "tenant_id"),
        Index("ix_documents_kind", "document_kind"),
        Index("ix_documents_status", "status"),
        Index("ix_documents_metadata_gin", "metadata_", postgresql_using="gin"),
    )

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=new_uuid)
    tenant_id: Mapped[str] = mapped_column(String(length=255), nullable=False, default="")
    user_id: Mapped[str] = mapped_column(String(length=255), nullable=False)
    title: Mapped[str] = mapped_column(String(length=500), nullable=False)
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    object_uri: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(length=64), nullable=False)
    document_kind: Mapped[str] = mapped_column(String(length=64), nullable=False, default="generic")
    status: Mapped[str] = mapped_column(String(length=64), nullable=False, default="received")
    jurisdiction: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    contract_type: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    parties: Mapped[list[object]] = mapped_column(JSONB, default=list, nullable=False)
    metadata_: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict, nullable=False)
    structural_tree: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict, nullable=False)
    extraction_incomplete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    purge_after: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    deletion_state: Mapped[str | None] = mapped_column(String(length=32), nullable=True)
    deletion_stage: Mapped[str | None] = mapped_column(String(length=32), nullable=True)
    deletion_actor_id: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    deletion_min_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    deletion_max_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    deletion_graph_partitions: Mapped[list[list[int | None]] | None] = mapped_column(
        JSONB, nullable=True
    )
    deletion_idempotent_recovery_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    deletion_last_recovered_stage: Mapped[str | None] = mapped_column(
        String(length=32), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    chunks: Mapped[list[UnifiedChunk]] = relationship(
        "UnifiedChunk",
        back_populates="document",
        cascade="all, delete-orphan",
    )


class UnifiedChunk(Base):
    """Single retrieval-truth searchable chunk row."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "document_version",
            "chunk_index",
            name="uq_chunks_document_version_chunk_index",
        ),
        Index("ix_chunks_user_document", "user_id", "document_id"),
        Index("ix_chunks_tenant_document", "tenant_id", "document_id"),
        Index("ix_chunks_kind", "chunk_kind"),
        Index(
            "ix_chunks_kind_legal_contract",
            "tenant_id",
            postgresql_where=sa_text("chunk_kind = 'legal_contract'"),
        ),
        Index(
            "ix_chunks_kind_legal_policy",
            "tenant_id",
            postgresql_where=sa_text("chunk_kind = 'legal_policy'"),
        ),
        Index(
            "ix_chunks_kind_generic",
            "tenant_id",
            postgresql_where=sa_text("chunk_kind = 'generic'"),
        ),
        Index("ix_chunks_metadata_gin", "metadata_", postgresql_using="gin"),
        Index("ix_chunks_graphiti_verified", "graphiti_verified"),
        Index(
            "chunks_bm25_idx",
            "search_text",
            postgresql_using="bm25",
            postgresql_with={"text_config": "'english'", "k1": "1.2", "b": "0.75"},
        ),
        Index(
            "chunks_embedding_idx",
            "embedding",
            postgresql_using="diskann",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(
            "chunks_search_text_trgm_idx",
            "search_text",
            postgresql_using="gin",
            postgresql_ops={"search_text": "gin_trgm_ops"},
        ),
        Index(
            "ix_chunks_instrument_section",
            "tenant_id",
            "instrument_name",
            "section_ref",
            sa_text("instrument_year DESC NULLS LAST"),
            postgresql_where=sa_text("instrument_name IS NOT NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=new_uuid)
    tenant_id: Mapped[str] = mapped_column(String(length=255), nullable=False, default="")
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(column="documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(String(length=255), nullable=False)
    document_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    contract_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pipeline_version: Mapped[str] = mapped_column(
        String(length=128),
        nullable=False,
        default="documents-v1",
        server_default="documents-v1",
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_kind: Mapped[str] = mapped_column(String(length=64), nullable=False, default="generic")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    preamble: Mapped[str] = mapped_column(Text, nullable=False, default="")
    locus: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    clause_type: Mapped[str | None] = mapped_column(String(length=128), nullable=True)
    page_no: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(CHUNK_EMBEDDING_DIM), nullable=True
    )
    metadata_: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict, nullable=False)
    custom_metadata: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict, nullable=False)
    quality_warnings: Mapped[list[object]] = mapped_column(JSONB, default=list, nullable=False)
    graphiti_episode_id: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    graphiti_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    graph_indexed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    search_text: Mapped[str] = mapped_column(
        Text,
        Computed(
            sqltext="COALESCE(clause_type, '') || ' ' || "
            "COALESCE(preamble, '') || ' ' || "
            "COALESCE(content, '')",
            persisted=True,
        ),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
    instrument_name: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    section_ref: Mapped[str | None] = mapped_column(String(length=255), nullable=True)
    instrument_year: Mapped[int | None] = mapped_column(Integer, nullable=True)

    document: Mapped[UnifiedDocument] = relationship("UnifiedDocument", back_populates="chunks")


class DocumentDeletionGraphIdentity(Base):
    """Content-free identity for graph edges invalidated by document deletion."""

    __tablename__ = "document_deletion_graph_identities"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id", "document_id", "graph_edge_uuid", name="uq_deletion_graph_edge"
        ),
        Index("ix_deletion_graph_identity_expiry", "expires_at", "tenant_id", "id"),
    )

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=new_uuid)
    tenant_id: Mapped[str] = mapped_column(String(length=255), nullable=False)
    document_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), nullable=False)
    graph_edge_uuid: Mapped[str] = mapped_column(String(length=64), nullable=False)
    graph_group_id: Mapped[str] = mapped_column(String(length=512), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
