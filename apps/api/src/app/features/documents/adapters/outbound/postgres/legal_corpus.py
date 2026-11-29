"""Postgres implementation of the legal-corpus query port."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from sqlalchemy import String, cast, func, select, text
from sqlalchemy.exc import SQLAlchemyError

from app.capabilities.retrieval.fusion import RankedResultRow, reciprocal_rank_fusion
from app.features.documents.adapters.outbound.postgres.models import UnifiedChunk
from app.features.documents.application.ports.legal_corpus import (
    LegalCorpusReader,
    LegalCorpusUnavailableError,
    StatuteSearchResult,
    StatuteSection,
)
from app.features.documents.domain.constants import (
    HYBRID_CANDIDATE_LIMIT,
    RRF_K,
    TRIGRAM_SIMILARITY_THRESHOLD,
)
from app.platform.db.postgres.diagnostics import add_database_error_note
from app.utils.sql_binds import uuid_any

if TYPE_CHECKING:
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncEngine
    from sqlalchemy.sql.selectable import Select


class PostgresLegalCorpusReader(LegalCorpusReader):
    def __init__(self, db_engine: AsyncEngine) -> None:
        self._db_engine = db_engine

    @override
    async def get_statute_section(
        self,
        *,
        act_name: str,
        section_ref: str,
        jurisdiction: str,
        tenant_id: str | None,
        allowed_doc_ids: tuple[str, ...] | None,
        legacy_user_id: str | None,
    ) -> StatuteSection | None:
        del jurisdiction
        legacy_scope = tenant_id is not None and not allowed_doc_ids and legacy_user_id is not None
        if not legacy_scope and not allowed_doc_ids:
            return None
        columns = (
            cast(UnifiedChunk.id, String),
            UnifiedChunk.instrument_name,
            UnifiedChunk.section_ref,
            UnifiedChunk.content,
            cast(UnifiedChunk.document_id, String),
            UnifiedChunk.instrument_year,
        )
        query = select(*columns).where(
            UnifiedChunk.instrument_name == act_name.strip(),
            UnifiedChunk.section_ref == section_ref.strip(),
            UnifiedChunk.deleted_at.is_(None),
        )
        if legacy_scope:
            query = query.where(UnifiedChunk.user_id == legacy_user_id)
        else:
            query = query.where(
                UnifiedChunk.tenant_id == tenant_id,
                UnifiedChunk.document_id == uuid_any("allowed_doc_ids", allowed_doc_ids or ()),
            )
        query = query.order_by(UnifiedChunk.instrument_year.desc().nulls_last()).limit(1)
        try:
            async with self._db_engine.connect() as connection:
                row = (await connection.execute(query)).fetchone()
        except SQLAlchemyError as exc:
            add_database_error_note(
                exc, table="statute_sections", operation="fetch_statute_section"
            )
            raise LegalCorpusUnavailableError(
                operation="fetch_statute_section",
                backend_error_type=type(exc).__name__,
            ) from exc
        if row is None:
            return None
        return StatuteSection(
            id=str(row[0]),
            act_name=str(row[1]),
            section_ref=str(row[2]),
            title=f"{row[1]} {row[2]}",
            body=str(row[3]),
            source_document_id=str(row[4]),
            jurisdiction=None,
            year=int(row[5]) if row[5] is not None else None,
        )

    @override
    async def search_statutes(
        self,
        *,
        query: str,
        jurisdiction: str,
        limit: int,
        tenant_id: str,
        allowed_doc_ids: tuple[str, ...],
    ) -> list[StatuteSearchResult]:
        del jurisdiction
        if not allowed_doc_ids:
            return []
        try:
            return await self._search_statutes(
                query=query,
                limit=limit,
                tenant_id=tenant_id,
                allowed_doc_ids=allowed_doc_ids,
            )
        except SQLAlchemyError as exc:
            add_database_error_note(exc, table="statute_sections", operation="search_statutes")
            raise LegalCorpusUnavailableError(
                operation="search_statutes",
                backend_error_type=type(exc).__name__,
            ) from exc

    async def _search_statutes(
        self,
        *,
        query: str,
        limit: int,
        tenant_id: str,
        allowed_doc_ids: tuple[str, ...],
    ) -> list[StatuteSearchResult]:
        bm25_sql = text(
            """
            SELECT
                c.id::text AS chunk_id,
                ROW_NUMBER() OVER (
                    ORDER BY c.search_text <@> to_bm25query(:query, 'chunks_bm25_idx')
                ) AS rank
            FROM chunks AS c
            WHERE
                c.instrument_name IS NOT NULL
                AND c.tenant_id = :tenant_id
                AND c.deleted_at IS NULL
                AND c.document_id = ANY(CAST(:allowed_doc_ids AS uuid[]))
                AND (c.search_text <@> to_bm25query(:query, 'chunks_bm25_idx')) < 0
            ORDER BY c.search_text <@> to_bm25query(:query, 'chunks_bm25_idx')
            LIMIT :candidate_limit
            """
        )
        trigram_sql = text(
            """
            SELECT
                c.id::text AS chunk_id,
                ROW_NUMBER() OVER (ORDER BY similarity(c.search_text, :query) DESC) AS rank
            FROM chunks AS c
            WHERE
                c.instrument_name IS NOT NULL
                AND c.tenant_id = :tenant_id
                AND c.deleted_at IS NULL
                AND c.document_id = ANY(CAST(:allowed_doc_ids AS uuid[]))
                AND c.search_text % :query
                AND similarity(c.search_text, :query) >= :similarity_threshold
            ORDER BY similarity(c.search_text, :query) DESC
            LIMIT :candidate_limit
            """
        )

        def build_detail_query(chunk_ids: list[str]) -> Select[tuple[Any, ...]]:
            return select(
                cast(UnifiedChunk.id, String),
                UnifiedChunk.instrument_name,
                UnifiedChunk.section_ref,
                func.left(UnifiedChunk.content, 500),
                cast(UnifiedChunk.document_id, String),
                UnifiedChunk.instrument_name,
                UnifiedChunk.instrument_year,
            ).where(
                UnifiedChunk.id == uuid_any("chunk_ids", chunk_ids),
                UnifiedChunk.tenant_id == tenant_id,
                UnifiedChunk.deleted_at.is_(None),
                UnifiedChunk.document_id == uuid_any("allowed_doc_ids", allowed_doc_ids),
            )

        async with self._db_engine.connect() as connection:
            bm25_rows = (
                await connection.execute(
                    bm25_sql,
                    {
                        "query": query,
                        "candidate_limit": HYBRID_CANDIDATE_LIMIT,
                        "tenant_id": tenant_id,
                        "allowed_doc_ids": list(allowed_doc_ids),
                    },
                )
            ).fetchall()
            trigram_rows = (
                await connection.execute(
                    trigram_sql,
                    {
                        "query": query,
                        "candidate_limit": HYBRID_CANDIDATE_LIMIT,
                        "similarity_threshold": TRIGRAM_SIMILARITY_THRESHOLD,
                        "tenant_id": tenant_id,
                        "allowed_doc_ids": list(allowed_doc_ids),
                    },
                )
            ).fetchall()
            fused = reciprocal_rank_fusion(
                [
                    RankedResultRow(chunk_id=str(row[0]), score=0.0, rank=int(row[1]))
                    for row in bm25_rows
                ],
                [
                    RankedResultRow(chunk_id=str(row[0]), score=0.0, rank=int(row[1]))
                    for row in trigram_rows
                ],
                k=RRF_K,
                limit=limit,
            )
            if not fused:
                return []
            score_by_id = {item.chunk_id: item.score for item in fused}
            details = (
                await connection.execute(build_detail_query([item.chunk_id for item in fused]))
            ).fetchall()
        by_id = {str(row[0]): row for row in details}
        return [
            StatuteSearchResult(
                id=str(by_id[item.chunk_id][0]),
                title=str(by_id[item.chunk_id][1]),
                section_ref=str(by_id[item.chunk_id][2]),
                excerpt=str(by_id[item.chunk_id][3]),
                jurisdiction=None,
                act_name=str(by_id[item.chunk_id][5]),
                year=(
                    int(by_id[item.chunk_id][6]) if by_id[item.chunk_id][6] is not None else None
                ),
                rank=float(score_by_id[item.chunk_id]),
                source="unified_corpus",
            )
            for item in fused
            if item.chunk_id in by_id
        ]
