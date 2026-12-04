"""Postgres repository provider for operation-scoped retrieval sessions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.platform.db.postgres import independent_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.features.documents.application.ports.retrieval import (
        DocumentGraphRetrievalRepository,
    )
    from app.features.documents.domain.errors import DocumentResult


class PostgresDocumentGraphRetrievalRepositoryProvider:
    """Build a repository whose every operation owns its own session.

    Retrieval runs BM25 and vector search concurrently and can spend seconds
    in model or reranker calls between database operations.  An
    ``AsyncSession`` is neither safe for concurrent use nor appropriate to
    keep open across those remote calls, so the graph receives this narrow
    session factory-backed facade instead of one invocation-wide session.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[DocumentGraphRetrievalRepository, None]:
        yield _OperationScopedDocumentGraphRetrievalRepository(self._session_factory)


class _OperationScopedDocumentGraphRetrievalRepository:
    """Delegate each retrieval read through a fresh independent transaction."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @asynccontextmanager
    async def _repository(self) -> AsyncGenerator[DocumentRepository, None]:
        async with independent_session(self._session_factory) as session:
            yield DocumentRepository(session)

    async def bm25_search(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        query: str,
        candidate_limit: int,
        filter_params: dict[str, Any],
        bm25_threshold: float | None = None,
        exact_phrase: str | None = None,
    ) -> DocumentResult[list[dict[str, Any]]]:
        async with self._repository() as repository:
            return await repository.bm25_search(
                user_id=user_id,
                tenant_id=tenant_id,
                query=query,
                candidate_limit=candidate_limit,
                filter_params=filter_params,
                bm25_threshold=bm25_threshold,
                exact_phrase=exact_phrase,
            )

    async def vector_search(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        embedding: list[float],
        candidate_limit: int,
        filter_params: dict[str, Any],
    ) -> DocumentResult[list[dict[str, Any]]]:
        async with self._repository() as repository:
            return await repository.vector_search(
                user_id=user_id,
                tenant_id=tenant_id,
                embedding=embedding,
                candidate_limit=candidate_limit,
                filter_params=filter_params,
            )

    async def fetch_chunks_by_ids(
        self,
        chunk_ids: Sequence[str],
        *,
        tenant_id: str,
        exact_phrase: str | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
    ) -> DocumentResult[dict[str, dict[str, Any]]]:
        async with self._repository() as repository:
            return await repository.fetch_chunks_by_ids(
                chunk_ids,
                tenant_id=tenant_id,
                exact_phrase=exact_phrase,
                allowed_doc_ids=allowed_doc_ids,
            )

    async def find_document_ids_by_metadata(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        jurisdictions: Sequence[str],
        document_kinds: Sequence[str],
        matters: Sequence[str],
        limit: int,
    ) -> DocumentResult[list[str]]:
        async with self._repository() as repository:
            return await repository.find_document_ids_by_metadata(
                user_id=user_id,
                tenant_id=tenant_id,
                jurisdictions=jurisdictions,
                document_kinds=document_kinds,
                matters=matters,
                limit=limit,
            )

    async def fetch_structural_trees(
        self,
        *,
        user_id: str,
        document_ids: list[str],
        tenant_id: str | None = None,
    ) -> DocumentResult[list[dict[str, Any]]]:
        async with self._repository() as repository:
            return await repository.fetch_structural_trees(
                user_id=user_id,
                document_ids=document_ids,
                tenant_id=tenant_id,
            )
