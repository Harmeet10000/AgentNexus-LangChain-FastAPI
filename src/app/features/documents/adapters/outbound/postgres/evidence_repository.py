"""Session-scoped Postgres adapter for the evidence repository port."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.features.documents.application.ports.evidence import EvidenceRepository

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.features.documents.domain.errors import DocumentResult


class SessionFactoryEvidenceRepository(EvidenceRepository):
    """Open a short-lived concrete repository session per evidence operation."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        async with self._session_factory() as session:
            repository = DocumentRepository(session)
            return await getattr(repository, method)(*args, **kwargs)

    @override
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
        return await self._call(
            "bm25_search",
            user_id=user_id,
            tenant_id=tenant_id,
            query=query,
            candidate_limit=candidate_limit,
            filter_params=filter_params,
            bm25_threshold=bm25_threshold,
            exact_phrase=exact_phrase,
        )

    @override
    async def vector_search(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        embedding: list[float],
        candidate_limit: int,
        filter_params: dict[str, Any],
    ) -> DocumentResult[list[dict[str, Any]]]:
        return await self._call(
            "vector_search",
            user_id=user_id,
            tenant_id=tenant_id,
            embedding=embedding,
            candidate_limit=candidate_limit,
            filter_params=filter_params,
        )

    @override
    async def trigram_search(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        query: str,
        candidate_limit: int,
        filter_params: dict[str, Any],
    ) -> DocumentResult[list[dict[str, Any]]]:
        return await self._call(
            "trigram_search",
            user_id=user_id,
            tenant_id=tenant_id,
            query=query,
            candidate_limit=candidate_limit,
            filter_params=filter_params,
        )

    @override
    async def fetch_chunks_by_ids(
        self,
        chunk_ids: Sequence[str],
        *,
        tenant_id: str,
        exact_phrase: str | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
    ) -> DocumentResult[dict[str, dict[str, Any]]]:
        return await self._call(
            "fetch_chunks_by_ids",
            chunk_ids,
            tenant_id=tenant_id,
            exact_phrase=exact_phrase,
            allowed_doc_ids=allowed_doc_ids,
        )

    @override
    async def fetch_status(
        self,
        *,
        user_id: str,
        document_id: str,
        tenant_id: str | None = None,
    ) -> DocumentResult[dict[str, Any] | None]:
        return await self._call(
            "fetch_status",
            user_id=user_id,
            document_id=document_id,
            tenant_id=tenant_id,
        )
