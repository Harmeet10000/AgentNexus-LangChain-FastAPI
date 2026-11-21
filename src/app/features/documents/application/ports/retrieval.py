"""Application-owned repository ports for document queries and retrieval."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractAsyncContextManager
    from typing import Any

    from app.features.documents.domain.errors import DocumentResult


class DocumentRetrievalRepository(Protocol):
    """Persistence capabilities required by fused chunk retrieval."""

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
    ) -> DocumentResult[list[dict[str, Any]]]: ...

    async def vector_search(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        embedding: list[float],
        candidate_limit: int,
        filter_params: dict[str, Any],
    ) -> DocumentResult[list[dict[str, Any]]]: ...

    async def fetch_chunks_by_ids(
        self,
        chunk_ids: Sequence[str],
        *,
        tenant_id: str,
        exact_phrase: str | None = None,
        allowed_doc_ids: Sequence[str] | None = None,
    ) -> DocumentResult[dict[str, dict[str, Any]]]: ...


class DocumentQueryRepository(DocumentRetrievalRepository, Protocol):
    """Retrieval plus the additional reads used by document query services."""

    async def fetch_structural_trees(
        self,
        *,
        user_id: str,
        document_ids: list[str],
        tenant_id: str | None = None,
    ) -> DocumentResult[list[dict[str, Any]]]: ...

    async def resolve_scope_versions(
        self,
        *,
        tenant_id: str,
        document_ids: Sequence[str],
    ) -> DocumentResult[tuple[tuple[str, int, str], ...]]: ...

    async def resolve_scope_contracts(
        self,
        *,
        tenant_id: str,
        document_ids: Sequence[str],
    ) -> DocumentResult[
        tuple[tuple[str, int, tuple[int | None, ...], bool], ...]
    ]: ...


class DocumentGraphRetrievalRepository(DocumentRetrievalRepository, Protocol):
    """Retrieval plus the source and structure reads used by graph nodes."""

    async def find_document_ids_by_metadata(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        jurisdictions: Sequence[str],
        document_kinds: Sequence[str],
        matters: Sequence[str],
        limit: int,
    ) -> DocumentResult[list[str]]: ...

    async def fetch_structural_trees(
        self,
        *,
        user_id: str,
        document_ids: list[str],
        tenant_id: str | None = None,
    ) -> DocumentResult[list[dict[str, Any]]]: ...


class DocumentGraphRetrievalRepositoryProvider(Protocol):
    """Lease one invocation-scoped graph retrieval repository."""

    def open(
        self,
    ) -> AbstractAsyncContextManager[DocumentGraphRetrievalRepository]: ...
