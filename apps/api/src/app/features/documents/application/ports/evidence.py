"""Application-owned persistence ports for scoped evidence access."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from app.features.documents.domain.errors import DocumentResult


class EvidenceRepository(Protocol):
    """Persistence operations required by the evidence application service."""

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

    async def trigram_search(
        self,
        *,
        user_id: str,
        tenant_id: str | None = None,
        query: str,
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

    async def fetch_status(
        self,
        *,
        user_id: str,
        document_id: str,
        tenant_id: str | None = None,
    ) -> DocumentResult[dict[str, Any] | None]: ...
