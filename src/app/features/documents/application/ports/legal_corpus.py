"""Application-owned legal-corpus query contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class StatuteSection:
    id: str
    act_name: str
    section_ref: str
    title: str
    body: str
    source_document_id: str
    jurisdiction: str | None
    year: int | None


@dataclass(frozen=True, slots=True)
class StatuteSearchResult:
    id: str
    title: str
    section_ref: str
    excerpt: str
    jurisdiction: str | None
    act_name: str
    year: int | None
    rank: float
    source: str


class LegalCorpusUnavailableError(RuntimeError):
    """The outbound legal corpus could not answer a query."""

    def __init__(self, *, operation: str, backend_error_type: str) -> None:
        super().__init__(f"{operation} failed ({backend_error_type})")
        self.operation = operation
        self.backend_error_type = backend_error_type


class LegalCorpusReader(Protocol):
    async def get_statute_section(
        self,
        *,
        act_name: str,
        section_ref: str,
        jurisdiction: str,
        tenant_id: str | None,
        allowed_doc_ids: tuple[str, ...] | None,
        legacy_user_id: str | None,
    ) -> StatuteSection | None: ...

    async def search_statutes(
        self,
        *,
        query: str,
        jurisdiction: str,
        limit: int,
        tenant_id: str,
        allowed_doc_ids: tuple[str, ...],
    ) -> list[StatuteSearchResult]: ...
