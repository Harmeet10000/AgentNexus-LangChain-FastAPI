"""Postgres repository lease for one retrieval-graph invocation."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.platform.db.postgres import independent_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.features.documents.application.ports.retrieval import (
        DocumentGraphRetrievalRepository,
    )


class PostgresDocumentGraphRetrievalRepositoryProvider:
    """Own the independent session behind one graph repository lease."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[DocumentGraphRetrievalRepository, None]:
        async with independent_session(self._session_factory) as session:
            yield DocumentRepository(session)
