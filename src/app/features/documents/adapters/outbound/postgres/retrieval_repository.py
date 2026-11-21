"""Postgres repository lease for one retrieval-graph invocation."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from app.connections.postgres import independent_session
from app.features.documents.adapters.persistence.postgres.document_repository import (
    DocumentRepository,
)
from app.features.documents.application.ports.retrieval import (
    DocumentGraphRetrievalRepository,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


class PostgresDocumentGraphRetrievalRepositoryProvider:
    """Own the independent session behind one graph repository lease."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @asynccontextmanager
    async def open(self) -> AsyncIterator[DocumentGraphRetrievalRepository]:
        async with independent_session(self._session_factory) as session:
            yield DocumentRepository(session)
