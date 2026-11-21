"""Graphiti episode-deletion adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j.exceptions import Neo4jError
from returns.result import Failure, Success

from app.features.documents.domain.errors import DocumentGraphWriteError
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neo4j import AsyncDriver

    from app.features.documents.domain.errors import DocumentResult

_EPISODE_DELETE_CYPHER = """
MATCH (n)
WHERE n.group_id IN $group_ids OR n.id IN $episode_ids
DETACH DELETE n
"""


class DriverGraphitiEpisodeRemover:
    """Deletes document clause episodes through the provisioned Neo4j driver."""

    def __init__(self, driver: AsyncDriver, *, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    async def delete_document_episodes(
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
    ) -> DocumentResult[int]:
        if not group_ids and not episode_ids:
            return Success(0)
        try:
            async with self._driver.session(database=self._database) as session:
                result = await session.run(
                    _EPISODE_DELETE_CYPHER,
                    group_ids=list(group_ids),
                    episode_ids=list(episode_ids),
                )
                summary = await result.consume()
        except Neo4jError as exc:
            return Failure(
                DocumentGraphWriteError(
                    message="Failed to delete the document's Graphiti episodes",
                    details={"document_id": document_id, "error": str(exc)},
                    source="driver_graphiti_episode_remover",
                )
            )
        deleted = int(getattr(summary.counters, "nodes_deleted", 0))
        logger.bind(
            tenant_id=tenant_id,
            document_id=document_id,
            nodes_deleted=deleted,
        ).info("document_deletion_episodes_removed")
        return Success(deleted)


class UnavailableGraphitiEpisodeRemover:
    """Typed refusal when no Neo4j driver was provisioned."""

    async def delete_document_episodes(  # noqa: PLR6301
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
    ) -> DocumentResult[int]:
        del tenant_id, document_id, episode_ids, group_ids
        return Failure(
            DocumentGraphWriteError(
                message="Knowledge graph is unavailable; the document's episodes cannot be removed",
                details={"capability": "neo4j_driver"},
                source="unavailable_graphiti_episode_remover",
            )
        )
