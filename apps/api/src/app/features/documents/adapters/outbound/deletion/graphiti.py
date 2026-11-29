"""Graphiti episode-deletion adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j.exceptions import Neo4jError
from returns.result import Failure, Success

from app.capabilities.retrieval.graphiti.grouping import build_graphiti_group_prefix
from app.features.documents.application.commands.delete_document import GraphEdgeIdentity
from app.features.documents.domain.errors import DocumentGraphWriteError
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neo4j import AsyncDriver

    from app.features.documents.domain.errors import DocumentResult

_EPISODE_DELETE_CYPHER = """
WITH $group_ids AS group_ids, $episode_ids AS episode_ids,
     $canonical_group_prefix AS canonical_group_prefix
CALL {
  WITH group_ids, canonical_group_prefix
  MATCH ()-[r]-()
  WHERE r.group_id IN group_ids OR r.group_id STARTS WITH canonical_group_prefix
  DELETE r
  RETURN count(r) AS edges_deleted
}
CALL {
  WITH group_ids, episode_ids, canonical_group_prefix
  MATCH (n)
  WHERE n.group_id IN group_ids
     OR (n.id IN episode_ids AND n.group_id STARTS WITH canonical_group_prefix)
  WITH collect(DISTINCT n) AS candidates
  UNWIND candidates AS candidate
  WITH candidate
  WHERE NOT EXISTS { MATCH (candidate)-[remaining]-() }
  DELETE candidate
  RETURN count(candidate) AS nodes_deleted
}
RETURN edges_deleted, nodes_deleted
"""

_EDGE_IDENTITIES_CYPHER = """
MATCH (n)
WHERE n.group_id IN $group_ids
   OR (n.id IN $episode_ids AND n.group_id STARTS WITH $canonical_group_prefix)
WITH collect(DISTINCT n) AS document_nodes
UNWIND document_nodes AS n
MATCH (n)-[r]-()
WHERE r.uuid IS NOT NULL
  AND (r.group_id IN $group_ids OR r.group_id STARTS WITH $canonical_group_prefix)
RETURN DISTINCT r.uuid AS edge_uuid, r.group_id AS group_id
LIMIT $identity_limit
"""

_EPISODE_VISIBILITY_CYPHER = """
WITH $group_ids AS group_ids, $episode_ids AS episode_ids,
     $canonical_group_prefix AS canonical_group_prefix,
     $inactive AS inactive, $edge_uuids AS edge_uuids
CALL {
  WITH group_ids, episode_ids, canonical_group_prefix, inactive
  MATCH (n)
  WHERE n.group_id IN group_ids
     OR (n.id IN episode_ids AND n.group_id STARTS WITH canonical_group_prefix)
  SET n._document_deletion_inactive = inactive
  RETURN count(DISTINCT n) AS nodes_changed
}
CALL {
  WITH group_ids, canonical_group_prefix, inactive, edge_uuids
  MATCH ()-[r]-()
  WHERE r.uuid IN edge_uuids
    AND (r.group_id IN group_ids OR r.group_id STARTS WITH canonical_group_prefix)
  SET r._document_deletion_inactive = inactive
  RETURN count(DISTINCT r) AS edges_changed
}
RETURN nodes_changed, edges_changed
"""

_MAX_REVERSIBLE_EDGES = 10000


class DriverGraphitiEpisodeRemover:
    """Manage document graph visibility and purge through the Neo4j driver."""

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
        try:
            async with self._driver.session(database=self._database) as session:
                result = await session.run(
                    _EPISODE_DELETE_CYPHER,
                    group_ids=list(group_ids),
                    episode_ids=list(episode_ids),
                    canonical_group_prefix=build_graphiti_group_prefix(
                        tenant_id=tenant_id, document_id=document_id
                    ),
                )
                record = await result.single()
        except Neo4jError as exc:
            return Failure(
                DocumentGraphWriteError(
                    message="Failed to delete the document's Graphiti episodes",
                    details={"document_id": document_id, "error": str(exc)},
                    source="driver_graphiti_episode_remover",
                )
            )
        deleted = (
            int(record["nodes_deleted"]) + int(record["edges_deleted"]) if record is not None else 0
        )
        logger.bind(
            tenant_id=tenant_id,
            document_id=document_id,
            graph_artifacts_deleted=deleted,
        ).info("document_deletion_episodes_removed")
        return Success(deleted)

    async def set_document_episodes_active(
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
        edge_uuids: Sequence[str],
        active: bool,
    ) -> DocumentResult[int]:
        """Toggle only exact document/version identities and their cited edges."""
        try:
            async with self._driver.session(database=self._database) as session:
                result = await session.run(
                    _EPISODE_VISIBILITY_CYPHER,
                    group_ids=list(group_ids),
                    episode_ids=list(episode_ids),
                    edge_uuids=list(edge_uuids),
                    canonical_group_prefix=build_graphiti_group_prefix(
                        tenant_id=tenant_id, document_id=document_id
                    ),
                    inactive=not active,
                )
                record = await result.single()
        except Neo4jError as exc:
            exc.add_note(
                f"tenant_id={tenant_id}, document_id={document_id}, operation=graph_visibility"
            )
            return Failure(
                DocumentGraphWriteError(
                    message="Failed to update the document's Graphiti visibility",
                    details={"document_id": document_id},
                    source="driver_graphiti_episode_remover",
                )
            )
        if record is None:
            return Success(0)
        return Success(int(record["nodes_changed"]) + int(record["edges_changed"]))

    async def collect_invalidated_edge_identities(
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
    ) -> DocumentResult[tuple[GraphEdgeIdentity, ...]]:
        """Capture stable Graphiti relationship UUIDs before invalidation."""
        try:
            async with self._driver.session(database=self._database) as session:
                result = await session.run(
                    _EDGE_IDENTITIES_CYPHER,
                    group_ids=list(group_ids),
                    episode_ids=list(episode_ids),
                    canonical_group_prefix=build_graphiti_group_prefix(
                        tenant_id=tenant_id, document_id=document_id
                    ),
                    identity_limit=_MAX_REVERSIBLE_EDGES + 1,
                )
                rows = await result.data()
        except Neo4jError as exc:
            exc.add_note(
                f"tenant_id={tenant_id}, document_id={document_id}, operation=collect_edge_identities"
            )
            return Failure(
                DocumentGraphWriteError(
                    message="Failed to collect reversible Graphiti edge identities",
                    details={"document_id": document_id},
                    source="driver_graphiti_episode_remover",
                )
            )
        if len(rows) > _MAX_REVERSIBLE_EDGES:
            return Failure(
                DocumentGraphWriteError(
                    message="Document graph exceeds the reversible edge limit",
                    details={"document_id": document_id, "limit": _MAX_REVERSIBLE_EDGES},
                    source="driver_graphiti_episode_remover",
                )
            )
        return Success(
            tuple(
                GraphEdgeIdentity(edge_uuid=row["edge_uuid"], group_id=row["group_id"])
                for row in rows
                if row.get("edge_uuid") and row.get("group_id")
            )
        )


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

    async def set_document_episodes_active(  # noqa: PLR6301
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
        edge_uuids: Sequence[str],
        active: bool,
    ) -> DocumentResult[int]:
        del tenant_id, document_id, episode_ids, group_ids, edge_uuids, active
        return Failure(
            DocumentGraphWriteError(
                message="Knowledge graph is unavailable; graph visibility cannot be changed",
                details={"capability": "neo4j_driver"},
                source="unavailable_graphiti_episode_remover",
            )
        )

    async def collect_invalidated_edge_identities(  # noqa: PLR6301
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
    ) -> DocumentResult[tuple[GraphEdgeIdentity, ...]]:
        del tenant_id, document_id, episode_ids, group_ids
        return Failure(
            DocumentGraphWriteError(
                message="Knowledge graph is unavailable; edge identities cannot be retained",
                details={"capability": "neo4j_driver"},
                source="unavailable_graphiti_episode_remover",
            )
        )
