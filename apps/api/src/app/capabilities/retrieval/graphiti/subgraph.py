"""
Neo4j Cypher subgraph expander for depth-N traversal.

Two-layer strategy:
  Layer 1 (Graphiti search API): semantic entity-level search → seed UUIDs
  Layer 2 (this file, raw Cypher via app.state.neo4j_driver): expand seed→depth-N

Why both? Graphiti's search finds WHAT is relevant semantically.
Raw Cypher finds HOW those entities are connected structurally.
Combined: "relevant nodes + their full obligation chains".

MemoryScope enforced at result level: post-traversal type filtering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from neo4j import AsyncDriver, Query
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, ConfigDict

from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from typing import Any, LiteralString

    from app.capabilities.ai.memory.memory_scope import MemoryScope


class BoundLogger(Protocol):
    def info(self, message: str, **kwargs: object) -> None: ...

    def warning(self, message: str, **kwargs: object) -> None: ...

    def exception(self, message: str, **kwargs: object) -> None: ...


_SUBGRAPH_CYPHER = """
MATCH path = (seed)-[r*1..{depth}]-(connected)
WHERE seed.uuid IN $seed_uuids
  AND connected.group_id IN $group_ids
  AND all(n IN nodes(path) WHERE coalesce(n._document_deletion_inactive, false) = false)
  AND all(edge IN relationships(path) WHERE coalesce(edge._document_deletion_inactive, false) = false)
UNWIND nodes(path) AS n
WITH DISTINCT n, path
UNWIND relationships(path) AS rel
WITH DISTINCT
    n.uuid        AS node_uuid,
    n.name        AS node_name,
    n.group_id    AS group_id,
    labels(n)     AS node_labels,
    properties(n) AS node_props,
    type(rel)     AS rel_type,
    startNode(rel).uuid AS rel_from,
    endNode(rel).uuid   AS rel_to,
    properties(rel)     AS rel_props
RETURN node_uuid, node_name, group_id, node_labels, node_props,
       rel_type, rel_from, rel_to, rel_props
LIMIT $limit
"""


class SubgraphNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    uuid: str
    name: str
    group_id: str | None
    labels: list[str]
    properties: dict[str, object]


class SubgraphEdge(BaseModel):
    model_config = ConfigDict(frozen=True)

    from_uuid: str
    to_uuid: str
    rel_type: str
    properties: dict[str, object]


class SubgraphResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    nodes: list[SubgraphNode]
    edges: list[SubgraphEdge]
    seed_uuids: list[str]
    depth_used: int

    def to_context_text(self) -> str:
        if not self.nodes:
            return "No subgraph results."
        lines = [f"Subgraph ({len(self.nodes)} nodes, {len(self.edges)} edges):"]
        node_map = {n.uuid: n.name for n in self.nodes}
        lines.extend(
            f"  {node_map.get(edge.from_uuid, edge.from_uuid[:8])} "
            f"--[{edge.rel_type}]--> "
            f"{node_map.get(edge.to_uuid, edge.to_uuid[:8])}"
            for edge in self.edges
        )
        return "\n".join(lines)


# ============================================================================
# Factory: Create configured Neo4j subgraph expander
# ============================================================================


def create_subgraph_expander(driver: AsyncDriver) -> Neo4jSubgraphConfig:
    """Factory: create a Neo4j subgraph expansion context.

    Wraps the driver in a configuration object that can be passed as
    a DI dependency. This keeps the driver and logging context together.

    Args:
        driver: Neo4j AsyncDriver instance.

    Returns:
        Neo4jSubgraphConfig with driver and logger bound.
    """
    return Neo4jSubgraphConfig(
        driver=driver,
        log=cast("BoundLogger", logger.bind(service="neo4j_subgraph")),
    )


# ============================================================================
# CRUD / Subgraph expansion functions
# ============================================================================


async def expand_from_seeds(
    config: Neo4jSubgraphConfig,
    seed_uuids: list[str],
    scope: MemoryScope,
    group_ids: list[str],
    result_limit: int = 100,
) -> SubgraphResult:
    """Expand from seed node UUIDs to depth-N subgraph.

    Args:
        config: Neo4j subgraph configuration with driver.
        seed_uuids: Root nodes to expand from.
        scope: MemoryScope controlling graph depth and entity type filtering.
        group_ids: Neo4j group_id values to include.
        result_limit: Max nodes to return.

    Returns:
        SubgraphResult with nodes, edges, seed_uuids, and depth used.
    """
    if not seed_uuids:
        return SubgraphResult(nodes=[], edges=[], seed_uuids=[], depth_used=0)

    depth = scope.graph_depth
    if depth == 0:
        return SubgraphResult(nodes=[], edges=[], seed_uuids=seed_uuids, depth_used=0)

    cypher_text = cast("LiteralString", _SUBGRAPH_CYPHER.format(depth=depth))
    cypher = Query(cypher_text)
    config.log.info("subgraph_expand", seeds=len(seed_uuids), depth=depth, agent=scope.agent_id)

    try:
        async with config.driver.session() as session:
            result = await session.run(
                cypher,
                seed_uuids=seed_uuids,
                group_ids=group_ids,
                limit=result_limit,
            )
            records = await result.data()
        return _parse_subgraph_records(records, seed_uuids, depth, scope)
    except Neo4jError as exc:
        config.log.exception("subgraph_expand_failed", error=str(exc))
        return SubgraphResult(nodes=[], edges=[], seed_uuids=seed_uuids, depth_used=depth)


async def get_obligation_chain(
    config: Neo4jSubgraphConfig,
    entity_name: str,
    group_ids: list[str],
    scope: MemoryScope,
) -> SubgraphResult:
    """Find and expand obligation chain for a named entity.

    Args:
        config: Neo4j subgraph configuration with driver.
        entity_name: Entity name to search for.
        group_ids: Neo4j group_id values to include.
        scope: MemoryScope controlling traversal depth.

    Returns:
        SubgraphResult with obligation chain, or empty if not found.
    """
    find_cypher = """
    MATCH (n)
    WHERE toLower(n.name) CONTAINS toLower($entity_name)
      AND n.group_id IN $group_ids
      AND coalesce(n._document_deletion_inactive, false) = false
    RETURN n.uuid AS uuid LIMIT 5
    """
    try:
        async with config.driver.session() as session:
            result = await session.run(find_cypher, entity_name=entity_name, group_ids=group_ids)
            rows = await result.data()
        seed_uuids = [r["uuid"] for r in rows if r.get("uuid")]
        if not seed_uuids:
            return SubgraphResult(nodes=[], edges=[], seed_uuids=[], depth_used=0)
        return await expand_from_seeds(config, seed_uuids, scope, group_ids)
    except Neo4jError as exc:
        config.log.exception("obligation_chain_failed", error=str(exc))
        return SubgraphResult(nodes=[], edges=[], seed_uuids=[], depth_used=0)


async def detect_conflicts(
    config: Neo4jSubgraphConfig,
    group_ids: list[str],
) -> list[dict[str, object]]:
    """Find circular obligations and multi-hop override chains.

    Args:
        config: Neo4j subgraph configuration with driver.
        group_ids: Neo4j group_id values to check.

    Returns:
        List of conflict dictionaries with from_name, to_name, conflict_type.
    """
    cypher = """
    MATCH (a)-[r1:OWES]->(b)-[r2:OWES]->(a)
    WHERE a.group_id IN $group_ids
      AND coalesce(a._document_deletion_inactive, false) = false
      AND coalesce(b._document_deletion_inactive, false) = false
      AND coalesce(r1._document_deletion_inactive, false) = false
      AND coalesce(r2._document_deletion_inactive, false) = false
    RETURN a.name AS from_name, b.name AS to_name, 'circular_obligation' AS conflict_type
    UNION
    MATCH path=(c1)-[:OVERRIDDEN_BY*2..]->(c3)
    WHERE c1.group_id IN $group_ids
      AND all(n IN nodes(path) WHERE coalesce(n._document_deletion_inactive, false) = false)
      AND all(r IN relationships(path) WHERE coalesce(r._document_deletion_inactive, false) = false)
    RETURN c1.name AS from_name, c3.name AS to_name, 'override_chain' AS conflict_type
    LIMIT 20
    """
    try:
        async with config.driver.session() as session:
            result = await session.run(cypher, group_ids=group_ids)
            return await result.data()
    except Neo4jError as exc:
        config.log.warning("conflict_detection_failed", error=str(exc))
        return []


# ============================================================================
# Private: Helpers
# ============================================================================


class Neo4jSubgraphConfig(BaseModel):
    """Configuration container for Neo4j subgraph operations.

    This replaces the Neo4jSubgraphExpander class. It holds the driver
    and logger reference, allowing DI via Annotated dependencies.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        frozen=True,
    )

    driver: AsyncDriver
    log: BoundLogger


def _parse_subgraph_records(
    records: list[dict[str, object]],
    seed_uuids: list[str],
    depth: int,
    scope: MemoryScope,
) -> SubgraphResult:
    """Parse raw Neo4j records into SubgraphResult.

    Filters nodes by MemoryScope entity type allowlist.
    Deduplicates edges.

    Args:
        records: Raw Neo4j query results.
        seed_uuids: Original seed UUIDs.
        depth: Depth used in traversal.
        scope: MemoryScope for entity type filtering.

    Returns:
        Structured SubgraphResult.
    """
    seen_nodes: dict[str, SubgraphNode] = {}
    seen_edges: set[tuple[str, str, str]] = set()
    edges: list[SubgraphEdge] = []

    for row in records:
        node_uuid = cast("str", row.get("node_uuid", ""))
        node_props = cast("dict[str, Any]", row.get("node_props") or {})
        entity_type = node_props.get("entity_type", "")
        if entity_type and not scope.allows_entity_type(entity_type):
            continue
        if node_uuid and node_uuid not in seen_nodes:
            seen_nodes[node_uuid] = SubgraphNode(
                uuid=node_uuid,
                name=cast("str", row.get("node_name") or ""),
                group_id=cast("str | None", row.get("group_id")),
                labels=cast("list[str]", row.get("node_labels") or []),
                properties=node_props,
            )
        rel_type = cast("str | None", row.get("rel_type"))
        rel_from = cast("str | None", row.get("rel_from"))
        rel_to = cast("str | None", row.get("rel_to"))
        if rel_type and rel_from and rel_to:
            key = (rel_from, rel_to, rel_type)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append(
                    SubgraphEdge(
                        from_uuid=rel_from,
                        to_uuid=rel_to,
                        rel_type=rel_type,
                        properties=cast("dict[str, Any]", row.get("rel_props") or {}),
                    )
                )

    return SubgraphResult(
        nodes=list(seen_nodes.values()),
        edges=edges,
        seed_uuids=seed_uuids,
        depth_used=depth,
    )
