"""
Tool: write_clause_episodes

Used by relationship_mapping node to persist clause episodes + edges to Graphiti.

Writes in two phases:
  Phase 1: Parallel clause episode writes (one per segment, N concurrent)
  Phase 2: Sequential relationship edge writes (graph edges depend on episodes existing)

Concurrency strategy (Section async rules):
  - Phase 1 uses asyncio.gather() — bounded, known task set (clause count per doc)
  - A semaphore caps concurrent Graphiti writes at _MAX_CONCURRENT_WRITES
    to avoid overwhelming Neo4j's connection pool

Idempotency:
  - Idempotency key per clause: hash(doc_id + clause_id + user_id)
  - Already-written episodes are skipped without error
  - This makes the relationship_mapping node safely retryable

These are NOT LangChain @tool decorated — they're called directly from
the relationship_mapping node function (not via create_react_agent).
They're structured as an async service function, not a tool, because:
  1. The LLM should never decide WHEN to write — the node always writes
  2. No tool selection ambiguity needed
  3. Batch write pattern doesn't map to single-call @tool interface
"""

from __future__ import annotations

import asyncio
import traceback
from asyncio import TimeoutError as AsyncTimeoutError
from typing import TYPE_CHECKING, Protocol

from graphiti_core.errors import GraphitiError
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, ConfigDict

from app.capabilities.extraction.langextract.langextract_to_graph import GraphIngestionContext
from app.platform.observability.logging import logger
from app.platform.resilience.idempotency import IdempotencyGuard, ToolResult

from .schemas import ClauseEpisodeMetadata, LegalEdgeInput

if TYPE_CHECKING:
    from collections.abc import Mapping


class _StringValue(Protocol):
    @property
    def value(self) -> str: ...


class _CitationView(Protocol):
    @property
    def source(self) -> str: ...

    @property
    def confidence(self) -> float: ...


class _ClauseSegmentView(Protocol):
    @property
    def clause_id(self) -> str: ...

    @property
    def contract_index(self) -> int | None: ...

    @property
    def clause_type(self) -> _StringValue: ...

    @property
    def text(self) -> str: ...


class _LegalRelationshipView(Protocol):
    @property
    def edge_id(self) -> str: ...

    @property
    def contract_index(self) -> int | None: ...

    @property
    def from_node(self) -> str: ...

    @property
    def relationship(self) -> _StringValue: ...

    @property
    def to_node(self) -> str: ...

    @property
    def clause_id(self) -> str: ...

    @property
    def citation(self) -> _CitationView: ...


class GraphitiService(Protocol):
    """Graphiti write operations needed by the clause memory writer."""

    async def write_clause_episode(
        self,
        clause_text: str,
        metadata: ClauseEpisodeMetadata,
    ) -> str: ...

    async def write_relationship_edge(self, edge: LegalEdgeInput) -> str: ...


_MAX_CONCURRENT_WRITES: int = 5
_GRAPHITI_WRITE_ERRORS = (
    GraphitiError,
    Neo4jError,
    AsyncTimeoutError,
    OSError,
    RuntimeError,
    ValueError,
    AttributeError,
)


class ClauseWriteResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    clause_id: str
    episode_uuid: str
    success: bool
    error: str | None = None


class RelationshipWriteResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    edge_id: str
    episode_uuid: str
    success: bool
    error: str | None = None


async def write_clause_episodes_to_graphiti[
    SegmentT: _ClauseSegmentView,
    RelationshipT: _LegalRelationshipView,
](
    segments: list[SegmentT],
    relationships: list[RelationshipT],
    ctx: GraphIngestionContext,
    *,
    graphiti_service: GraphitiService,
    idempotency: IdempotencyGuard,
    edge_spans: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[list[ClauseWriteResult], list[RelationshipWriteResult]]:
    """Write clause episodes + relationship edges to Graphiti.

    ``edge_spans`` optionally maps ``edge_id -> (char_start, char_end)`` so
    relationship edges persist the char interval that grounds them in the
    source boundary text.

    Returns (clause_results, relationship_results).
    Partial failures are recorded per-item — caller decides on retry.
    """
    ctx = GraphIngestionContext.model_validate(ctx)
    log = logger.bind(
        doc_id=ctx.document_id,
        clause_count=len(segments),
        relationship_count=len(relationships),
    )

    # Phase 1: Parallel clause episode writes (bounded by semaphore)
    sem = asyncio.Semaphore(_MAX_CONCURRENT_WRITES)
    clause_tasks = [
        _write_single_clause_episode(
            segment=seg,
            doc_id=ctx.document_id,
            user_id=ctx.user_id,
            tenant_id=ctx.tenant_id,
            document_version=ctx.document_version,
            thread_id=ctx.thread_id,
            jurisdiction=ctx.jurisdiction,
            document_type=ctx.document_type,
            human_reviewed=ctx.human_reviewed,
            graphiti_service=graphiti_service,
            idempotency=idempotency,
            sem=sem,
        )
        for seg in segments
    ]
    clause_results: list[ClauseWriteResult] = list(
        await asyncio.gather(*clause_tasks, return_exceptions=False)
    )
    successful_clauses = sum(1 for r in clause_results if r.success)
    log.info("clause_episodes_written", successful=successful_clauses, total=len(segments))

    # Phase 2: Relationship edges (sequential — edges reference episode entities)
    spans = edge_spans or {}
    rel_results: list[RelationshipWriteResult] = []
    for rel in relationships:
        result = await _write_single_relationship_edge(
            relationship=rel,
            doc_id=ctx.document_id,
            user_id=ctx.user_id,
            thread_id=ctx.thread_id,
            tenant_id=ctx.tenant_id,
            document_version=ctx.document_version,
            span=spans.get(rel.edge_id),
            graphiti_service=graphiti_service,
            idempotency=idempotency,
        )
        rel_results.append(result)

    successful_rels = sum(1 for r in rel_results if r.success)
    log.info(
        "relationship_edges_written",
        successful=successful_rels,
        total=len(relationships),
    )

    return clause_results, rel_results


async def _write_single_clause_episode(
    segment: _ClauseSegmentView,
    *,
    doc_id: str,
    user_id: str,
    tenant_id: str,
    document_version: int,
    thread_id: str,
    jurisdiction: str,
    document_type: str,
    human_reviewed: bool,
    graphiti_service: GraphitiService,
    idempotency: IdempotencyGuard,
    sem: asyncio.Semaphore,
) -> ClauseWriteResult:
    idem_key = IdempotencyGuard.make_key(
        step_id=f"clause_episode:{segment.clause_id}",
        structural={
            "doc_id": doc_id,
            "tenant_id": tenant_id,
            "document_version": document_version,
            "contract_index": segment.contract_index,
            "clause_id": segment.clause_id,
        },
        content=None,
        user_id=user_id,
    )

    async with sem:
        try:
            cached = await idempotency.get(idem_key)
            if cached is not None and cached.success:
                return ClauseWriteResult(
                    clause_id=segment.clause_id,
                    episode_uuid=cached.data.get("episode_uuid", ""),
                    success=True,
                )

            metadata = ClauseEpisodeMetadata(
                doc_id=doc_id,
                tenant_id=tenant_id,
                document_version=document_version,
                contract_index=segment.contract_index,
                clause_id=segment.clause_id,
                clause_type=segment.clause_type.value,
                jurisdiction=jurisdiction,
                document_type=document_type,
                user_id=user_id,
                thread_id=thread_id,
                human_reviewed=human_reviewed,
                trust_score=0.9 if human_reviewed else 0.5,
            )
            uuid = await graphiti_service.write_clause_episode(
                clause_text=segment.text,
                metadata=metadata,
            )

            await idempotency.set(
                key=idem_key,
                result=ToolResult.ok(
                    data={"episode_uuid": uuid, "clause_id": segment.clause_id},
                ),
                tool_name="write_clause_episode",
                user_id=user_id,
                thread_id=thread_id,
                step_id=f"clause_episode:{segment.clause_id}",
            )
            return ClauseWriteResult(
                clause_id=segment.clause_id,
                episode_uuid=uuid,
                success=True,
            )
        except _GRAPHITI_WRITE_ERRORS as exc:
            exc.add_note(f"clause_id={segment.clause_id}, operation=write_clause_episode")
            exc.add_note(traceback.format_exc())
            logger.bind(
                clause_id=segment.clause_id,
                error_type=type(exc).__name__,
            ).exception("clause_episode_write_failed")
            return ClauseWriteResult(
                clause_id=segment.clause_id,
                episode_uuid="",
                success=False,
                error=str(exc),
            )


async def _write_single_relationship_edge(
    relationship: _LegalRelationshipView,
    *,
    doc_id: str,
    user_id: str,
    thread_id: str,
    tenant_id: str,
    document_version: int,
    span: tuple[int, int] | None = None,
    graphiti_service: GraphitiService,
    idempotency: IdempotencyGuard,
) -> RelationshipWriteResult:
    idem_key = IdempotencyGuard.make_key(
        step_id=f"rel_edge:{relationship.edge_id}",
        structural={
            "doc_id": doc_id,
            "tenant_id": tenant_id,
            "document_version": document_version,
            "contract_index": relationship.contract_index,
            "edge_id": relationship.edge_id,
        },
        content=None,
        user_id=user_id,
    )

    try:
        cached = await idempotency.get(idem_key)
        if cached is not None and cached.success:
            return RelationshipWriteResult(
                edge_id=relationship.edge_id,
                episode_uuid=cached.data.get("episode_uuid", ""),
                success=True,
            )

        edge_input = LegalEdgeInput(
            edge_id=relationship.edge_id,
            from_entity=relationship.from_node,
            relationship=relationship.relationship.value,
            to_entity=relationship.to_node,
            clause_id=relationship.clause_id,
            doc_id=doc_id,
            tenant_id=tenant_id,
            document_version=document_version,
            contract_index=relationship.contract_index,
            user_id=user_id,
            thread_id=thread_id,
            citation_source=relationship.citation.source,
            confidence=relationship.citation.confidence,
            char_start=span[0] if span is not None else None,
            char_end=span[1] if span is not None else None,
        )
        uuid = await graphiti_service.write_relationship_edge(edge_input)

        await idempotency.set(
            key=idem_key,
            result=ToolResult.ok(
                data={"episode_uuid": uuid, "edge_id": relationship.edge_id},
            ),
            tool_name="write_relationship_edge",
            user_id=user_id,
            thread_id=thread_id,
            step_id=f"rel_edge:{relationship.edge_id}",
        )
        return RelationshipWriteResult(
            edge_id=relationship.edge_id,
            episode_uuid=uuid,
            success=True,
        )
    except _GRAPHITI_WRITE_ERRORS as exc:
        exc.add_note(f"edge_id={relationship.edge_id}, operation=write_relationship_edge")
        exc.add_note(traceback.format_exc())
        logger.bind(
            edge_id=relationship.edge_id,
            error_type=type(exc).__name__,
        ).exception("relationship_edge_write_failed")
        return RelationshipWriteResult(
            edge_id=relationship.edge_id,
            episode_uuid="",
            success=False,
            error=str(exc),
        )
