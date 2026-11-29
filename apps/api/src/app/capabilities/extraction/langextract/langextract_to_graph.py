# apps/api/src/app/extraction/langextract/langextract_to_graph.py
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from pydantic import BaseModel, ConfigDict
from returns.result import Failure, Success

from app.capabilities.retrieval.errors import RagValidationError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping
    from typing import Any

    import langextract as lx

    from app.capabilities.retrieval.errors import RagResult


class GraphIngestionContext(BaseModel):
    """Narrow context for graph mapping (langextract + clause-episode writers)."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    document_id: str
    tenant_id: str = ""
    document_version: int = 1
    contract_index: int = 0
    source_url: str = ""
    neo4j_client: object | None = None
    user_id: str
    thread_id: str
    jurisdiction: str = "unspecified"
    document_type: str = "generic"
    human_reviewed: bool = False


class GraphWriter(Protocol):
    """Minimal graph writer contract required by the ingestion adapter."""

    def merge_node(self, node_label: str, properties: Mapping[str, Any]) -> Awaitable[Any]: ...


async def ingest_extractions_to_graph(
    annotated_docs: list[lx.data.AnnotatedDocument],
    ctx: GraphIngestionContext,
) -> RagResult[int]:
    """Convert grounded LangExtract output → property graph nodes/rels."""
    if ctx.neo4j_client is None:
        msg = "GraphIngestionContext.neo4j_client is required"
        return Failure(
            RagValidationError(
                message=msg,
                source="langextract_to_graph",
                details={
                    "document_id": ctx.document_id,
                    "operation": "ingest_extractions_to_graph",
                },
            )
        )
    ingested = 0

    graph_writer = cast("GraphWriter", ctx.neo4j_client)

    for doc in annotated_docs:
        for extraction in doc.extractions:
            if extraction.char_interval is None:
                continue  # Skip ungrounded (hallucinated) extractions

            # Example: PERSON, ORGANIZATION, OBLIGATION, CLAUSE, DATE, etc.
            node_label = extraction.extraction_class.upper()

            # Create node with rich properties + grounding
            node_props = {
                "name": extraction.extraction_text,
                "document_id": ctx.document_id,
                "char_start": extraction.char_interval[0],
                "char_end": extraction.char_interval[1],
                "source_url": ctx.source_url,
                **extraction.attributes,  # e.g., role="counterparty", clause_number="5.2"
            }

            # Merge node
            await graph_writer.merge_node(node_label, node_props)

            # Relationships are extracted by the dedicated second pass
            # (see app.capabilities.extraction.langextract.relationships) and written
            # through the canonical Graphiti writer's sequential phase-2.

            ingested += 1

    return Success(ingested)


#     Best Practice Prompt Strategy for Graphs:

# The multi-pass strategy below is now implemented: pass 1 extracts entities +
# attributes (the ingestion knowledge prompt); the dedicated second pass
# (`app.capabilities.extraction.langextract.relationships`) feeds the pass-1 clause
# identities back as a server-derived inventory and extracts typed
# relationships grounded in char intervals of the boundary text, validated
# fail-closed before the edges reach the canonical Graphiti writer.
# Run two passes with LangExtract:
# Entity + attribute extraction (what you already have).
# Dedicated relationship extraction pass, where you feed back the entities and ask for typed relationships with grounding.
# Why this beats plain vector RAG for legal docs

# Legal contracts have deep interdependencies (obligations, parties, clauses referencing other clauses, temporal constraints, conditions).
# Graph queries excel at traversal (e.g., “Show all obligations linked to Party X across 50 contracts”).
# Grounding from LangExtract reduces hallucinations and enables precise citation back to source text/page.
# You get both structured traversal and semantic search.
# Ingestion Flow:
# Docling preprocessing (already planned).
# LangExtract multi-pass extraction.
# Map to graph + store embeddings of grounded text spans.
# Optional: Periodic graph summarization / community detection for higher-level insights.

# Query Layer: Use LangGraph agents that can do hybrid retrieval (vector + graph traversal) with citation back to source via char_interval.
# Scaling & Reliability:

# Always filter on char_interval is not None.
# Store the full AnnotatedDocument JSONL alongside the graph for audit.
# Use Celery workers with higher CPU/memory for the Docling + LangExtract + graph ingestion pipeline.
# Cache parsed Docling Markdown aggressively.

# This turns your legal document corpus into a true queryable knowledge asset instead of isolated extractions.
