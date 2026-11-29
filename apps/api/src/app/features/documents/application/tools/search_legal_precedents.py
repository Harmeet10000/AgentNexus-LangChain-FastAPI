"""
Tool: search_legal_precedents

Compliance agent tool.  Retrieval-first — no hallucinations allowed.

Data sources (Section 8.7 — both Postgres and Graphiti):
  1. Graphiti: precedent chains from user's prior approved documents
     → how similar clauses were handled before, cross-document patterns
  2. Postgres statutes table: exact statute applicability lookups
     → statute text, section numbers, jurisdiction metadata

Guardrail (Section 8.7):
  If total_sources < _MIN_SOURCE_THRESHOLD:
      return "Insufficient legal basis" signal in ToolResult

The tool is idempotency-guarded.  The LLM cannot distinguish a cached
result from a live retrieval — nor should it.  Determinism is the goal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolArg, tool
from langchain_core.tools.base import BaseTool

from app.capabilities.retrieval.graphiti.schemas import GraphitiAvailability, GraphitiSearchOutcome
from app.features.documents.application.ports.legal_corpus import (
    LegalCorpusReader,
    LegalCorpusUnavailableError,
)
from app.platform.observability.degradation import GRAPHITI_UNAVAILABLE, record_degradation
from app.platform.observability.logging import logger
from app.platform.resilience.idempotency import IdempotencyGuard, ToolResult

from .authorization import ToolRuntimeContext, trusted_tool_context
from .deadlines import GRAPHTI_DEADLINE_MISSED, with_graphiti_deadline

_MIN_SOURCE_THRESHOLD: int = 2
_STATUTE_SEARCH_LIMIT: int = 5

if TYPE_CHECKING:
    from app.capabilities.retrieval.graphiti.client import BoundGraphitiService as GraphitiService


def make_search_legal_precedents_tool(
    graphiti_service: GraphitiService,
    legal_corpus: LegalCorpusReader,
    idempotency: IdempotencyGuard,
) -> BaseTool:
    """Factory: returns @tool with injected infra via closure.

    Call once at lifespan startup.  Store result in ToolRegistry.
    """

    @tool
    async def search_legal_precedents(
        query: str,
        clause_id: str,
        jurisdiction: str,
        *,
        runtime: Annotated[ToolRuntime[ToolRuntimeContext] | None, InjectedToolArg] = None,
        user_id: Annotated[str | None, InjectedToolArg] = None,
        thread_id: Annotated[str | None, InjectedToolArg] = None,
        step_id: Annotated[str | None, InjectedToolArg] = None,
    ) -> dict[str, Any]:
        """Search for legal precedents and statutes relevant to a clause.

        Combines Graphiti knowledge graph (prior approved documents)
        with Postgres statutes table (authoritative legal text).

        Returns sources with citations.  If fewer than 2 sources found,
        sets insufficient_basis=True — the compliance agent MUST NOT
        make a determination without sufficient legal basis.

        Args:
            query: Natural language search query (e.g. 'limitation of liability India')
            clause_id: Clause being analysed (for idempotency key)
            jurisdiction: Target jurisdiction (default: India)
            Runtime identity and document scope are injected by LangGraph and
            are intentionally absent from the model-facing schema.
        """
        authz = trusted_tool_context(
            runtime,
            legacy_user_id=user_id,
            legacy_thread_id=thread_id,
            legacy_step_id=step_id,
        )
        authz.require_operation("evidence.search")
        log = logger.bind(tool="search_legal_precedents", clause_id=clause_id)

        idem_key = IdempotencyGuard.make_key(
            step_id=authz.step_id,
            structural={"clause_id": clause_id, "jurisdiction": jurisdiction},
            content={"query": query},
            user_id=authz.user_id,
            tool_name="search_legal_precedents",
            tenant_id=authz.tenant_id,
            allowed_doc_ids=authz.allowed_doc_ids,
            evidence_policy="mechanically_verified",
            document_versions=authz.document_versions,
            thread_id=authz.thread_id,
            run_id=authz.run_id,
            checkpoint_id=authz.checkpoint_id,
        )
        cached = await idempotency.get(idem_key)
        if cached is not None:
            log.debug("precedent_search_cache_hit")
            return cached.model_dump()

        # --- Graphiti: precedent chains from prior reviewed documents -------
        # Under the explicit Graphiti deadline (harden 5.2): a deadline miss is
        # an unavailable layer — the sufficiency verdict stays basis-unknown,
        # exactly like a transport failure, never a fabricated empty corpus.
        graphiti_results, _deadline_missed = await with_graphiti_deadline(
            "search_legal_precedents",
            lambda: graphiti_service.search_for_precedent_chains(
                query=query,
                user_id=authz.user_id,
                allowed_doc_ids=authz.allowed_doc_ids,
                jurisdiction=jurisdiction,
                num_results=5,
                tenant_id=authz.tenant_id,
                document_versions=tuple(
                    (document_id, version) for document_id, version, _ in authz.document_versions
                ),
                document_contracts=authz.document_contracts,
            ),
        )
        if graphiti_results is GRAPHTI_DEADLINE_MISSED:
            graphiti_results = GraphitiSearchOutcome(
                availability=GraphitiAvailability.UNAVAILABLE,
                coverage={"error": "timeout"},
            )

        # --- Postgres: statute text retrieval --------------------------------
        # Contract (agent-tool-contract): when one leg is unreachable the
        # sufficiency verdict must NOT be computed from the surviving source
        # alone — expose basis-unknown and keep whatever the other leg found.
        unavailable_layers: list[str] = []
        graphiti_availability = getattr(
            graphiti_results, "availability", GraphitiAvailability.AVAILABLE
        )
        if graphiti_availability == GraphitiAvailability.UNAVAILABLE:
            record_degradation(GRAPHITI_UNAVAILABLE, surface="search_legal_precedents")
            unavailable_layers.append("graphiti")
        try:
            statute_matches = await legal_corpus.search_statutes(
                query=query,
                jurisdiction=jurisdiction,
                limit=_STATUTE_SEARCH_LIMIT,
                tenant_id=authz.tenant_id,
                allowed_doc_ids=authz.allowed_doc_ids,
            )
            statute_results = [
                {
                    "id": match.id,
                    "title": match.title,
                    "section_ref": match.section_ref,
                    "excerpt": match.excerpt,
                    "jurisdiction": match.jurisdiction,
                    "act_name": match.act_name,
                    "year": match.year,
                    "rank": match.rank,
                    "source": match.source,
                }
                for match in statute_matches
            ]
        except LegalCorpusUnavailableError:
            log.exception("statute_postgres_search_failed")
            unavailable_layers.append("statutes")
            statute_results = []

        basis_unknown = bool(unavailable_layers)
        if unavailable_layers and not graphiti_results and not statute_results:
            # Every leg failed or answered empty while one was unreachable:
            # report unavailability rather than a fabricated "no results".
            unavailable = ToolResult.unavailable_result(
                reason="no precedent layer available: " + ", ".join(unavailable_layers),
                clause_id=clause_id,
            )
            return unavailable.model_dump()

        total_sources = len(graphiti_results) + len(statute_results)
        insufficient_basis: bool | None = (
            None if basis_unknown else total_sources < _MIN_SOURCE_THRESHOLD
        )

        if insufficient_basis:
            log.warning(
                "precedent_insufficient_basis",
                total_sources=total_sources,
                clause_id=clause_id,
            )

        result = ToolResult.ok(
            data={
                "unavailable_layers": unavailable_layers,
                "basis_unknown": basis_unknown,
                "graphiti_availability": str(graphiti_availability),
                "graphiti_coverage": getattr(graphiti_results, "coverage", {}),
                "precedents": [
                    {
                        "name": r.name,
                        "content": r.content,
                        "relevance_score": r.relevance_score,
                        "source": "graphiti_knowledge_graph",
                    }
                    for r in graphiti_results
                ],
                "statutes": statute_results,
                "total_sources": total_sources,
                "insufficient_basis": insufficient_basis,
                "jurisdiction": jurisdiction,
            },
            tool="search_legal_precedents",
            clause_id=clause_id,
        )

        await idempotency.set(
            key=idem_key,
            result=result,
            tool_name="search_legal_precedents",
            user_id=authz.tenant_id,
            thread_id=authz.thread_id,
            step_id=authz.step_id,
        )

        log.info(
            "precedent_search_complete",
            total_sources=total_sources,
            insufficient_basis=insufficient_basis,
        )
        return result.model_dump()

    return search_legal_precedents
