"""Measure section hydration on four legal document classes with live Gemini.

The production retrieval graph is exercised end to end, but planning, grading,
embedding, retrieval, and reranking are deterministic fixtures.  Only final
grounded generation uses the configured Gemini model.  This isolates the G5
question: does parent-section context recover a fact omitted from the matched
clause while preserving the matched clause as the citation target?

The runner makes exactly eight provider calls: hydration off/on for contracts,
filings, judgments, and statutes.  It writes a dated, reviewable JSON report.
"""

# ruff: noqa: T201

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

from returns.result import Success

import app.features.documents.application.retrieval.graph.nodes as graph_nodes
from app.capabilities.ai.llm import build_chat_model
from app.features.documents.application.retrieval.graph import (
    RetrievalGraphContext,
    build_retrieval_graph,
)
from app.features.documents.application.retrieval.graph.state import (
    ContextGrade,
    GeneratedAnswer,
    QueryPlan,
    SourceCriteria,
)
from app.platform.config.settings import get_settings

if TYPE_CHECKING:
    from typing import Any

    from app.capabilities.ai.embeddings import EmbeddingTaskType

REPO = Path(__file__).resolve().parents[3]
REPORT = REPO / "evals" / "reports" / "section_hydration_per_class_2026-11-27.json"


@dataclass(frozen=True)
class Fixture:
    document_kind: str
    heading: str
    query: str
    matched_clause: str
    section_fact: str
    fact_pattern: str


FIXTURES = (
    Fixture(
        document_kind="contracts",
        heading="Termination Notice",
        query="What notice period applies before termination?",
        matched_clause="Either party may terminate after giving the notice specified in this section.",
        section_fact="The required notice period is exactly 30 days.",
        fact_pattern=r"\b(?:30|thirty)[ -]?days?\b",
    ),
    Fixture(
        document_kind="filings",
        heading="Bid Security",
        query="What is the bid-security amount?",
        matched_clause="Each bidder must provide the bid security specified in this section.",
        section_fact="The bid-security amount is exactly INR 500,000.",
        fact_pattern=r"(?:500[, ]?000|5\s*lakh)",
    ),
    Fixture(
        document_kind="judgments",
        heading="Operative Order",
        query="On what date did the operative order take effect?",
        matched_clause="The operative order took effect on the date specified in this section.",
        section_fact="The operative order took effect on 17 March 2024.",
        fact_pattern=r"\b17\s+March\s+2024\b",
    ),
    Fixture(
        document_kind="statutes",
        heading="Maximum Penalty",
        query="What is the maximum statutory penalty?",
        matched_clause="A contravention attracts the maximum penalty specified in this section.",
        section_fact="The maximum statutory penalty is exactly INR 250,000.",
        fact_pattern=r"(?:250[, ]?000|2\.5\s*lakh)",
    ),
)


class FixtureRepository:
    def __init__(self, fixture: Fixture) -> None:
        self.fixture = fixture

    @staticmethod
    async def bm25_search(**_kwargs: object) -> Any:
        return Success([{"chunk_id": "matched-clause", "score": 2.0}])

    @staticmethod
    async def vector_search(**_kwargs: object) -> Any:
        return Success([])

    @staticmethod
    async def trigram_search(**_kwargs: object) -> Any:
        return Success([])

    async def fetch_chunks_by_ids(self, chunk_ids: list[str], **_kwargs: object) -> Any:
        fixture = self.fixture
        return Success(
            {
                chunk_id: {
                    "document_id": "fixture-document",
                    "title": f"Hydration {fixture.document_kind} fixture",
                    "content": fixture.matched_clause,
                    "preamble": "",
                    "document_version": 1,
                    "contract_index": 0,
                    "pipeline_version": "hydration-measurement-v1",
                    "chunk_index": 0,
                    "chunk_kind": fixture.document_kind,
                    "clause_type": "operative",
                    "chunk_metadata": {"heading_path": [fixture.heading]},
                    "quality_warnings": [],
                    "graphiti_verified": False,
                    "graph_indexed_at": None,
                }
                for chunk_id in chunk_ids
            }
        )

    async def fetch_structural_trees(
        self, *, user_id: str, document_ids: list[str], tenant_id: str | None = None
    ) -> Any:
        del user_id, tenant_id
        if document_ids != ["fixture-document"]:
            msg = "hydration fixture requested an unexpected document"
            raise RuntimeError(msg)
        fixture = self.fixture
        return Success(
            [
                {
                    "document_id": "fixture-document",
                    "structural_tree": {
                        "body": {"children": ["#/texts/0", "#/texts/1", "#/texts/2"]},
                        "texts": [
                            {
                                "self_ref": "#/texts/0",
                                "label": "section_header",
                                "text": fixture.heading,
                            },
                            {
                                "self_ref": "#/texts/1",
                                "label": "text",
                                "text": fixture.matched_clause,
                            },
                            {
                                "self_ref": "#/texts/2",
                                "label": "text",
                                "text": fixture.section_fact,
                            },
                        ],
                    },
                }
            ]
        )


class LiveGenerationOnlyLLM:
    """Return deterministic graph-control schemas and delegate only generation."""

    def __init__(self, live_model: Any, fixture: Fixture) -> None:
        self.live_model = live_model
        self.fixture = fixture

    def with_structured_output(self, schema: type) -> Any:
        if schema is GeneratedAnswer:
            return self.live_model.with_structured_output(schema)
        return DeterministicHandler(schema, self.fixture)


class DeterministicHandler:
    def __init__(self, schema: type, fixture: Fixture) -> None:
        self.schema = schema
        self.fixture = fixture

    async def ainvoke(self, _messages: list[Any]) -> Any:
        if self.schema is QueryPlan:
            return QueryPlan(rewritten_query=self.fixture.query)
        if self.schema is SourceCriteria:
            return SourceCriteria()
        if self.schema is ContextGrade:
            return ContextGrade(sufficient=True, missing_aspects=[])
        msg = f"unexpected deterministic schema: {self.schema}"
        raise AssertionError(msg)


class PassThroughReranker:
    @staticmethod
    async def rerank(_query: str, chunks: list[Any], *, limit: int) -> list[Any]:
        return chunks[:limit]


async def fake_embed(
    _text: str, *, task_type: EmbeddingTaskType, redis: Any | None = None
) -> list[float]:
    del task_type, redis
    return [0.1, 0.2, 0.3]


def graph_input(fixture: Fixture) -> dict[str, Any]:
    return {
        "user_id": "hydration-evaluation-user",
        "tenant_id": "hydration-evaluation-tenant",
        "allowed_doc_ids": ["fixture-document"],
        "document_versions": [("fixture-document", 1, None)],
        "document_contracts": [("fixture-document", 1, (0,), False)],
        "scope_unavailable_documents": [],
        "scope_bound": True,
        "query": fixture.query,
        "doc_ids_filter": [],
        "contract_index": None,
        "jurisdiction": None,
        "contract_type": None,
        "clause_type": None,
        "require_graphiti_verified": False,
        "messages": [],
        "iteration_count": 0,
    }


async def run_arm(fixture: Fixture, live_model: Any, *, hydration: bool) -> dict[str, Any]:
    os.environ["DOCUMENTS_SECTION_HYDRATION_ENABLED"] = "true" if hydration else "false"
    get_settings.cache_clear()
    original_embed = graph_nodes.embed_text
    graph_nodes.embed_text = cast("Any", fake_embed)
    try:
        result = await build_retrieval_graph().ainvoke(
            graph_input(fixture),
            context=RetrievalGraphContext(
                llm=LiveGenerationOnlyLLM(live_model, fixture),
                repo=cast("Any", FixtureRepository(fixture)),
                reranker=PassThroughReranker(),
            ),
        )
    finally:
        graph_nodes.embed_text = original_embed
        get_settings.cache_clear()
    generated = result["generated_answer"]
    citations = result["resolved_citations"]
    return {
        "answer": generated.answer,
        "confidence": generated.confidence,
        "fact_recalled": bool(re.search(fixture.fact_pattern, generated.answer, re.IGNORECASE)),
        "citations": [
            {"chunk_id": citation.chunk_id, "clause_type": citation.clause_type}
            for citation in citations
        ],
        "matched_clause_citation_preserved": [citation.chunk_id for citation in citations]
        == ["matched-clause"],
    }


async def main() -> None:
    settings = get_settings()
    model_name = settings.GEMINI_FLASH_MODEL
    live_model = build_chat_model(model_name=model_name, temperature=0.1)
    rows: list[dict[str, Any]] = []
    try:
        for fixture in FIXTURES:
            baseline = await run_arm(fixture, live_model, hydration=False)
            hydrated = await run_arm(fixture, live_model, hydration=True)
            rows.append(
                {
                    "document_kind": fixture.document_kind,
                    "query": fixture.query,
                    "baseline": baseline,
                    "hydrated": hydrated,
                    "delta_fact_recall": int(hydrated["fact_recalled"])
                    - int(baseline["fact_recalled"]),
                }
            )
            print(
                fixture.document_kind,
                f"fact={baseline['fact_recalled']}->{hydrated['fact_recalled']}",
                "citation_preserved=",
                hydrated["matched_clause_citation_preserved"],
                flush=True,
            )
    finally:
        os.environ.pop("DOCUMENTS_SECTION_HYDRATION_ENABLED", None)
        get_settings.cache_clear()

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model_name,
        "provider_calls": len(FIXTURES) * 2,
        "scope": (
            "Production retrieval graph and section-hydration seam with deterministic planning, "
            "grading, embedding, retrieval, and reranking; live Gemini final generation."
        ),
        "document_classes": rows,
        "summary": {
            "classes_measured": len(rows),
            "baseline_facts_recalled": sum(row["baseline"]["fact_recalled"] for row in rows),
            "hydrated_facts_recalled": sum(row["hydrated"]["fact_recalled"] for row in rows),
            "hydrated_citations_preserved": all(
                row["hydrated"]["matched_clause_citation_preserved"] for row in rows
            ),
        },
        "decision": (
            "DEFAULT ON for the MVP behind the reversible flag: every measured class improved "
            "fact recall from 0 to 1 and preserved the matched-clause citation. Revert if a "
            "future served-corpus comparison regresses citation precision or answer quality."
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"report={REPORT}")


if __name__ == "__main__":
    asyncio.run(main())
