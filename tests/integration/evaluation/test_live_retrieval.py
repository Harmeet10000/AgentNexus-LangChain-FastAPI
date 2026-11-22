"""Liveness proof that evaluation reaches the real document retrieval service.

Deselected by default through the ``requires_db`` marker. The fixture corpus is
inserted in one transaction and rolled back after the report is produced, so the
test exercises PostgreSQL's real retrieval branches without leaving rows behind.
"""

from __future__ import annotations

from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

import pytest
from returns.result import Success
from sqlalchemy import select

from app.capabilities.ai.evaluation.report import EvaluationReport, write_report
from app.capabilities.ai.evaluation.schema import load_golden_set
from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.features.documents.adapters.outbound.postgres.models import UnifiedChunk, UnifiedDocument
from app.features.documents.application.evaluation import (
    run_live_retrieval_eval,
    stored_document_kind,
    stored_jurisdiction,
)
from app.features.documents.application.queries.documents import DocumentQueryService
from app.platform.config import get_settings
from app.platform.db.postgres import init_db

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.language_models import BaseChatModel

    from app.capabilities.ai.evaluation.schema import GoldenQuery

pytestmark = [pytest.mark.integration, pytest.mark.requires_db]

GOLDEN_PATH = Path("evals/golden/legal_retrieval_v1.jsonl")
REPORT_PATH = Path("evals/reports/baseline.json")

_RELEVANT_CONTENT = {
    "contracts": "Duties concerning confidentiality, accrued payment, and indemnity survive termination.",
    "statutes": "Section 73 awards compensation for loss caused by a breach of contract.",
    "judgments": "The court applied legitimate expectation after examining a clear public promise.",
    "filings": "The annual filing identifies supply interruption as a material operating risk.",
}


def _embedding(*, index: int, width: int) -> list[float]:
    values = [0.0] * width
    values[index % width] = 1.0
    return values


def _seed_rows(*, queries: list[GoldenQuery], user_id: str) -> list[object]:
    """Build the corpus named by the golden artifact itself."""
    rows: list[object] = []
    width = get_settings().EMBEDDING_DIMENSION
    for index, query in enumerate(queries):
        document_id = UUID(query.expected_document_ids[0])
        chunk_id = UUID(query.expected_chunk_ids[0])
        jurisdiction = stored_jurisdiction(query.document_kind, query.jurisdiction)
        rows.extend(
            [
                UnifiedDocument(
                    id=document_id,
                    user_id=user_id,
                    title=f"evaluation fixture {query.document_kind}",
                    source_uri=None,
                    object_uri=f"eval://{document_id}",
                    content_hash=f"eval-{uuid4().hex}",
                    document_kind=stored_document_kind(query.document_kind),
                    status="completed",
                    jurisdiction=jurisdiction,
                    contract_type=None,
                    parties=[],
                    metadata_={},
                ),
                UnifiedChunk(
                    id=chunk_id,
                    document_id=document_id,
                    user_id=user_id,
                    # Identity columns exist only once migration 0019 lands; the
                    # hasattr gates keep this fixture green on either side of it.
                    **(
                        {"document_version": 1} if hasattr(UnifiedChunk, "document_version") else {}
                    ),
                    chunk_index=index * 2,
                    chunk_kind=stored_document_kind(query.document_kind),
                    content=_RELEVANT_CONTENT[query.document_kind],
                    preamble="",
                    **({"locus": None} if hasattr(UnifiedChunk, "locus") else {}),
                    clause_type=None,
                    page_no=1,
                    embedding=_embedding(index=index, width=width),
                    metadata_={"jurisdiction": jurisdiction},
                    custom_metadata={},
                    quality_warnings=[],
                    graphiti_episode_id=None,
                    graphiti_verified=False,
                ),
                UnifiedChunk(
                    id=uuid4(),
                    document_id=document_id,
                    user_id=user_id,
                    **(
                        {"document_version": 1} if hasattr(UnifiedChunk, "document_version") else {}
                    ),
                    chunk_index=index * 2 + 1,
                    chunk_kind=stored_document_kind(query.document_kind),
                    content="Administrative boilerplate unrelated to the evaluated legal question.",
                    preamble="",
                    **({"locus": None} if hasattr(UnifiedChunk, "locus") else {}),
                    clause_type=None,
                    page_no=2,
                    embedding=_embedding(index=index + len(queries), width=width),
                    metadata_={"jurisdiction": jurisdiction},
                    custom_metadata={},
                    quality_warnings=[],
                    graphiti_episode_id=None,
                    graphiti_verified=False,
                ),
            ]
        )
    return rows


async def test_live_retrieval_returns_real_identifiers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    golden_result = await load_golden_set(GOLDEN_PATH)
    assert isinstance(golden_result, Success)
    golden = golden_result.unwrap()
    queries = list(golden.queries)
    expected_ids = {identifier for query in queries for identifier in query.expected_chunk_ids}
    user_id = f"eval-probe-{uuid4().hex}"
    width = get_settings().EMBEDDING_DIMENSION

    query_indexes = {query.query: index for index, query in enumerate(queries)}

    async def embed_query(text: str, **_kwargs: object) -> list[float]:
        return _embedding(index=query_indexes[text], width=width)

    def no_model_provider() -> BaseChatModel:
        message = "retrieval evaluation unexpectedly constructed an LLM"
        raise AssertionError(message)

    monkeypatch.setattr(
        import_module("app.features.documents.application.queries.documents"),
        "embed_text",
        embed_query,
    )
    engine, session_local = await init_db()
    async with session_local() as session:
        transaction = await session.begin()
        try:
            session.add_all(_seed_rows(queries=queries, user_id=user_id))
            await session.flush()
            snapshot = {
                str(identifier)
                for identifier in (
                    await session.scalars(
                        select(UnifiedChunk.id).where(UnifiedChunk.user_id == user_id)
                    )
                ).all()
            }
            service = DocumentQueryService(
                repo=DocumentRepository(session),
                llm_factory=cast("Callable[[], BaseChatModel]", no_model_provider),
                redis=None,
                graphiti=None,
            )

            evaluation = await run_live_retrieval_eval(
                service=service,
                user_id=user_id,
                queries=queries,
            )
            retrieved = {
                identifier for row in evaluation.rows for identifier in row.retrieved_chunk_ids
            }
            assert retrieved, "wiring failure: live service returned no identifiers"
            assert retrieved <= snapshot
            assert expected_ids <= retrieved
            for row in evaluation.rows:
                assert set(row.expected_chunk_ids) <= set(row.retrieved_chunk_ids), (
                    "identifiers attributed to the wrong query: "
                    f"{row.query[:60]!r} is missing {set(row.expected_chunk_ids) - set(row.retrieved_chunk_ids)}"
                )

            report = EvaluationReport.from_evaluation(
                evaluation,
                commit_identifier=_commit_identifier(),
                golden_set_version=golden.version,
                timestamp=datetime.now(tz=UTC),
            )
            # The committed baseline report is a pinned artifact; the test proves
            # the write path into an isolated location instead of overwriting it.
            report_path = tmp_path / "baseline.json"
            await write_report(report, report_path)
            assert report_path.is_file()
        finally:
            await transaction.rollback()
    await engine.dispose()


def _resolve_git_dir() -> Path | None:
    """Return the git dir, following a `gitdir:` pointer in worktrees."""
    dot_git = Path(".git")
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        for line in dot_git.read_text(encoding="utf-8").splitlines():
            if line.startswith("gitdir:"):
                target = Path(line.removeprefix("gitdir:").strip())
                return target if target.is_dir() else None
    return None


def _commit_identifier() -> str:
    """Read the current commit without spawning a subprocess."""
    git_dir = _resolve_git_dir()
    if git_dir is None:
        return "unknown"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return "unknown"
    head = head_file.read_text(encoding="utf-8").strip()
    if head.startswith("ref:"):
        ref_path = git_dir / head.removeprefix("ref:").strip()
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()[:12]
        return "unknown"
    return head[:12] if head else "unknown"
