"""PostgreSQL acceptance coverage for the retrieval-feedback projection.

Run with ``pytest tests/integration/features/documents/test_retrieval_feedback_projection.py
-m integration`` against a disposable database upgraded through migration 0036.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest
from returns.result import Failure, Success
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.features.audit.adapters.outbound.postgres.models import AuditLog
from app.features.audit.module import build_audit_reader, build_audit_recorder
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_models import (
    RetrievalFeedbackQueue,
    RetrievalFeedbackTerminalReview,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_reconciliation import (
    reconcile_retrieval_feedback_projection,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_service import (
    RetrievalFeedbackService,
)
from app.features.documents.application.retrieval.feedback import (
    RetrievalFeedbackDecision,
)
from app.features.documents.domain.errors import DocumentConflictError
from app.platform.db.postgres import get_database_url

pytestmark = [pytest.mark.integration, pytest.mark.requires_db]

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any


@pytest.fixture
async def sessions() -> AsyncIterator[async_sessionmaker[Any]]:
    search_path = os.environ.get("RETRIEVAL_FEEDBACK_TEST_SCHEMA")
    connect_args = (
        {"server_settings": {"search_path": f"{search_path},public"}} if search_path else {}
    )
    engine = create_async_engine(
        get_database_url(flavour="async"), pool_pre_ping=True, connect_args=connect_args
    )
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def test_legacy_audit_facts_reconcile_deterministically_and_idempotently(
    sessions: async_sessionmaker[Any],
) -> None:
    signal_id = uuid4()
    captured_at = datetime(2024, 2, 3, 4, 5, 6, tzinfo=UTC)
    decided_at = datetime(2024, 2, 4, 5, 6, 7, tzinfo=UTC)
    capture = AuditLog(
        id=uuid4(),
        entity_type="retrieval_feedback",
        entity_id=str(signal_id),
        action="retrieval_feedback.captured",
        user_id="legacy-user",
        metadata_={
            "tenant_id": "tenant-legacy",
            "kind": "rejected",
            "query": "legacy query must stay in audit",
            "served_chunk_ids": ["chunk-legacy"],
            "served_document_ids": ["document-legacy"],
            "evidence_policy": "mechanically_verified",
        },
        created_at=captured_at,
    )
    # Equal timestamps exercise the stable audit-ID tie-break used by both the
    # migration and the online repair path.
    first_review_id = UUID(int=1)
    second_review_id = UUID(int=2)
    first_review = AuditLog(
        id=first_review_id,
        entity_type="retrieval_feedback",
        entity_id=str(signal_id),
        action="retrieval_feedback.rejected",
        user_id="legacy-reviewer-first",
        metadata_={"reason": "first immutable decision"},
        created_at=decided_at,
    )
    later_review = AuditLog(
        id=second_review_id,
        entity_type="retrieval_feedback",
        entity_id=str(signal_id),
        action="retrieval_feedback.promoted",
        user_id="legacy-reviewer-second",
        metadata_={"reason": "later conflicting legacy fact"},
        created_at=decided_at,
    )

    async with sessions() as session:
        session.add_all([capture, first_review, later_review])
        await session.flush()

        first_count = await reconcile_retrieval_feedback_projection(
            session, signal_ids=(signal_id,)
        )
        second_count = await reconcile_retrieval_feedback_projection(
            session, signal_ids=(signal_id,)
        )
        queue = await session.get(RetrievalFeedbackQueue, signal_id)
        terminal = await session.get(RetrievalFeedbackTerminalReview, signal_id)
        queue_count = await session.scalar(
            select(func.count())
            .select_from(RetrievalFeedbackQueue)
            .where(RetrievalFeedbackQueue.signal_id == signal_id)
        )
        terminal_count = await session.scalar(
            select(func.count())
            .select_from(RetrievalFeedbackTerminalReview)
            .where(RetrievalFeedbackTerminalReview.signal_id == signal_id)
        )

        assert first_count == second_count == 3
        assert queue is not None
        assert queue.signal_id == signal_id
        assert queue.captured_at == captured_at
        assert queue.status == "reviewed"
        assert queue.idempotency_key is None
        assert queue.request_fingerprint is None
        assert not hasattr(queue, "query")
        assert terminal is not None
        assert terminal.decision == "reject"
        assert terminal.reviewer_id == "legacy-reviewer-first"
        assert terminal.reason == "first immutable decision"
        assert terminal.provenance_signal_id == signal_id
        assert terminal.decided_at == decided_at
        assert queue_count == terminal_count == 1
        await session.commit()


async def test_concurrent_reviewers_commit_one_terminal_fact_and_projection(
    sessions: async_sessionmaker[Any],
) -> None:
    signal_id = uuid4()
    captured_at = datetime.now(UTC) - timedelta(minutes=1)
    async with sessions() as session:
        session.add(
            AuditLog(
                entity_type="retrieval_feedback",
                entity_id=str(signal_id),
                action="retrieval_feedback.captured",
                user_id="search-user",
                metadata_={
                    "tenant_id": "tenant-race",
                    "kind": "rejected",
                    "query": "race query",
                    "served_chunk_ids": ["chunk-race"],
                    "served_document_ids": ["document-race"],
                    "evidence_policy": "mechanically_verified",
                },
                created_at=captured_at,
            )
        )
        session.add(
            RetrievalFeedbackQueue(
                signal_id=signal_id,
                tenant_id="tenant-race",
                user_id="search-user",
                captured_at=captured_at,
                kind="rejected",
                status="pending",
            )
        )
        await session.commit()

    gate = asyncio.Barrier(2)

    async def decide(reviewer_id: str, reason: str):
        async with sessions() as session:
            service = RetrievalFeedbackService(
                recorder=build_audit_recorder(session),
                reader=build_audit_reader(session),
                session=session,
            )
            await gate.wait()
            result = await service.review(
                signal_id=signal_id,
                tenant_id="tenant-race",
                reviewer_id=reviewer_id,
                decision=RetrievalFeedbackDecision.REJECT,
                expected_chunk_ids=(),
                expected_document_ids=(),
                document_kind=None,
                difficulty=None,
                notes=None,
                jurisdiction=None,
                reason=reason,
            )
            if isinstance(result, Success):
                await session.commit()
            else:
                await session.rollback()
            return result

    results = await asyncio.gather(
        decide("reviewer-a", "reason from reviewer a"),
        decide("reviewer-b", "reason from reviewer b"),
    )
    winners = [result for result in results if isinstance(result, Success)]
    losers = [result for result in results if isinstance(result, Failure)]
    assert len(winners) == 1
    assert len(losers) == 1
    assert isinstance(losers[0].failure(), DocumentConflictError)

    async with sessions() as session:
        queue = await session.get(RetrievalFeedbackQueue, signal_id)
        terminal = await session.get(RetrievalFeedbackTerminalReview, signal_id)
        audit_decisions = (
            (
                await session.execute(
                    select(AuditLog).where(
                        AuditLog.entity_type == "retrieval_feedback",
                        AuditLog.entity_id == str(signal_id),
                        AuditLog.action.in_(
                            ("retrieval_feedback.promoted", "retrieval_feedback.rejected")
                        ),
                    )
                )
            )
            .scalars()
            .all()
        )

        assert queue is not None
        assert queue.status == "reviewed"
        assert terminal is not None
        assert terminal.decision == "reject"
        assert terminal.reviewer_id in {"reviewer-a", "reviewer-b"}
        assert terminal.reason in {"reason from reviewer a", "reason from reviewer b"}
        assert terminal.provenance_signal_id == signal_id
        assert len(audit_decisions) == 1
        assert audit_decisions[0].user_id == terminal.reviewer_id
        assert audit_decisions[0].metadata_["reason"] == terminal.reason
        assert audit_decisions[0].metadata_["provenance_signal_id"] == str(signal_id)
