from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from returns.result import Failure, Success
from sqlalchemy import select, update

from app.capabilities.ai.evaluation.retrieval_feedback import (
    build_retrieval_feedback_refresh_export,
)
from app.capabilities.ai.evaluation.schema import GoldenSet
from app.features.audit.adapters.outbound.postgres.models import AuditLog
from app.features.audit.adapters.outbound.postgres.retrieval_feedback import (
    load_retrieval_feedback_audit_snapshot,
)
from app.features.audit.module import build_audit_reader, build_audit_recorder
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_models import (
    RetrievalFeedbackQueue,
    RetrievalFeedbackTerminalReview,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_queue import (
    RetrievalFeedbackQueueQuery,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_reconciliation import (
    reconcile_retrieval_feedback_projection,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_service import (
    RetrievalFeedbackService,
)
from app.features.documents.application.retrieval.feedback import (
    RetrievalFeedbackDecision,
    RetrievalFeedbackKind,
)
from app.features.documents.domain.errors import DocumentConflictError

if TYPE_CHECKING:
    from typing import Any
    from uuid import UUID

pytestmark = [pytest.mark.integration, pytest.mark.requires_db]


def _service(session: Any) -> RetrievalFeedbackService:
    return RetrievalFeedbackService(
        recorder=build_audit_recorder(session),
        reader=build_audit_reader(session),
        session=session,
    )


async def _capture(
    session: Any,
    *,
    tenant_id: str,
    user_id: str,
    query: str,
    key: str,
    kind: RetrievalFeedbackKind = RetrievalFeedbackKind.REJECTED,
) -> UUID:
    result = await _service(session).capture(
        tenant_id=tenant_id,
        user_id=user_id,
        allowed_document_ids=("document-a",),
        query=query,
        kind=kind,
        served_chunk_ids=("chunk-a",),
        served_document_ids=("document-a",),
        evidence_policy="mechanically_verified",
        idempotency_key=key,
    )
    assert isinstance(result, Success)
    return result.unwrap().signal_id


async def _assert_queue_and_export(
    session: Any,
    *,
    tenant: str,
    order: list[UUID],
    legacy_id: UUID,
    other_tenant_id: UUID,
    promoted_id: UUID,
    rejected_id: UUID,
    pending_id: UUID,
    now: datetime,
) -> None:
    queue = RetrievalFeedbackQueueQuery(
        session=session,
        cursor_secret=b"acceptance-only-signing-secret",
        console_enabled=True,
    )
    first_page_result = await queue.list_page(tenant_id=tenant, page_size=2)
    assert isinstance(first_page_result, Success)
    first_page = first_page_result.unwrap()
    assert [item.signal_id for item in first_page.items] == order[:2]
    assert first_page.next_cursor is not None
    assert all(
        "answer" not in item.model_dump() and "evidence" not in item.model_dump()
        for item in first_page.items
    )

    continuation = await queue.list_page(
        tenant_id=tenant,
        page_size=2,
        cursor=first_page.next_cursor,
    )
    assert isinstance(continuation, Success)
    assert [item.signal_id for item in continuation.unwrap().items] == [*order[2:], legacy_id]

    filtered = await queue.list_page(
        tenant_id=tenant,
        page_size=10,
        kind="citation_clicked",
        status="pending",
        date_from=now - timedelta(days=1),
        date_to=now + timedelta(days=1),
    )
    assert isinstance(filtered, Success)
    assert [item.signal_id for item in filtered.unwrap().items] == [legacy_id]

    foreign_tenant = await queue.list_page(
        tenant_id="tenant-acceptance-b",
        page_size=10,
    )
    assert isinstance(foreign_tenant, Success)
    assert [item.signal_id for item in foreign_tenant.unwrap().items] == [other_tenant_id]

    wrong_tenant_cursor = await queue.list_page(
        tenant_id="tenant-acceptance-b",
        page_size=2,
        cursor=first_page.next_cursor,
    )
    assert isinstance(wrong_tenant_cursor, Failure)
    wrong_filter_cursor = await queue.list_page(
        tenant_id=tenant,
        page_size=2,
        kind="accepted",
        cursor=first_page.next_cursor,
    )
    assert isinstance(wrong_filter_cursor, Failure)

    terminal_rows = (
        (
            await session.execute(
                select(RetrievalFeedbackTerminalReview).where(
                    RetrievalFeedbackTerminalReview.signal_id.in_((promoted_id, rejected_id))
                )
            )
        )
        .scalars()
        .all()
    )
    assert {row.signal_id for row in terminal_rows} == {promoted_id, rejected_id}

    snapshot = await load_retrieval_feedback_audit_snapshot(session)
    base = GoldenSet(version="acceptance-source-v1", queries=[])
    export = build_retrieval_feedback_refresh_export(
        golden_set=base,
        audit_snapshot=snapshot,
        export_version="acceptance-run-1",
    )
    assert export.promoted_case_ids == (f"direct_answer-feedback-{promoted_id}",)
    assert len(export.candidate_set.queries) == 1
    candidate = export.candidate_set.queries[0]
    assert candidate.case_id == f"direct_answer-feedback-{promoted_id}"
    assert candidate.provenance is not None
    assert candidate.provenance.annotators.legal_sme_entailment == "pending-sme"
    assert base.version == "acceptance-source-v1"
    assert base.queries == []
    assert pending_id not in export.promoted_case_ids


async def test_feedback_api_projection_and_frozen_export_acceptance(
    retrieval_feedback_sessions: Any,
) -> None:
    tenant = "tenant-acceptance-a"
    async with retrieval_feedback_sessions() as session:
        retry_signal_id = await _capture(
            session,
            tenant_id=tenant,
            user_id="search-user",
            query="retry-safe query",
            key="stable-action-1",
        )
        await session.commit()

        replay = await _service(session).capture(
            tenant_id=tenant,
            user_id="search-user",
            allowed_document_ids=("document-a",),
            query="retry-safe query",
            kind=RetrievalFeedbackKind.REJECTED,
            served_chunk_ids=("chunk-a",),
            served_document_ids=("document-a",),
            evidence_policy="mechanically_verified",
            idempotency_key="stable-action-1",
        )
        assert isinstance(replay, Success)
        assert replay.unwrap().signal_id == retry_signal_id
        await session.commit()

        mismatch = await _service(session).capture(
            tenant_id=tenant,
            user_id="search-user",
            allowed_document_ids=("document-a",),
            query="different payload",
            kind=RetrievalFeedbackKind.REJECTED,
            served_chunk_ids=("chunk-a",),
            served_document_ids=("document-a",),
            evidence_policy="mechanically_verified",
            idempotency_key="stable-action-1",
        )
        assert isinstance(mismatch, Failure)
        assert isinstance(mismatch.failure(), DocumentConflictError)
        await session.rollback()

        promoted_id = await _capture(
            session,
            tenant_id=tenant,
            user_id="search-user",
            query="promotion candidate",
            key="stable-action-2",
        )
        rejected_id = await _capture(
            session,
            tenant_id=tenant,
            user_id="search-user",
            query="rejected candidate",
            key="stable-action-3",
        )
        pending_id = await _capture(
            session,
            tenant_id=tenant,
            user_id="search-user",
            query="still pending candidate",
            key="stable-action-4",
        )
        other_tenant_id = await _capture(
            session,
            tenant_id="tenant-acceptance-b",
            user_id="other-search-user",
            query="private other tenant query",
            key="stable-action-5",
        )

        now = datetime(2026, 1, 15, 12, tzinfo=UTC)
        order = [retry_signal_id, promoted_id, rejected_id, pending_id]
        for index, signal_id in enumerate(order):
            await session.execute(
                update(RetrievalFeedbackQueue)
                .where(RetrievalFeedbackQueue.signal_id == signal_id)
                .values(captured_at=now + timedelta(seconds=index))
            )

        legacy_id = uuid4()
        session.add(
            AuditLog(
                id=uuid4(),
                entity_type="retrieval_feedback",
                entity_id=str(legacy_id),
                action="retrieval_feedback.captured",
                user_id="legacy-user",
                metadata_={
                    "tenant_id": tenant,
                    "kind": "citation_clicked",
                    "query": "legacy query retained only in audit",
                    "served_chunk_ids": ["legacy-chunk"],
                    "served_document_ids": ["legacy-document"],
                    "evidence_policy": "mechanically_verified",
                    "answer_text": "must never surface in the queue",
                    "evidence_text": "must never surface in the queue",
                },
                created_at=now + timedelta(seconds=4),
            )
        )
        await session.flush()
        assert await reconcile_retrieval_feedback_projection(session) >= 1

        # A legacy capture has no idempotency identity fabricated by repair.
        legacy_row = await session.get(RetrievalFeedbackQueue, legacy_id)
        assert legacy_row is not None
        assert legacy_row.idempotency_key is None
        assert legacy_row.request_fingerprint is None

        promote = await _service(session).review(
            signal_id=promoted_id,
            tenant_id=tenant,
            reviewer_id="reviewer-a",
            decision=RetrievalFeedbackDecision.PROMOTE,
            expected_chunk_ids=("expected-chunk",),
            expected_document_ids=("expected-document",),
            document_kind="contracts",
            difficulty="medium",
            notes="Accepted after checking served evidence.",
            jurisdiction="CA",
            reason="Evidence supports the expected result.",
        )
        assert isinstance(promote, Success)
        reject = await _service(session).review(
            signal_id=rejected_id,
            tenant_id=tenant,
            reviewer_id="reviewer-a",
            decision=RetrievalFeedbackDecision.REJECT,
            expected_chunk_ids=(),
            expected_document_ids=(),
            document_kind=None,
            difficulty=None,
            notes=None,
            jurisdiction=None,
            reason="Insufficient evidence.",
        )
        assert isinstance(reject, Success)
        await session.commit()

        await _assert_queue_and_export(
            session,
            tenant=tenant,
            order=order,
            legacy_id=legacy_id,
            other_tenant_id=other_tenant_id,
            promoted_id=promoted_id,
            rejected_id=rejected_id,
            pending_id=pending_id,
            now=now,
        )
