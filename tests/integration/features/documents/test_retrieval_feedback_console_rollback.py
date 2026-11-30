from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.features.audit.adapters.outbound.postgres.models import AuditLog
from app.features.audit.module import build_audit_reader, build_audit_recorder
from app.features.documents.adapters.inbound.http import dependencies
from app.features.documents.adapters.inbound.http.router import router
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_models import (
    RetrievalFeedbackQueue,
    RetrievalFeedbackTerminalReview,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_service import (
    RetrievalFeedbackService,
)
from app.platform.config.settings import Settings
from app.platform.http.middleware import register_exception_handlers

if TYPE_CHECKING:
    from typing import Any

pytestmark = [pytest.mark.integration, pytest.mark.requires_db]


async def test_flag_off_rolls_back_console_surface_but_retains_feedback_contract(
    retrieval_feedback_sessions: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=False,
        ),
    )

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(router)
    app.dependency_overrides[router.limit_retrieval_feedback] = lambda: None
    app.dependency_overrides[dependencies.limit_retrieval_feedback_queue] = lambda: None

    def authorization() -> object:
        return type(
            "Authorization",
            (),
            {
                "tenant_id": "tenant-rollback",
                "user_id": "reviewer-rollback",
                "allowed_doc_ids": ("document-rollback",),
                "has_legal_role": staticmethod(lambda _role: True),
            },
        )()

    app.dependency_overrides[dependencies.get_document_authorization] = authorization

    async def feedback_service() -> Any:
        session = retrieval_feedback_sessions()
        try:
            yield RetrievalFeedbackService(
                recorder=build_audit_recorder(session),
                reader=build_audit_reader(session),
                session=session,
            )
            await session.commit()
        finally:
            await session.close()

    app.dependency_overrides[dependencies.get_retrieval_feedback_service] = feedback_service

    with TestClient(app, raise_server_exceptions=False) as client:
        queue_response = client.get("/search/feedback/queue")
        capture_response = client.post(
            "/search/feedback",
            json={
                "query": "rollback-safe query",
                "kind": "rejected",
                "served_chunk_ids": ["chunk-rollback"],
                "served_document_ids": ["document-rollback"],
                "evidence_policy": "mechanically_verified",
                "idempotency_key": "rollback-action-1",
            },
        )
        assert capture_response.status_code == 200
        signal_id = UUID(capture_response.json()["data"]["signal_id"])
        review_response = client.post(
            "/search/feedback/review",
            json={
                "signal_id": str(signal_id),
                "decision": "reject",
                "reason": "Rollback drill reviewer reason.",
            },
        )

    assert queue_response.status_code == 404
    assert review_response.status_code == 200
    assert review_response.json()["data"]["signal_id"] == str(signal_id)

    async with retrieval_feedback_sessions() as session:
        capture_facts = (
            (
                await session.execute(
                    select(AuditLog).where(
                        AuditLog.entity_type == "retrieval_feedback",
                        AuditLog.entity_id == str(signal_id),
                        AuditLog.action == "retrieval_feedback.captured",
                    )
                )
            )
            .scalars()
            .all()
        )
        decision = await session.get(RetrievalFeedbackTerminalReview, signal_id)
        queue_item = await session.get(RetrievalFeedbackQueue, signal_id)
        assert len(capture_facts) == 1
        assert capture_facts[0].metadata_["query"] == "rollback-safe query"
        assert decision is not None
        assert decision.decision == "reject"
        assert decision.reason == "Rollback drill reviewer reason."
        assert queue_item is not None
        assert queue_item.status == "reviewed"

    defaults = Settings(_env_file=None)
    assert defaults.RETRIEVAL_FEEDBACK_CONSOLE_ENABLED is False
    assert defaults.DOCUMENTS_CONTEXTUAL_PREAMBLE_ENABLED is False
    assert defaults.DOCUMENTS_SECTION_HYDRATION_ENABLED is True
