from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from returns.result import Failure, Success

from app.features.documents.adapters.inbound.http import dependencies
from app.features.documents.adapters.inbound.http.dto import (
    RetrievalFeedbackQueueRequest,
    RetrievalFeedbackReviewRequest,
)
from app.features.documents.adapters.inbound.http.router import router
from app.features.documents.application.retrieval.feedback import (
    RetrievalFeedbackDecision,
    RetrievalFeedbackReview,
)
from app.features.documents.application.retrieval.queue import (
    RetrievalFeedbackQueueItem,
    RetrievalFeedbackQueuePage,
)
from app.features.documents.domain.errors import DocumentValidationError
from app.platform.http.middleware import register_exception_handlers
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

pytestmark = pytest.mark.unit


class _QueueQuery:
    def __init__(self, page: RetrievalFeedbackQueuePage | None = None) -> None:
        self.page = page or RetrievalFeedbackQueuePage(items=(), next_cursor=None)
        self.calls: list[dict[str, Any]] = []
        self.failure: bool = False

    async def list_page(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.failure:
            return Failure(
                DocumentValidationError(
                    message="cursor is malformed or bound to another query",
                    details={"operation": "retrieval_feedback.queue_read"},
                    source="retrieval_feedback_queue",
                )
            )
        return Success(self.page)


def _item() -> RetrievalFeedbackQueueItem:
    return RetrievalFeedbackQueueItem(
        signal_id=uuid4(),
        captured_at=datetime(2026, 1, 2, tzinfo=UTC),
        kind="rejected",
        status="pending",
        query="bounded query",
        served_chunk_ids=("chunk-a",),
        served_document_ids=("document-a",),
        evidence_policy="mechanically_verified",
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, _QueueQuery, list[str]]]:
    query = _QueueQuery(RetrievalFeedbackQueuePage(items=(_item(),), next_cursor="next-page"))
    scopes: list[str] = []

    class _Limiter:
        def __init__(self, _redis: object) -> None:
            pass

        async def check_limit(
            self, *, identifier: str, burst: int, rate: int, period_seconds: int
        ) -> None:
            scopes.append(identifier)
            assert (burst, rate, period_seconds) == (30, 30, 60)

    monkeypatch.setattr(dependencies, "RateLimitService", _Limiter)
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: SimpleNamespace(RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=True),
    )
    app = FastAPI()
    register_exception_handlers(app)
    app.state.redis = object()
    app.include_router(router)
    app.dependency_overrides[dependencies.get_document_authorization] = lambda: SimpleNamespace(
        tenant_id="tenant-live",
        user_id="reviewer-live",
        has_legal_role=lambda role: role.value == "reviewer",
    )
    app.dependency_overrides[dependencies.get_retrieval_feedback_queue_query] = lambda: query
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client, query, scopes


def test_queue_http_envelope_allowlist_filters_and_tenant_rate_scope(
    client: tuple[TestClient, _QueueQuery, list[str]],
) -> None:
    test_client, query, scopes = client

    response = test_client.get(
        "/search/feedback/queue",
        params={
            "kind": "rejected",
            "status": "pending",
            "captured_from": "2026-01-01T00:00:00Z",
            "captured_to": "2026-01-03T00:00:00+00:00",
            "limit": "7",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["nextCursor"] == "next-page"
    assert body["data"]["hasMore"] is True
    item = body["data"]["items"][0]
    assert set(item) == {
        "signal_id",
        "kind",
        "query",
        "served_chunk_ids",
        "served_document_ids",
        "evidence_policy",
        "captured_at",
        "status",
    }
    assert "answer" not in item
    assert "evidence" not in item
    assert query.calls[0]["tenant_id"] == "tenant-live"
    assert query.calls[0]["page_size"] == 7
    assert query.calls[0]["kind"] == "rejected"
    assert query.calls[0]["status"] == "pending"
    assert scopes == ["retrieval-feedback-queue:tenant:tenant-live"]


def test_queue_rejects_client_tenant_and_out_of_bounds_limit(
    client: tuple[TestClient, _QueueQuery, list[str]],
) -> None:
    test_client, query, _scopes = client

    client_tenant = test_client.get("/search/feedback/queue", params={"tenant_id": "tenant-other"})
    excessive_limit = test_client.get("/search/feedback/queue", params={"limit": "101"})

    assert client_tenant.status_code == 422
    assert excessive_limit.status_code == 422
    assert not query.calls


def test_queue_denies_non_reviewer_and_returns_safe_cursor_failure(
    client: tuple[TestClient, _QueueQuery, list[str]],
) -> None:
    test_client, query, _scopes = client
    app = test_client.app
    app.dependency_overrides[dependencies.get_document_authorization] = lambda: SimpleNamespace(
        tenant_id="tenant-live",
        user_id="reader-live",
        has_legal_role=lambda _role: False,
    )

    forbidden = test_client.get("/search/feedback/queue")
    assert forbidden.status_code == 403
    assert not query.calls

    app.dependency_overrides[dependencies.get_document_authorization] = lambda: SimpleNamespace(
        tenant_id="tenant-live",
        user_id="reviewer-live",
        has_legal_role=lambda _role: True,
    )
    query.failure = True
    mismatch = test_client.get("/search/feedback/queue", params={"cursor": "foreign.cursor"})

    assert mismatch.status_code == 422
    assert mismatch.json()["error"]["message"] == "cursor is malformed or bound to another query"
    assert query.calls[-1]["tenant_id"] == "tenant-live"


def test_queue_flag_off_is_404_and_existing_feedback_routes_remain_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dependencies,
        "get_settings",
        lambda: SimpleNamespace(RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=False),
    )
    app = FastAPI()
    register_exception_handlers(app)
    app.state.redis = object()
    app.include_router(router)
    app.dependency_overrides[dependencies.get_document_authorization] = lambda: SimpleNamespace(
        tenant_id="tenant-live",
        user_id="reviewer-live",
        has_legal_role=lambda _role: True,
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/search/feedback/queue")

    assert response.status_code == 404
    routes = {
        (route.path, method) for route in router.routes for method in getattr(route, "methods", ())
    }
    assert ("/search/feedback", "POST") in routes
    assert ("/search/feedback/review", "POST") in routes
    assert ("/search/feedback/queue", "GET") in routes


def test_queue_request_dto_is_strict_and_bounded() -> None:
    with pytest.raises(ValueError):
        RetrievalFeedbackQueueRequest.model_validate({"limit": 101})
    with pytest.raises(ValueError):
        RetrievalFeedbackQueueRequest.model_validate({"tenant_id": "tenant-other"})


def test_review_log_contains_only_allowlisted_telemetry_fields() -> None:
    from starlette.responses import Response

    from app.features.documents.adapters.inbound.http.router import (
        review_retrieval_feedback,
    )

    events: list[dict[str, object]] = []

    class _Sink:
        def __call__(self, message: object) -> None:
            record = message.record  # type: ignore[attr-defined]
            events.append({"message": record["message"], **record["extra"]})

    class _Service:
        async def review(self, **kwargs: object) -> Success[RetrievalFeedbackReview]:
            return Success(
                RetrievalFeedbackReview(
                    signal_id=kwargs["signal_id"],  # type: ignore[arg-type]
                    decision=RetrievalFeedbackDecision.REJECT,
                    status="rejected",
                    reviewer_id="reviewer-telemetry-test",
                )
            )

    signal_id = uuid4()
    query_marker = "QUERY_SENTINEL_RETRIEVAL_FEEDBACK"
    answer_marker = "ANSWER_SENTINEL_RETRIEVAL_FEEDBACK"
    evidence_marker = "EVIDENCE_SENTINEL_RETRIEVAL_FEEDBACK"
    reason_marker = f"{query_marker} {answer_marker} {evidence_marker}"
    sink_id = logger.add(_Sink(), level="INFO")
    try:
        import asyncio

        asyncio.run(
            review_retrieval_feedback(
                RetrievalFeedbackReviewRequest(
                    signal_id=signal_id,
                    decision=RetrievalFeedbackDecision.REJECT,
                    reason=reason_marker,
                    notes=reason_marker,
                ),
                _Service(),
                SimpleNamespace(
                    tenant_id="tenant-telemetry-test",
                    user_id="reviewer-telemetry-test",
                    has_legal_role=lambda role: role.value == "reviewer",
                ),
                Response(),
            )
        )
    finally:
        logger.remove(sink_id)

    assert len(events) == 1
    event = events[0]
    serialized = repr(event)
    assert str(signal_id) in serialized
    assert "retrieval_feedback.review" in serialized
    assert "outcome" in serialized
    assert query_marker not in serialized
    assert answer_marker not in serialized
    assert evidence_marker not in serialized
