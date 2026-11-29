"""The AG-UI authorization transaction must finish before SSE body delivery."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Annotated  # noqa: TC003 — FastAPI resolves endpoint annotations at runtime

import pytest
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from httpx import ASGITransport, AsyncClient

from app.features.auth.adapters.inbound.http import dependencies as auth_dependencies
from app.features.documents.adapters.inbound.http import dependencies as document_dependencies
from app.features.documents.adapters.inbound.http.dependencies import (
    get_stream_document_authorization,
)

pytestmark = pytest.mark.unit


async def test_stream_authorization_commits_before_response_body_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function-scoped session cannot commit after an SSE producer closes it."""
    events: list[str] = []
    session = SimpleNamespace(closed=False)
    context = SimpleNamespace(
        user_id="user-1",
        tenant_id="tenant-1",
        thread_id="thread-1",
        session_id="session-1",
    )
    context.for_thread = lambda _thread_id: context
    context.model_copy = lambda *, update: SimpleNamespace(
        **{**context.__dict__, **update},
    )

    async def get_session():
        try:
            yield session
        finally:
            if session.closed:
                events.append("late_commit_on_closed_session")
            else:
                events.append("authorization_commit")
                session.closed = True

    async def current_context() -> object:
        return context

    async def tenant_document_ids(_repo: object, _tenant_id: str) -> tuple[str, ...]:
        return ("document-1",)

    monkeypatch.setattr(document_dependencies, "_tenant_document_ids", tenant_document_ids)
    app = FastAPI()
    app.dependency_overrides[auth_dependencies.get_current_authorization_context] = current_context
    app.dependency_overrides[document_dependencies.get_postgres_db] = get_session

    @app.get("/stream")
    async def stream(
        _authorization: Annotated[object, Depends(get_stream_document_authorization)],
    ) -> StreamingResponse:
        async def body():
            assert session.closed
            events.append("sse_body")
            yield b"data: complete\n\n"

        return StreamingResponse(body(), media_type="text/event-stream")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/stream")

    assert response.status_code == 200
    assert events == ["authorization_commit", "sse_body"]
