"""HTTP contract tests for the Agent Saul transcript export adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from returns.result import Failure, Success

from app.features.agent_saul.adapters.inbound.agui import dependencies as console_dependencies
from app.features.agent_saul.adapters.inbound.http.dependencies import get_transcript_exporter
from app.features.agent_saul.adapters.inbound.http.router import router
from app.features.agent_saul.application.transcript.errors import (
    TranscriptNotFoundError,
    TranscriptSchemaError,
)
from app.features.agent_saul.application.transcript.export import (
    ExportTranscript,
    TranscriptExportError,
    TranscriptExportRow,
)
from app.features.auth.adapters.inbound.http.dependencies import (
    get_current_authorization_context,
    get_token_claims,
)
from app.features.auth.application.dto.token_claims import TokenClaims

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

    from returns.result import Result

    from app.features.agent_saul.application.transcript.export import TranscriptExportEvent

pytestmark = pytest.mark.unit

SESSION_ID = "session-1"
USER_ID = "user-1"


@pytest.fixture(autouse=True)
def _enable_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        console_dependencies,
        "get_settings",
        lambda: SimpleNamespace(AGENT_CONSOLE_ENABLED=True),
    )


class _PreparedExport:
    def __init__(self, events: tuple[TranscriptExportEvent, ...]) -> None:
        self._events = events
        self.events_calls = 0

    async def events(self) -> AsyncIterator[TranscriptExportEvent]:
        self.events_calls += 1
        for event in self._events:
            yield event


class _FakeExporter:
    def __init__(self, result: Result[Any, Any]) -> None:
        self._result = result
        self.prepare_calls: list[ExportTranscript] = []

    async def prepare(self, request: ExportTranscript) -> Result[Any, Any]:
        self.prepare_calls.append(request)
        return self._result


def _claims() -> TokenClaims:
    return TokenClaims(
        sub=USER_ID,
        jti="jti-1",
        sid="session-token-1",
        role="user",
        permissions=[],
        token_type="access",
    )


def _client(exporter: _FakeExporter) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_transcript_exporter] = lambda: exporter
    app.dependency_overrides[get_token_claims] = _claims
    app.dependency_overrides[get_current_authorization_context] = lambda: SimpleNamespace(
        user_id=USER_ID, tenant_id="tenant-1"
    )
    return TestClient(
        app,
        headers={"origin": "http://testserver", "x-agent-console": "1"},
    )


def test_ownership_preflight_returns_not_found_before_streaming_or_page_read() -> None:
    exporter = _FakeExporter(
        Failure(
            TranscriptNotFoundError(
                message="transcript session not found",
                session_id=SESSION_ID,
            )
        )
    )

    with _client(exporter) as client:
        response = client.get(f"/agent-saul/sessions/{SESSION_ID}/export")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TRANSCRIPT_NOT_FOUND"
    assert exporter.prepare_calls == [
        ExportTranscript(
            session_id=SESSION_ID,
            requesting_user_id=USER_ID,
            requesting_tenant_id="tenant-1",
        )
    ]


def test_schema_preflight_returns_unprocessable_before_streaming_or_page_read() -> None:
    exporter = _FakeExporter(
        Failure(
            TranscriptSchemaError(
                message="unsupported transcript schema",
                operation="get_session_meta",
                expected_version=1,
                found_version=99,
            )
        )
    )

    with _client(exporter) as client:
        response = client.get(f"/agent-saul/sessions/{SESSION_ID}/export")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "TRANSCRIPT_SCHEMA_VERSION"


def test_successful_export_is_ndjson_download_with_snake_case_keys() -> None:
    prepared = _PreparedExport(
        (
            TranscriptExportRow(
                row_id=7,
                turn_seq=2,
                ordinal=1,
                kind="assistant",
                role="assistant",
                content="[REDACTED]",
                tokens_used=42,
                redacted=True,
                extra_metadata={"source": "policy"},
            ),
        )
    )
    exporter = _FakeExporter(Success(prepared))

    with _client(exporter) as client:
        response = client.get(f"/agent-saul/sessions/{SESSION_ID}/export")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-ndjson"
    assert response.headers["content-disposition"] == (
        'attachment; filename="transcript-session-1.ndjson"'
    )
    row = response.text.strip().splitlines()[0]
    assert '"row_id": 7' in row
    assert '"turn_seq": 2' in row
    assert '"tokens_used": 42' in row
    assert '"rowId"' not in row
    assert '"content": "[REDACTED]"' in row
    assert prepared.events_calls == 1


def test_mid_stream_failure_is_emitted_as_typed_error_ndjson() -> None:
    prepared = _PreparedExport(
        (
            TranscriptExportRow(
                row_id=1,
                turn_seq=1,
                ordinal=0,
                kind="user",
                role="user",
                content="question",
                redacted=False,
            ),
            TranscriptExportError(
                code="TRANSCRIPT_DATABASE_ERROR",
                message="transcript read failed",
            ),
        )
    )
    exporter = _FakeExporter(Success(prepared))

    with _client(exporter) as client:
        response = client.get(f"/agent-saul/sessions/{SESSION_ID}/export")

    lines = response.text.strip().splitlines()
    assert response.status_code == 200
    assert lines[-1] == (
        '{"type": "error", "code": "TRANSCRIPT_DATABASE_ERROR", '
        '"message": "transcript read failed"}'
    )
    assert prepared.events_calls == 1


def test_json_transcript_route_returns_keyset_page() -> None:
    class PreparedPage:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def page(self, **_kwargs: object) -> Result[Any, Any]:
            self.calls.append(_kwargs)
            row_id = 7 if _kwargs.get("after_id") is None else 8
            return Success(
                (
                    (
                        TranscriptExportRow(
                            row_id=row_id,
                            turn_seq=2,
                            ordinal=row_id - 6,
                            kind="assistant",
                            role="assistant",
                            content=None,
                            redacted=True,
                        ),
                    ),
                    row_id == 7,
                )
            )

    prepared = PreparedPage()
    exporter = _FakeExporter(Success(prepared))
    with _client(exporter) as client:
        response = client.get(
            f"/agent-saul/sessions/{SESSION_ID}/transcript?limit=1",
            headers={"origin": "http://testserver", "x-agent-console": "1"},
        )
        first_page = response.json()["data"]
        next_response = client.get(
            f"/agent-saul/sessions/{SESSION_ID}/transcript?limit=1&cursor={first_page['nextCursor']}",
            headers={"origin": "http://testserver", "x-agent-console": "1"},
        )

    assert response.status_code == 200
    assert first_page["rows"][0]["row_id"] == 7
    assert first_page["rows"][0]["content"] is None
    assert first_page["rows"][0]["redacted"] is True
    assert first_page["hasMore"] is True
    assert first_page["nextCursor"]
    assert next_response.status_code == 200
    assert next_response.json()["data"]["rows"][0]["row_id"] == 8
    assert next_response.json()["data"]["hasMore"] is False
    assert prepared.calls[1]["after_id"] == 7
