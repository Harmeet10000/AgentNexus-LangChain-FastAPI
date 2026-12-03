"""Safe session summary query and filter-bound cursor contracts."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi import Request, Response
from returns.result import Success
from sqlalchemy.dialects import postgresql

from app.features.agent_saul.adapters.inbound.http.dto import CreateSessionRequest
from app.features.agent_saul.adapters.inbound.http.router import (
    _decode_session_cursor,
    _encode_session_cursor,
    _session_filter_fingerprint,
    create_session,
    list_agent_sessions,
)
from app.features.agent_saul.adapters.outbound.postgres.transcript_repository import (
    PostgresTranscriptRepository,
)
from app.features.agent_saul.application.ports.document_source import DocumentReadiness
from app.features.agent_saul.application.transcript.errors import (
    TranscriptForbiddenError,
    TranscriptNotFoundError,
)
from app.features.agent_saul.application.transcript.models import SessionMeta


async def test_session_preflight_returns_exact_persisted_authorized_scope() -> None:
    async def ensure_document(**kwargs):
        assert kwargs["doc_id"] == "permitted-doc"
        return Success(None)

    async def check_readiness(**kwargs):
        assert kwargs["doc_id"] == "permitted-doc"
        return Success(DocumentReadiness(status="completed"))

    async def ensure_session(**kwargs):
        assert kwargs["document_scope"] == ("permitted-doc",)
        return Success(None)

    result = await create_session(
        body=CreateSessionRequest(
            allowed_doc_ids=["unavailable-doc", "permitted-doc"],
            primary_doc_id="unavailable-doc",
            user_query="What should we review?",
        ),
        document_source=SimpleNamespace(
            ensure_document=ensure_document, check_readiness=check_readiness
        ),
        authorization=SimpleNamespace(user_id="owner", tenant_id="tenant-1"),
        document_authorization=SimpleNamespace(narrow_document_ids=lambda _ids: ("permitted-doc",)),
        transcript_repository=SimpleNamespace(ensure_session=ensure_session),
        request=Request(
            {
                "type": "http",
                "scheme": "https",
                "path": "/api/v2/agent-saul/sessions",
                "headers": [(b"host", b"test")],
            }
        ),
        response=Response(),
    )

    assert result.success
    assert result.data.allowed_doc_ids == ("permitted-doc",)
    assert result.data.primary_doc_id == "permitted-doc"


def test_session_cursor_is_versioned_and_bound_to_filters() -> None:
    fingerprint = _session_filter_fingerprint("cancelled", True, "doc-1")
    updated_at = datetime(2026, 11, 28, tzinfo=UTC)
    cursor = _encode_session_cursor(updated_at, 7, fingerprint)

    assert _decode_session_cursor(cursor, fingerprint) == (updated_at, 7)
    with pytest.raises(ValueError):
        _decode_session_cursor(cursor, _session_filter_fingerprint(None, None, None))


async def test_session_list_applies_filters_and_serializes_only_safe_summary() -> None:
    updated_at = datetime(2026, 11, 28, tzinfo=UTC)

    class Repository:
        def __init__(self) -> None:
            self.filters: dict[str, object] = {}

        async def list_session_summaries(self, **kwargs):
            self.filters = kwargs
            return Success(
                (
                    SessionMeta(
                        row_id=4,
                        session_id="session-1",
                        user_id="owner",
                        tenant_id="tenant-1",
                        document_scope=("doc-1",),
                        status="cancelled",
                        attention_required=True,
                        interrupt_reason="human_review_required",
                        updated_at=updated_at,
                    ),
                )
            )

    repository = Repository()
    result = await list_agent_sessions(
        Response(),
        SimpleNamespace(user_id="owner", tenant_id="tenant-1"),
        SimpleNamespace(allowed_doc_ids=("doc-1",)),
        repository,
        limit=20,
        status="cancelled",
        attention_required=True,
        document_id="doc-1",
        cursor=None,
    )

    assert repository.filters == {
        "user_id": "owner",
        "tenant_id": "tenant-1",
        "authorized_document_ids": ("doc-1",),
        "limit": 21,
        "after_updated_at": None,
        "after_id": None,
        "status": "cancelled",
        "attention_required": True,
        "document_id": "doc-1",
    }
    assert result.data is not None
    assert "session-1" in str(result.data)
    assert "human_review_required" in str(result.data)
    assert "user_id" not in str(result.data)
    assert "content" not in str(result.data)


async def test_two_tenant_session_list_returns_only_selected_owner_tenant() -> None:
    class Repository:
        async def list_session_summaries(self, **kwargs):
            candidates = (
                SessionMeta(
                    row_id=1,
                    session_id="owned-session",
                    user_id="owner",
                    tenant_id="tenant-1",
                    document_scope=("doc-1",),
                    updated_at=datetime(2026, 11, 28, tzinfo=UTC),
                ),
                SessionMeta(
                    row_id=2,
                    session_id="foreign-session",
                    user_id="owner",
                    tenant_id="tenant-2",
                    document_scope=("doc-2",),
                    updated_at=datetime(2026, 11, 27, tzinfo=UTC),
                ),
            )
            return Success(
                tuple(
                    item
                    for item in candidates
                    if item.user_id == kwargs["user_id"]
                    and item.tenant_id == kwargs["tenant_id"]
                    and set(item.document_scope).issubset(kwargs["authorized_document_ids"])
                )
            )

    result = await list_agent_sessions(
        Response(),
        SimpleNamespace(user_id="owner", tenant_id="tenant-1"),
        SimpleNamespace(allowed_doc_ids=("doc-1",)),
        Repository(),
        limit=20,
        status=None,
        attention_required=None,
        document_id=None,
        cursor=None,
    )

    assert result.data is not None
    assert "owned-session" in str(result.data)
    assert "foreign-session" not in str(result.data)


async def test_repository_filters_are_in_the_keyset_select_before_limit() -> None:
    class Result:
        def scalars(self):
            return self

        def all(self):
            return []

    class Session:
        statement = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, statement):
            self.statement = statement
            return Result()

    session = Session()
    repository = PostgresTranscriptRepository(lambda: session)
    result = await repository.list_session_summaries(
        user_id="owner",
        tenant_id="tenant-1",
        authorized_document_ids=("doc-1", "doc-2"),
        limit=21,
        after_updated_at=datetime(2026, 11, 27, tzinfo=UTC),
        after_id=11,
        status="cancelled",
        attention_required=True,
        document_id="doc-1",
    )

    assert result.unwrap() == ()
    sql = str(session.statement.compile(dialect=postgresql.dialect()))
    assert "chat_sessions.tenant_id" in sql
    assert "chat_sessions.user_id" in sql
    assert "chat_sessions.status" in sql
    assert "chat_sessions.attention_required" in sql
    assert "chat_sessions.document_scope <@" in sql
    assert "chat_sessions.document_scope @>" in sql
    assert "ORDER BY chat_sessions.updated_at DESC, chat_sessions.id DESC" in sql
    assert "LIMIT" in sql


async def test_session_detail_authorization_is_non_disclosing() -> None:
    class Result:
        def __init__(self, value):
            self.value = value

        def scalar_one_or_none(self):
            return self.value

    class Session:
        def __init__(self, row):
            self.row = row

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, _statement):
            return Result(self.row)

    row = SimpleNamespace(
        session_id="private-session",
        user_id="owner",
        tenant_id="tenant-1",
        schema_version=1,
    )
    repository = PostgresTranscriptRepository(lambda: Session(row))
    same_tenant = await repository.get_session_meta_for_tenant(
        session_id="private-session", user_id="other", tenant_id="tenant-1"
    )
    assert isinstance(same_tenant.failure(), TranscriptForbiddenError)
    assert same_tenant.failure().message == "session access is not authorized"
    assert not hasattr(same_tenant.failure(), "session_id")

    foreign_repository = PostgresTranscriptRepository(lambda: Session(None))
    foreign = await foreign_repository.get_session_meta_for_tenant(
        session_id="private-session", user_id="other", tenant_id="tenant-2"
    )
    assert isinstance(foreign.failure(), TranscriptNotFoundError)
    assert foreign.failure().message == "transcript session not found"
