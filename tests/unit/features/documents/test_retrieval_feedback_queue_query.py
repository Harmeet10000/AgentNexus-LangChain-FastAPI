from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

from returns.result import Failure
from sqlalchemy.dialects import postgresql

from app.features.documents.adapters.outbound.postgres.retrieval_feedback_queue import (
    RetrievalFeedbackQueueQuery,
)
from app.features.documents.domain.errors import DocumentNotFoundError, DocumentValidationError

if TYPE_CHECKING:
    from typing import Any


class _Rows:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def mappings(self) -> _Rows:
        return self

    def all(self) -> list[dict[str, object]]:
        return self._rows


class _Session:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.statements: list[Any] = []

    async def execute(self, statement: Any) -> _Rows:
        self.statements.append(statement)
        return _Rows(self.rows)


def _row(*, signal_id=None, captured_at: datetime | None = None) -> dict[str, object]:
    return {
        "signal_id": signal_id or uuid4(),
        "captured_at": captured_at or datetime(2025, 1, 1, tzinfo=UTC),
        "kind": "rejected",
        "status": "pending",
        "query": "bounded query",
        "served_chunk_ids": ["chunk-a"],
        "served_document_ids": ["document-a"],
        "evidence_policy": "mechanically_verified",
    }


async def test_keyset_pages_bind_tenant_and_filters_and_normalize_dates_to_utc() -> None:
    first_time = datetime(2025, 1, 1, 2, tzinfo=UTC)
    first = _row(captured_at=first_time)
    second = _row(captured_at=first_time + timedelta(seconds=1))
    session = _Session([first, second])
    query = RetrievalFeedbackQueueQuery(
        session=session,
        cursor_secret=b"test cursor secret",
        console_enabled=True,
    )  # type: ignore[arg-type]

    first_page = await query.list_page(
        tenant_id="tenant-a",
        page_size=1,
        status="pending",
        kind="rejected",
        date_from=datetime.fromisoformat("2025-01-01T02:00:00"),
    )

    page = first_page.unwrap()
    assert len(page.items) == 1
    assert page.items[0].signal_id == first["signal_id"]
    assert page.items[0].captured_at == first_time
    assert page.next_cursor is not None
    assert set(page.items[0].model_dump()) == {
        "signal_id",
        "captured_at",
        "kind",
        "status",
        "query",
        "served_chunk_ids",
        "served_document_ids",
        "evidence_policy",
    }

    statement_sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
    assert "retrieval_feedback_queue.tenant_id" in statement_sql
    assert "retrieval_feedback_queue.status" in statement_sql
    assert "retrieval_feedback_queue.kind" in statement_sql
    assert "retrieval_feedback_queue.captured_at >=" in statement_sql
    assert "ORDER BY retrieval_feedback_queue.captured_at ASC" in statement_sql
    assert "retrieval_feedback_queue.signal_id ASC" in statement_sql
    assert session.statements[0]._limit_clause.value == 2

    session.rows = [second]
    second_page = await query.list_page(
        tenant_id="tenant-a",
        page_size=1,
        status="pending",
        kind="rejected",
        date_from=(datetime(2025, 1, 1, 7, 30, tzinfo=UTC) - timedelta(hours=5, minutes=30)),
        cursor=page.next_cursor,
    )
    assert [item.signal_id for item in second_page.unwrap().items] == [second["signal_id"]]
    assert second_page.unwrap().next_cursor is None


async def test_malformed_tampered_and_scope_mismatched_cursors_fail_closed() -> None:
    session = _Session([_row(), _row(captured_at=datetime(2025, 1, 2, tzinfo=UTC))])
    query = RetrievalFeedbackQueueQuery(
        session=session,
        cursor_secret=b"test cursor secret",
        console_enabled=True,
    )  # type: ignore[arg-type]
    page = (await query.list_page(tenant_id="tenant-a", page_size=1, kind="rejected")).unwrap()
    assert page.next_cursor is not None
    before = len(session.statements)

    for kwargs in (
        {"tenant_id": "tenant-b", "kind": "rejected"},
        {"tenant_id": "tenant-a", "kind": "accepted"},
    ):
        result = await query.list_page(
            **kwargs,
            page_size=1,
            cursor=page.next_cursor,
        )
        assert isinstance(result, Failure)
        assert isinstance(result.failure(), DocumentValidationError)
    assert isinstance(
        (await query.list_page(tenant_id="tenant-a", cursor="invalid.cursor")).failure(),
        DocumentValidationError,
    )
    altered = page.next_cursor[:-1] + ("A" if page.next_cursor[-1] != "A" else "B")
    assert isinstance(
        (
            await query.list_page(
                tenant_id="tenant-a",
                kind="rejected",
                cursor=altered,
            )
        ).failure(),
        DocumentValidationError,
    )
    assert len(session.statements) == before


async def test_page_size_over_hundred_is_rejected_before_database_access() -> None:
    session = _Session([])
    query = RetrievalFeedbackQueueQuery(
        session=session,
        cursor_secret=b"test cursor secret",
        console_enabled=True,
    )  # type: ignore[arg-type]

    result = await query.list_page(tenant_id="tenant-a", page_size=101)

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), DocumentValidationError)
    assert not session.statements


async def test_queue_is_hidden_when_the_console_gate_is_off() -> None:
    session = _Session([])
    query = RetrievalFeedbackQueueQuery(
        session=session,
        cursor_secret=b"test cursor secret",
    )  # type: ignore[arg-type]

    result = await query.list_page(tenant_id="tenant-a")

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), DocumentNotFoundError)
    assert not session.statements
