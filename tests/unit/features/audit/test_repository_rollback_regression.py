"""Regression for repository rollback — tasks 1.12 and 1.13.

Models PendingRollbackError state to prove rollback actually clears the transaction.
Real SQLAlchemy marks the session as needing rollback after IntegrityError; any
subsequent execute/commit raises PendingRollbackError until rollback() is awaited.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from returns.result import Failure
from sqlalchemy.exc import IntegrityError, PendingRollbackError

from app.features.audit.adapters.outbound.postgres.models import AuditLog
from app.features.audit.adapters.outbound.postgres.repository import PostgresAuditLogRepository
from app.platform.observability.logging import logger


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _mock_session_with_rollback(*, raise_on_flush: Exception | None = None):
    """Return a mock session that models SQLAlchemy's pending-rollback state.

    After a flush raises, the session enters a failed state where execute/commit
    raises PendingRollbackError until rollback() is awaited, matching real
    async SQLAlchemy behavior.
    """
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.execute = AsyncMock()
    session.rollback = AsyncMock()
    session.commit = AsyncMock()

    # internal state: True means transaction is poisoned
    state = {"needs_rollback": False}

    # configure rollback to clear the flag
    async def _rollback(*_a, **_kw):
        state["needs_rollback"] = False

    session.rollback.side_effect = _rollback

    # configure flush to optionally fail and poison the tx
    async def _flush(*_a, **_kw):
        if state["needs_rollback"]:
            message = "This Session's transaction has been rolled back"
            raise PendingRollbackError(message)
        if raise_on_flush is not None:
            state["needs_rollback"] = True
            raise raise_on_flush

    session.flush.side_effect = _flush

    # configure execute to fail if poisoned
    orig_execute = session.execute

    async def _execute(*a, **kw):
        if state["needs_rollback"]:
            message = "This Session's transaction has been rolled back"
            raise PendingRollbackError(message)
        # delegate to the mock's return_value behavior
        rv = orig_execute.return_value
        # if caller set return_value, return it; else default mock
        if rv is not None and not isinstance(rv, AsyncMock):
            return rv
        result = MagicMock()
        result.scalars.return_value.all.return_value = []
        return result

    session.execute.side_effect = _execute

    # commit also fails if poisoned (mirrors get_postgres_db commit)
    async def _commit(*_a, **_kw):
        if state["needs_rollback"]:
            message = "This Session's transaction has been rolled back"
            raise PendingRollbackError(message)

    session.commit.side_effect = _commit

    # expose state for assertions (ponytail: minimal state, no extra class)
    session._needs_rollback = state  # type: ignore[attr-defined]
    return session


class TestRollbackRegression:
    def test_caught_integrity_error_leaves_session_usable(self):
        """1.12: after IntegrityError the session is rolled back and next stmt succeeds."""
        flush_err = IntegrityError("stmt", {}, Exception("orig"))
        session = _mock_session_with_rollback(raise_on_flush=flush_err)

        repo = PostgresAuditLogRepository(session)
        entry = MagicMock(spec=AuditLog)
        entry.entity_type = "t"
        entry.entity_id = "1"

        result = _run(repo.create(entry))
        assert isinstance(result, Failure)
        session.rollback.assert_awaited_once()
        assert session._needs_rollback["needs_rollback"] is False  # type: ignore[attr-defined]

        # subsequent statement succeeds only because rollback cleared the poison
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        session.execute.return_value = mock_result
        # clear the flush failure so next flush would succeed; but we test execute path
        session.flush.side_effect = None  # type: ignore[assignment]
        # reset execute side_effect to return our mock_result if not poisoned
        # we need to re-wire execute to respect our state but return mock_result
        state = session._needs_rollback  # type: ignore[attr-defined]

        async def _execute_ok(*a, **kw):
            if state["needs_rollback"]:
                message = "poisoned"
                raise PendingRollbackError(message)
            return mock_result

        session.execute.side_effect = _execute_ok  # type: ignore[assignment]

        from returns.result import Success as RetSuccess

        result2 = _run(repo.find_by_entity("t", "1"))
        assert isinstance(result2, RetSuccess)
        assert session.rollback.await_count == 1  # no extra rollback on success

    def test_audit_database_failure_telemetry_omits_bound_parameter_content(self):
        marker = "QUERY_SENTINEL_DATABASE_ERROR_PARAMETER"
        flush_err = IntegrityError("insert", {"query": marker}, Exception(marker))
        session = _mock_session_with_rollback(raise_on_flush=flush_err)
        repo = PostgresAuditLogRepository(session)
        entry = MagicMock(spec=AuditLog)
        entry.entity_type = "retrieval_feedback"
        entry.entity_id = "signal-telemetry-test"
        events: list[dict[str, object]] = []
        sink_id = logger.add(
            lambda message: events.append(
                {"message": message.record["message"], **message.record["extra"]}
            ),
            level="ERROR",
        )

        try:
            result = _run(repo.create(entry))
        finally:
            logger.remove(sink_id)

        assert isinstance(result, Failure)
        assert result.failure().details["error_type"] == "IntegrityError"
        assert len(events) == 1
        event = events[0]
        assert event["operation"] == "create"
        assert event["entity_type"] == "retrieval_feedback"
        assert event["error_type"] == "IntegrityError"
        assert marker not in repr(event)
