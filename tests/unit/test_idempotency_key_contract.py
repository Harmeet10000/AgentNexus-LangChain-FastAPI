"""Band: agent-tools-unification group 5 — the idempotency key contract (D-4).

The old opaque ``input_data`` dict let read and write paths drift into
different key shapes. The contract now: keyword-only ``structural`` identity,
canonicalised free-text ``content`` (None for writes), one prefix generation.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest

from app.platform.resilience.idempotency import (
    IdempotencyGuard,
    IdempotencyPersistenceError,
    ToolResult,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


def test_make_key_is_keyword_only_with_structural_and_content() -> None:
    params = inspect.signature(IdempotencyGuard.make_key).parameters
    assert all(v.kind is v.KEYWORD_ONLY for k, v in params.items() if k != "self")
    assert "structural" in params
    assert "content" in params


def test_differently_worded_queries_produce_different_keys() -> None:
    a = IdempotencyGuard.make_key(
        step_id="s1", structural={"doc_id": "d"}, user_id="u", content={"query": "liability cap"}
    )
    b = IdempotencyGuard.make_key(
        step_id="s1", structural={"doc_id": "d"}, user_id="u", content={"query": "indemnity scope"}
    )
    assert a != b


def test_trivial_wording_drift_shares_one_key() -> None:
    a = IdempotencyGuard.make_key(
        step_id="s1", structural={"doc_id": "d"}, user_id="u", content={"query": "Liability  Cap"}
    )
    b = IdempotencyGuard.make_key(
        step_id="s1", structural={"doc_id": "d"}, user_id="u", content={"query": "liability cap"}
    )
    assert a == b, "canonicalisation must fold case/whitespace drift"


def test_a_write_replayed_twice_produces_the_same_key() -> None:
    k1 = IdempotencyGuard.make_key(
        step_id="clause_episode:c1",
        structural={"doc_id": "d", "clause_id": "c1"},
        user_id="u",
        content=None,
    )
    k2 = IdempotencyGuard.make_key(
        step_id="clause_episode:c1",
        structural={"doc_id": "d", "clause_id": "c1"},
        user_id="u",
        content=None,
    )
    assert k1 == k2


def test_content_none_differs_from_content_present() -> None:
    write = IdempotencyGuard.make_key(step_id="s", structural={"d": 1}, user_id="u", content=None)
    read = IdempotencyGuard.make_key(
        step_id="s", structural={"d": 1}, user_id="u", content={"query": "q"}
    )
    assert write != read


def test_unscoped_key_keeps_v1_digest_for_in_flight_continuations() -> None:
    payload = json.dumps(
        {
            "step_id": "s",
            "structural": {"d": 1},
            "content": None,
            "user_id": "u",
        },
        sort_keys=True,
        default=str,
    )
    expected = hashlib.sha256(payload.encode()).hexdigest()
    assert (
        IdempotencyGuard.make_key(step_id="s", structural={"d": 1}, user_id="u", content=None)
        == expected
    )


def test_scoped_key_isolated_by_tenant_and_document_capability() -> None:
    first = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d",),
    )
    second = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d"},
        user_id="u",
        tenant_id="tenant-b",
        allowed_doc_ids=("d",),
    )
    assert first != second


# ---------------------------------------------------------------------------
# 3.10 — no cross-tenant or stale-version reuse over the tool cache window
# ---------------------------------------------------------------------------


def test_scoped_key_isolated_by_widened_document_allowlist() -> None:
    """A cached result from a narrow scope must not serve a widened one."""
    narrow = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
    )
    widened = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1", "d2"),
    )
    assert narrow != widened


def test_scoped_key_changes_when_a_document_version_changes() -> None:
    """A re-ingested document (version bump) invalidates prior tool results:
    a stale cached search must never be served against superseded text."""
    version_one = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
        document_versions=[("d1", 1, "documents-v1")],
    )
    version_two = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
        document_versions=[("d1", 2, "documents-v1")],
    )
    assert version_one != version_two


def test_scoped_key_changes_when_the_pipeline_version_changes() -> None:
    """Chunks produced by a different extraction pipeline are different
    evidence: the pipeline component of document_versions is in the key."""
    old_pipeline = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
        document_versions=[("d1", 1, "documents-v1")],
    )
    new_pipeline = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
        document_versions=[("d1", 1, "documents-v2")],
    )
    assert old_pipeline != new_pipeline


def test_scoped_key_changes_when_the_evidence_policy_changes() -> None:
    graph_indexed_only = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
        evidence_policy="graph_indexed_only",
    )
    mechanically_verified = IdempotencyGuard.make_key(
        step_id="s",
        structural={"doc_id": "d1"},
        user_id="u",
        tenant_id="tenant-a",
        allowed_doc_ids=("d1",),
        evidence_policy="mechanically_verified",
    )
    assert graph_indexed_only != mechanically_verified


@pytest.mark.asyncio
async def test_postgres_idempotency_remains_available_without_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard = IdempotencyGuard(redis=None, db_engine=object())  # type: ignore[arg-type]
    cached = ToolResult.ok({"episode_id": "episode-1"})
    get_from_postgres = AsyncMock(return_value=cached)
    set_in_postgres = AsyncMock()
    monkeypatch.setattr(guard, "_get_from_postgres", get_from_postgres)
    monkeypatch.setattr(guard, "_set_in_postgres", set_in_postgres)

    assert await guard.get("key-1") is cached
    await guard.set(
        "key-1",
        cached,
        tool_name="write_clause_episode",
        user_id="user-1",
        thread_id="thread-1",
        step_id="step-1",
    )

    get_from_postgres.assert_awaited_once_with("key-1")
    set_in_postgres.assert_awaited_once()


@pytest.mark.asyncio
async def test_required_durable_idempotency_fails_closed_on_postgres_write() -> None:
    class FailingEngine:
        def begin(self) -> object:
            message = "database unavailable"
            raise RuntimeError(message)

    redis_set = AsyncMock()
    guard = IdempotencyGuard(
        redis=type("Redis", (), {"set": redis_set})(),  # type: ignore[arg-type]
        db_engine=FailingEngine(),  # type: ignore[arg-type]
        require_durable=True,
    )

    with pytest.raises(IdempotencyPersistenceError, match="write failed"):
        await guard.set(
            "key-1",
            ToolResult.ok({"episode_id": "episode-1"}),
            tool_name="write_clause_episode",
            user_id="user-1",
            thread_id="thread-1",
            step_id="step-1",
        )

    redis_set.assert_not_awaited()


@pytest.mark.asyncio
async def test_job_scoped_idempotency_reuses_existing_database_session() -> None:
    class EmptyResult:
        def fetchone(self) -> None:
            return None

    execute = AsyncMock(return_value=EmptyResult())

    class UnexpectedEngine:
        def connect(self) -> object:
            pytest.fail("A bound idempotency guard must not check out another connection")

        def begin(self) -> object:
            pytest.fail("A bound idempotency guard must not check out another connection")

    commit = AsyncMock()
    rollback = AsyncMock()
    session = cast(
        "AsyncSession",
        SimpleNamespace(execute=execute, commit=commit, rollback=rollback),
    )
    guard = IdempotencyGuard(
        redis=None,
        db_engine=UnexpectedEngine(),  # type: ignore[arg-type]
        require_durable=True,
    ).for_session(session)

    assert await guard.get("key-1") is None
    await guard.set(
        "key-1",
        ToolResult.ok({"episode_id": "episode-1"}),
        tool_name="write_clause_episode",
        user_id="user-1",
        thread_id="thread-1",
        step_id="step-1",
    )

    assert execute.await_count == 2
    assert commit.await_count == 2
    rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_job_scoped_cache_waits_for_transaction_commit() -> None:
    commit_error = RuntimeError("commit failed")
    session = cast(
        "AsyncSession",
        SimpleNamespace(
            execute=AsyncMock(),
            commit=AsyncMock(side_effect=commit_error),
            rollback=AsyncMock(),
        ),
    )
    redis_set = AsyncMock()
    guard = IdempotencyGuard(
        redis=type("Redis", (), {"set": redis_set})(),  # type: ignore[arg-type]
        db_engine=object(),  # type: ignore[arg-type]
        require_durable=True,
    ).for_session(session)

    with pytest.raises(IdempotencyPersistenceError, match="write failed"):
        await guard.set(
            "key-1",
            ToolResult.ok({"episode_id": "episode-1"}),
            tool_name="write_clause_episode",
            user_id="user-1",
            thread_id="thread-1",
            step_id="step-1",
        )

    session.rollback.assert_awaited_once()
    redis_set.assert_not_awaited()


@pytest.mark.asyncio
async def test_job_scoped_idempotency_serializes_shared_session_access() -> None:
    class EmptyResult:
        def fetchone(self) -> None:
            return None

    class Session:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0

        async def execute(self, *_args: object, **_kwargs: object) -> EmptyResult:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0)
            self.active -= 1
            return EmptyResult()

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

    session = Session()
    guard = IdempotencyGuard(
        redis=None,
        db_engine=object(),  # type: ignore[arg-type]
        require_durable=True,
    ).for_session(cast("AsyncSession", session))

    await asyncio.gather(guard.get("key-1"), guard.get("key-2"))

    assert session.max_active == 1
