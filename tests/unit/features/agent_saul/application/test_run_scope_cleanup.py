"""Cancellation cleanup owns its transaction and lease until completion."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from returns.result import Success

import app.features.agent_saul.application.service as service_module
from app.features.agent_saul.application.runtime import SaulThreadContext
from app.features.agent_saul.application.service import AgentSaulService

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.unit


class _Lock:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def acquire(self) -> bool:
        self.events.append("lock_acquired")
        return True

    async def release(self) -> None:
        self.events.append("lock_released")


class _Recorder:
    usage_handler = object()

    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def on_abort(self) -> None:
        self.events.append("abort")
        await asyncio.sleep(0)

    async def mark_cancelled(self, unit_of_work: Any) -> Success[bool]:
        return await unit_of_work.mark_cancelled(session_id="thread-1", user_id="user-1")


class _UnitOfWork:
    commit_failure = None
    rollback_required = False

    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def mark_cancelled(self, *, session_id: str, user_id: str) -> Success[bool]:
        self.events.append(f"cancelled:{session_id}:{user_id}")
        return Success(True)


class _Log:
    def bind(self, **_kwargs: Any) -> _Log:
        return self

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def warning(self, *_args: Any, **_kwargs: Any) -> None:
        return None


async def test_cancelled_scope_finishes_abort_transaction_before_releasing_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    lock = _Lock(events)
    recorder = _Recorder(events)
    monkeypatch.setattr(service_module, "ThreadLock", lambda *_args, **_kwargs: lock)
    monkeypatch.setattr(service_module, "TurnRecorder", lambda **_kwargs: recorder)

    @asynccontextmanager
    async def cancellation_uow() -> Any:
        events.append("uow_open")
        unit_of_work = _UnitOfWork(events)
        try:
            yield unit_of_work
        finally:
            events.append("uow_commit")

    service = AgentSaulService.__new__(AgentSaulService)
    service._context = SaulThreadContext(thread_id="thread-1", user_id="user-1")
    service._redis = object()
    service._graph = object()
    service._transcript_repository_factory = object
    service._transcript_cancellation_uow_factory = cancellation_uow
    service._cancel_on_abort = True
    service._log = _Log()
    service._correlation_id = "correlation-test"
    service._build_config = lambda _thread_id: {}

    async def blocked_run() -> None:
        async with service.run_scope() as active:
            assert active is not None
            active.transcript_ready = True
            await asyncio.sleep(60)

    task = asyncio.create_task(blocked_run())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert events == [
        "lock_acquired",
        "abort",
        "uow_open",
        "cancelled:thread-1:user-1",
        "uow_commit",
        "lock_released",
    ]
