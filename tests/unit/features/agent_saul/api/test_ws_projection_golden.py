"""Replay a recorded LangGraph stream through the full WebSocket route."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessageChunk
from langgraph.types import Command
from returns.result import Success

from app.features.agent_saul.adapters.inbound.websocket import endpoint
from app.features.agent_saul.application import service
from app.features.agent_saul.domain.state import FinalReport
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

pytestmark = pytest.mark.unit

_FIXTURE = Path(__file__).parents[1] / "fixtures" / "astream_events_ws.json"


class _ReplayGraph:
    def __init__(
        self,
        events: list[dict[str, Any]],
        *,
        fail: bool,
        pause: bool,
        final_report: FinalReport | None,
    ) -> None:
        self._events = events
        self._fail = fail
        self._pause = pause
        self._final_report = final_report
        self.rounds = 0

    async def astream_events(self, *_args: object, **_kwargs: object) -> AsyncIterator[object]:
        self.rounds += 1
        if self.rounds > 1:
            assert isinstance(_args[0], Command)
            return
        for raw in self._events:
            data = raw["data"]
            chunk = data.get("chunk")
            if chunk is not None:
                yield {**raw, "data": {**data, "chunk": AIMessageChunk(**chunk)}}
            else:
                yield raw
        if self._fail:
            message = "Recorded stream failed after its final graph frame"
            raise RuntimeError(message)

    async def aget_state(self, _config: object) -> SimpleNamespace:
        if self._pause and self.rounds == 1:
            value = {
                "type": "plan_approval",
                "message": "Review the plan",
                "plan": [
                    {
                        "step_id": "step-1",
                        "action": "summarize",
                        "description": "Summarize the document",
                    }
                ],
            }
            return SimpleNamespace(
                next=("planner",),
                values={},
                metadata={"step": 2},
                tasks=(SimpleNamespace(interrupts=(SimpleNamespace(value=value),)),),
            )
        values = {} if self._final_report is None else {"final_report": self._final_report}
        return SimpleNamespace(next=(), values=values, metadata={"step": 2})


@pytest.mark.parametrize(
    ("fail", "pause", "report_present"),
    [
        (False, False, True),
        (True, False, True),
        (False, True, True),
        (False, False, False),
        (False, True, False),
    ],
)
async def test_recorded_websocket_sequence(  # noqa: PLR0915 — route lifecycle and wire ordering
    monkeypatch: pytest.MonkeyPatch, *, fail: bool, pause: bool, report_present: bool
) -> None:
    capture = json.loads(_FIXTURE.read_text())
    final_report = FinalReport.model_validate(capture["final_report"]) if report_present else None
    seen: list[object] = []
    log_lines: list[str] = []
    sink_id = logger.add(lambda message: log_lines.append(str(message)), format="{message} {extra}")
    lock = SimpleNamespace(
        acquire=AsyncMock(return_value=True),
        release=AsyncMock(side_effect=lambda: seen.append("release")),
        lease_lost=asyncio.Event(),
        is_alive=lambda: True,
    )
    recorder = SimpleNamespace(
        usage_handler=object(),
        bootstrap_session=AsyncMock(return_value=Success(True)),
        on_pause=AsyncMock(side_effect=lambda: seen.append("pause")),
        on_end=AsyncMock(side_effect=lambda: seen.append("end")),
        on_abort=AsyncMock(side_effect=lambda: seen.append("abort")),
    )
    monkeypatch.setattr(service, "ThreadLock", lambda *_args: lock)
    monkeypatch.setattr(service, "TurnRecorder", lambda **_kwargs: recorder)
    monkeypatch.setattr(
        service.AgentSaulService, "_gate_and_reconcile", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(service.AgentSaulService, "_start_input", AsyncMock(return_value={}))
    apply_resume = AsyncMock(return_value=Command(resume={"action": "approve"}))
    monkeypatch.setattr(service.AgentSaulService, "_apply_resume", apply_resume)
    monkeypatch.setattr(endpoint, "make_transcript_repository_factory", lambda _factory: object)
    inbound = [{"type": "start", "doc_id": "doc", "user_query": "go"}]
    if pause:
        inbound.extend(
            [
                {"type": "ping"},
                {"type": "resume", "thread_id": "thread", "action": "approve"},
            ]
        )

    async def receive(_websocket: object, _context: object) -> dict[str, str]:
        command = inbound.pop(0)
        if command["type"] != "start":
            assert "pause" in seen
            assert "release" not in seen
        return command

    async def emit(_websocket: object, frame: dict[str, object], _context: object) -> None:
        seen.append(frame)

    async def close(*, code: int) -> None:
        seen.append({"close": code})

    async def unregister(_context: object) -> None:
        seen.append("unregister")

    security = SimpleNamespace(
        register_connection=AsyncMock(),
        receive_json=receive,
        send_json=emit,
        unregister_connection=unregister,
    )
    websocket = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(websocket_security=security)),
        accept=AsyncMock(),
        close=close,
    )
    authorization = SimpleNamespace(
        user_id="owner",
        tenant_id="tenant",
        legal_roles=(),
        self_review_allowed=False,
        role_revision=0,
        allowed_operations=(),
        capabilities=(),
    )
    await endpoint.saul_ws_endpoint(
        websocket=websocket,
        thread_id="thread",
        deps=SimpleNamespace(
            graph=_ReplayGraph(
                capture["events"], fail=fail, pause=pause, final_report=final_report
            ),
            redis=object(),
            session_factory=object(),
        ),
        security_context=SimpleNamespace(
            model_copy=lambda **_kwargs: SimpleNamespace(user_id="owner")
        ),
        authorization=authorization,
        document_authorization=SimpleNamespace(allowed_doc_ids=("doc",)),
        document_source=object(),
        tenant_membership_service=object(),
    )
    logger.remove(sink_id)

    if fail:
        terminal = [
            "abort",
            "release",
            {
                "type": "error",
                "node": None,
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred",
                "retryable": True,
            },
            {"close": 1011},
        ]
    elif report_present:
        terminal = [
            {
                "type": "done",
                "thread_id": "thread",
                "summary": final_report.summary,
                "self_reviewed": False,
                "reviewer_id": None,
                "reviewer_role": None,
            },
            "end",
            "abort",
            "release",
        ]
    else:
        terminal = [
            {
                "type": "error",
                "node": "finalization",
                "code": "FINAL_REPORT_MISSING",
                "message": "The run reached its terminal state without a final report",
                "retryable": False,
            },
            "end",
            "abort",
            "release",
        ]
    interrupted = (
        [
            {
                "type": "hitl_interrupt",
                "thread_id": "thread",
                "interrupt_type": "plan_approval",
                "payload": {
                    "type": "plan_approval",
                    "message": "Review the plan",
                    "plan": [
                        {
                            "step_id": "step-1",
                            "action": "summarize",
                            "description": "Summarize the document",
                        }
                    ],
                },
                "message": "Review the plan",
            },
            "pause",
            {"type": "pong"},
        ]
        if pause
        else []
    )
    assert seen == [*capture["frames"], *interrupted, *terminal, "unregister"]
    assert apply_resume.await_count == int(pause)
    assert lock.acquire.await_count == lock.release.await_count == 1
    transition_names = [
        name
        for line in log_lines
        for name in (
            "saul_agui_run_started",
            "saul_agui_interrupt",
            "saul_agui_run_resumed",
            "saul_agui_run_cancelled",
            "saul_agui_run_terminal",
        )
        if name in line
    ]
    assert transition_names.count("saul_agui_run_started") == 1
    assert transition_names.count("saul_agui_interrupt") == int(pause)
    assert transition_names.count("saul_agui_run_resumed") == int(pause)
    assert transition_names.count("saul_agui_run_terminal") == 1
    transition_lines = [
        line for line in log_lines if any(name in line for name in transition_names)
    ]
    assert all("tenant_id" in line and "correlation_id" in line for line in transition_lines)
    assert "Review the plan" not in " ".join(transition_lines)
