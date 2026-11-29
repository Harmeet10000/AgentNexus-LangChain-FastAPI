"""The wire terminal event and transcript terminal status share one invariant."""

from types import SimpleNamespace

import pytest
from returns.result import Success

from app.features.agent_saul.application.dto import ErrorEvent
from app.features.agent_saul.application.projection.events import RunTerminal
from app.features.agent_saul.application.service import AgentSaulService
from app.features.agent_saul.domain.state import Citation, FinalReport

pytestmark = pytest.mark.unit


class _TerminalGraph:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    async def aget_state(self, _config: object) -> SimpleNamespace:
        return SimpleNamespace(values=self.values, next=())


class _TerminalSink:
    def __init__(self) -> None:
        self.events: list[object] = []

    async def emit(self, event: object) -> None:
        self.events.append(event)


class _TerminalRecorder:
    def __init__(self) -> None:
        self.end_calls = 0

    async def on_end(self) -> Success[None]:
        self.end_calls += 1
        return Success(None)


class _TerminalLog:
    def bind(self, **_kwargs: object) -> "_TerminalLog":
        return self

    def info(self, *_args: object, **_kwargs: object) -> None:
        return None


def _terminal_service(values: dict[str, object]) -> tuple[AgentSaulService, _TerminalSink]:
    service = AgentSaulService.__new__(AgentSaulService)
    sink = _TerminalSink()
    service._graph = _TerminalGraph(values)
    service._sink = sink
    service._context = SimpleNamespace(thread_id="thread-1", tenant_id="tenant-1")
    service._correlation_id = "correlation-1"
    service._run_started = True
    service._terminal_logged = False
    service._log = _TerminalLog()
    return service, sink


async def test_terminal_wire_success_requires_the_same_final_report_as_projection() -> None:
    final_report = FinalReport(
        document_id="document-1",
        summary="Synthetic completion",
        risk_findings=[],
        compliance_findings=[],
        human_overrides=[],
        suggested_actions=[],
        citations=[Citation(claim="Synthetic completion", source="fixture", confidence=1.0)],
    )
    service, sink = _terminal_service({"final_report": final_report})
    recorder = _TerminalRecorder()

    result = await service._assess_round(recorder=recorder, thread_id="thread-1", config={})

    assert result is None
    assert isinstance(sink.events[-1], RunTerminal)
    assert sink.events[-1].summary == "Synthetic completion"
    assert recorder.end_calls == 1


async def test_terminal_without_final_report_is_a_non_retryable_wire_error() -> None:
    service, sink = _terminal_service({"final_report": None})
    recorder = _TerminalRecorder()

    result = await service._assess_round(recorder=recorder, thread_id="thread-1", config={})

    assert result is None
    assert sink.events == [
        ErrorEvent(
            node="finalization",
            code="FINAL_REPORT_MISSING",
            message="The run reached its terminal state without a final report",
            retryable=False,
        )
    ]
    assert recorder.end_calls == 1
