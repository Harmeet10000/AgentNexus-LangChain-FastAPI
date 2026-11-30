"""Pin the AG-UI HTTP boundary, event ordering and cancellation trigger."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from jsonpatch import apply_patch
from returns.result import Success
from sse_starlette.sse import AppStatus

from app.features.agent_saul.adapters.inbound.agui import dependencies as agui_dependencies
from app.features.agent_saul.adapters.inbound.agui import router as agui
from app.features.agent_saul.adapters.inbound.agui.dto import RunAgentInput, RunScope
from app.features.agent_saul.adapters.inbound.agui.encoder import RunEncoder
from app.features.agent_saul.adapters.inbound.agui.stream import (
    RunEventSourceResponse,
    SSERunSink,
)
from app.features.agent_saul.adapters.inbound.http.dependencies import (
    get_agent_saul_deps,
    get_document_content_source,
)
from app.features.agent_saul.application.interrupts import (
    interrupt_metadata,
    public_interrupt_id,
    response_schema,
)
from app.features.agent_saul.application.projection.events import (
    InterruptOpened,
    RunTerminal,
    StatePatch,
    StatusChanged,
    StepFinished,
    StepStarted,
    TokenDelta,
)
from app.features.agent_saul.application.thread_lock import ThreadLock
from app.features.agent_saul.domain.state import (
    HITLInterruptType,
    PlanActionType,
    PlanStep,
    WorkflowStatus,
)
from app.features.auth.adapters.inbound.http.dependencies import get_tenant_membership_service
from app.features.documents.adapters.inbound.http.dependencies import (
    get_stream_document_authorization,
)
from app.platform.http.middleware.global_exception_handler import register_exception_handlers

_THREAD = "3145b524-742b-466b-a27e-1d1906198339"
_ENDPOINT = "/api/v2/agent-saul/agui/runs"
_HEADERS = {"origin": "http://test", "x-agent-console": "1"}
_RUN_ID = "a1be4f5f-30a8-4a9d-a9d2-bd7c1152a705"
_REQUEST = {
    "runId": _RUN_ID,
    "threadId": _THREAD,
    "state": {"allowedDocIds": ["foreign", "owned"], "primaryDocId": "foreign"},
    "messages": [{"id": "message-1", "role": "user", "content": "Review"}],
}


@pytest.fixture(autouse=True)
def _no_process_shutdown_watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AppStatus, "enable_automatic_graceful_drain", False)


def _app(monkeypatch: pytest.MonkeyPatch, *, enabled: bool) -> FastAPI:
    monkeypatch.setattr(
        agui_dependencies, "get_settings", lambda: SimpleNamespace(AGENT_CONSOLE_ENABLED=enabled)
    )
    app = FastAPI()
    app.include_router(agui.router, prefix="/api/v2")
    register_exception_handlers(app)
    return app


def _rows(response_text: str) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response_text.splitlines()
        if line.startswith("data: ")
    ]


def test_resume_wire_state_is_projected_and_never_becomes_run_scope() -> None:
    start = RunAgentInput.model_validate(_REQUEST)
    assert isinstance(start.to_command().state, RunScope)

    resume_payload = {
        "runId": _RUN_ID,
        "threadId": _THREAD,
        "state": {
            "status": "awaiting_human_review",
            "plan": [],
            "step": 2,
            "document_readiness": [],
        },
        "resume": [{"interruptId": "review-1", "value": {"action": "approve"}}],
    }
    resume = RunAgentInput.model_validate(resume_payload)
    command = resume.to_command()

    assert command.state is None
    assert command.thread_id == start.thread_id
    assert command.resume[0].interrupt_id == "review-1"
    assert command.resume[0].value == {"action": "approve"}

    invalid_hybrid = {
        **resume_payload,
        "state": {"allowedDocIds": ["owned"], "primaryDocId": "owned"},
    }
    with pytest.raises(ValueError, match="resume state must be"):
        RunAgentInput.model_validate(invalid_hybrid)


def _bind_service(app: FastAPI, monkeypatch: pytest.MonkeyPatch, run) -> None:
    auth = SimpleNamespace(
        user_id="owner",
        tenant_id="tenant",
        legal_roles=(),
        role_revision=0,
        self_review_allowed=False,
        allowed_doc_ids=("owned",),
        allowed_operations=(),
        capabilities=(),
        narrow_document_ids=lambda requested: tuple(doc for doc in requested if doc == "owned"),
    )
    redis = FakeRedis()
    app.dependency_overrides[get_stream_document_authorization] = lambda: auth
    app.dependency_overrides[get_agent_saul_deps] = lambda: SimpleNamespace(
        graph=object(), redis=redis, session_factory=object()
    )
    app.dependency_overrides[get_document_content_source] = object
    app.dependency_overrides[get_tenant_membership_service] = object

    class Service:
        def __init__(self, *, sink, **_kwargs) -> None:
            self._sink = sink

        async def prepare_run(self, start):
            assert start.allowed_doc_ids == ["owned"]
            assert start.primary_doc_id == "owned"
            return Success(StatePatch(status=WorkflowStatus.INITIALIZED))

        async def prepare_resume(self):
            return Success(StatePatch(status=WorkflowStatus.AWAITING_HUMAN_REVIEW))

        async def start_run(self, start) -> bool:
            return await run(self._sink, start)

        async def resume_run(self, resume) -> bool:
            return await run(self._sink, resume)

    monkeypatch.setattr(agui, "AgentSaulService", Service)


async def test_flag_origin_auth_and_request_shape_are_enveloped(monkeypatch: pytest.MonkeyPatch):
    app = _app(monkeypatch, enabled=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        disabled = await client.post(_ENDPOINT, json=_REQUEST, headers=_HEADERS)
        assert disabled.status_code == 404
        assert disabled.json()["success"] is False

        monkeypatch.setattr(
            agui_dependencies, "get_settings", lambda: SimpleNamespace(AGENT_CONSOLE_ENABLED=True)
        )
        wrong_origin = await client.post(
            _ENDPOINT, json=_REQUEST, headers={"origin": "https://other.test"}
        )
        assert wrong_origin.status_code == 403
        assert wrong_origin.json()["error"]["code"] == "CONSOLE_ORIGIN_FORBIDDEN"

        missing_auth = await client.post(_ENDPOINT, json=_REQUEST, headers=_HEADERS)
        assert missing_auth.status_code == 401
        assert missing_auth.json()["success"] is False

        _bind_service(app, monkeypatch, None)
        for payload in ({**_REQUEST, "unexpected": 1}, {**_REQUEST, "state": None}):
            malformed = await client.post(_ENDPOINT, json=payload, headers=_HEADERS)
            assert malformed.status_code == 422
            assert malformed.json()["success"] is False


@pytest.mark.parametrize("fail", [False, True])
async def test_runs_stream_one_terminal_and_narrow_document_scope(
    monkeypatch: pytest.MonkeyPatch, *, fail: bool
):
    async def run(sink, _start):
        await sink.emit(
            StepStarted(
                node="planner", step=1, status=WorkflowStatus.PLAN_PENDING, source_run_id="step~/1"
            )
        )
        await sink.emit(TokenDelta(node="planner", token="hello"))
        if fail:
            message = "sensitive-provider-error"
            raise RuntimeError(message)
        await sink.emit(
            StepFinished(node="planner", step=1, output_keys=[], source_run_id="step~/1")
        )
        await sink.emit(RunTerminal(thread_id=_THREAD))
        return False

    app = _app(monkeypatch, enabled=True)
    _bind_service(app, monkeypatch, run)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(_ENDPOINT, json=_REQUEST, headers=_HEADERS)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert "sensitive-provider-error" not in response.text
    rows = _rows(response.text)
    event_types = [event["type"] for event in rows]
    assert event_types[:3] == ["RUN_STARTED", "STATE_SNAPSHOT", "ACTIVITY_SNAPSHOT"]
    assert event_types.count("STEP_STARTED") == event_types.count("STEP_FINISHED") == 1
    assert event_types.count("RUN_ERROR") + event_types.count("RUN_FINISHED") == 1
    assert event_types[-1] == ("RUN_ERROR" if fail else "RUN_FINISHED")
    if not fail:
        assert rows[-1]["outcome"] == {"type": "success"}
    assert event_types.index("TEXT_MESSAGE_END") < len(rows) - 1
    activity = rows[2]["content"]
    for event in rows:
        if event["type"] == "ACTIVITY_DELTA":
            activity = apply_patch(activity, event["patch"])
    assert activity == {"active": {}, "completed": ["step~/1"]}


def test_state_delta_reconstructs_the_snapshot():
    encoder = RunEncoder(_THREAD, _RUN_ID)
    _, snapshot, _ = encoder.start(StatePatch(step=2))
    plan = PlanStep(step_id="step-1", description="Review", action=next(iter(PlanActionType)))
    projected = encoder.encode(StatePatch(status=WorkflowStatus.PLAN_PENDING, step=4, plan=(plan,)))
    (delta,) = projected
    assert apply_patch(snapshot.snapshot, delta.model_dump(mode="json")["delta"]) == {
        "status": "plan_pending",
        "plan": [plan.model_dump(mode="json")],
        "step": 4,
        "document_readiness": [],
    }


def test_status_changed_projection_maps_to_state_delta():
    encoder = RunEncoder(_THREAD, _RUN_ID)
    encoder.start(StatePatch())
    (delta,) = encoder.encode(StatusChanged(status=WorkflowStatus.INGESTING, step=3, total_steps=7))
    assert delta.type.value == "STATE_DELTA"
    assert [operation.model_dump(mode="json") for operation in delta.delta] == [
        {"op": "replace", "path": "/status", "value": "ingesting"},
        {"op": "replace", "path": "/step", "value": 3},
        {"op": "add", "path": "/total_steps", "value": 7},
    ]


async def test_disconnect_stops_the_owned_producer():
    sink = SSERunSink(_THREAD, _RUN_ID)
    started = asyncio.Event()
    released = asyncio.Event()

    async def run() -> bool:
        try:
            started.set()
            await asyncio.Future()
        finally:
            released.set()
        return False

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    frames = []

    async def send(message):
        frames.append(message)

    response = RunEventSourceResponse(sink, StatePatch(), run)
    await response({"type": "http"}, receive, send)
    assert released.is_set()
    assert any(b"RUN_STARTED" in frame.get("body", b"") for frame in frames)


async def test_abort_before_first_event_does_not_run():
    sink = SSERunSink(_THREAD, _RUN_ID)
    sending = asyncio.Event()

    async def run() -> bool:
        pytest.fail("graph started before RUN_STARTED was sent")

    async def receive():
        await sending.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            sending.set()
            await asyncio.Future()

    response = RunEventSourceResponse(sink, StatePatch(), run)
    await asyncio.wait_for(response({"type": "http"}, receive, send), timeout=3)


async def test_silent_node_sends_comment_heartbeat():
    sink = SSERunSink(_THREAD, _RUN_ID)
    ping = asyncio.Event()
    messages = []

    async def run() -> bool:
        await ping.wait()
        await sink.emit(RunTerminal(thread_id=_THREAD))
        return False

    async def receive():
        await asyncio.Future()

    async def send(message):
        body = message.get("body", b"")
        messages.append(body)
        if body.startswith(b": ping"):
            ping.set()

    response = RunEventSourceResponse(sink, StatePatch(), run, ping_seconds=1)
    await asyncio.wait_for(response({"type": "http"}, receive, send), timeout=3)
    wire = b"".join(messages).decode()
    assert ": ping" in wire
    assert [event["type"] for event in _rows(wire)] == [
        "RUN_STARTED",
        "STATE_SNAPSHOT",
        "ACTIVITY_SNAPSHOT",
        "RUN_FINISHED",
    ]


async def test_duplicate_message_does_not_start_a_second_run(monkeypatch: pytest.MonkeyPatch):
    first_started = asyncio.Event()
    allow_completion = asyncio.Event()
    executions = []

    async def run(sink, start) -> bool:
        executions.append(start.thread_id)
        first_started.set()
        await allow_completion.wait()
        await sink.emit(RunTerminal(thread_id=_THREAD))
        return False

    app = _app(monkeypatch, enabled=True)
    _bind_service(app, monkeypatch, run)
    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        asyncio.TaskGroup() as group,
    ):
        first = group.create_task(client.post(_ENDPOINT, json=_REQUEST, headers=_HEADERS))
        await asyncio.wait_for(first_started.wait(), timeout=3)
        try:
            duplicate = await asyncio.wait_for(
                client.post(_ENDPOINT, json=_REQUEST, headers=_HEADERS), timeout=3
            )
            terminal = _rows(duplicate.text)[-1]
            assert terminal["type"] == "RUN_ERROR"
            assert terminal["code"] == "RUN_ALREADY_ACTIVE"
        finally:
            allow_completion.set()
    assert _rows(first.result().text)[-1]["type"] == "RUN_FINISHED"
    assert executions == [_THREAD]


def test_pause_closes_open_message_and_emits_safe_typed_descriptor():
    encoder = RunEncoder(_THREAD, _RUN_ID)
    encoder.start(StatePatch())
    start, text = encoder.encode(TokenDelta(node="planner", token="Review"))
    end, error = encoder.encode(
        InterruptOpened(
            thread_id=_THREAD,
            interrupt_type=HITLInterruptType.PLAN_APPROVAL,
            interrupt_id="int_stable",
            payload={"untyped": "private implementation data"},
            message="Review",
            response_schema={"type": "object", "required": ["action"]},
            metadata={"ui": "plan_review"},
        )
    )
    assert start.message_id == text.message_id == end.message_id
    assert error.type.value == "RUN_FINISHED"
    descriptor = error.outcome.interrupts[0]
    assert descriptor.id == "int_stable"
    assert descriptor.reason == "plan_approval"
    assert descriptor.response_schema == {"type": "object", "required": ["action"]}
    assert descriptor.metadata == {"ui": "plan_review"}
    assert "private implementation data" not in error.model_dump_json()
    assert encoder.encode(TokenDelta(node="planner", token="Unexpected")) == ()


@pytest.mark.parametrize("interrupt_type", list(HITLInterruptType))
def test_each_interrupt_type_emits_a_complete_terminal_descriptor(interrupt_type):
    encoder = RunEncoder(_THREAD, _RUN_ID)
    encoder.start(StatePatch())
    frames = encoder.encode(
        InterruptOpened(
            thread_id=_THREAD,
            interrupt_type=interrupt_type,
            interrupt_id="int_contract",
            payload={"secret": "not exported"},
            message="Safe prompt",
            response_schema=response_schema(interrupt_type),
            metadata=interrupt_metadata(interrupt_type),
        )
    )
    terminal = frames[-1]
    descriptor = terminal.outcome.interrupts[0]
    assert terminal.type.value == "RUN_FINISHED"
    assert descriptor.id == "int_contract"
    assert descriptor.reason == interrupt_type.value
    assert descriptor.message == "Safe prompt"
    assert descriptor.response_schema == response_schema(interrupt_type)
    assert descriptor.metadata == interrupt_metadata(interrupt_type)
    assert "not exported" not in terminal.model_dump_json()


def test_resume_encoder_opens_a_new_message_lifecycle():
    paused = RunEncoder(_THREAD, _RUN_ID)
    paused.start(StatePatch())
    opened, _content = paused.encode(TokenDelta(node="planner", token="before"))
    frames = paused.encode(
        InterruptOpened(
            thread_id=_THREAD,
            interrupt_type=HITLInterruptType.PLAN_APPROVAL,
            interrupt_id="int_closed",
            payload={},
            message="Review",
            response_schema=response_schema(HITLInterruptType.PLAN_APPROVAL),
            metadata=interrupt_metadata(HITLInterruptType.PLAN_APPROVAL),
        )
    )
    closed = next(frame for frame in frames if frame.type.value == "TEXT_MESSAGE_END")
    assert closed.message_id == opened.message_id

    resumed = RunEncoder(_THREAD, _RUN_ID)
    resumed.start(StatePatch(status=WorkflowStatus.PLAN_AWAITING_APPROVAL))
    new_start, new_content = resumed.encode(TokenDelta(node="planner", token="after"))
    assert new_start.type.value == "TEXT_MESSAGE_START"
    assert new_content.type.value == "TEXT_MESSAGE_CONTENT"
    assert new_start.message_id != closed.message_id


async def test_resume_request_opens_fresh_run_and_passes_interrupt_address(monkeypatch):
    interrupt_id = public_interrupt_id(
        _THREAD, checkpoint_step=7, interrupt_index=0, native_id="lg-interrupt-1"
    )
    request = {
        "runId": _RUN_ID,
        "threadId": _THREAD,
        "resume": [{"interruptId": interrupt_id, "value": {"action": "approve"}}],
    }
    received = []

    async def run(sink, resume) -> bool:
        received.append(resume)
        await sink.emit(RunTerminal(thread_id=_THREAD))
        return False

    app = _app(monkeypatch, enabled=True)
    _bind_service(app, monkeypatch, run)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(_ENDPOINT, json=request, headers=_HEADERS)
    assert "\n\n" in response.text
    assert "\r\n\r\n" not in response.text
    events = _rows(response.text)
    assert [event["type"] for event in events][:2] == ["RUN_STARTED", "STATE_SNAPSHOT"]
    assert events[-1]["type"] == "RUN_FINISHED"
    assert received[0].thread_id == _THREAD
    assert received[0].interrupt_answers[0].interrupt_id == interrupt_id


async def test_slow_consumer_cancels_with_a_bounded_buffer_and_releases_the_lease():
    redis = FakeRedis()
    lock = ThreadLock(redis, _THREAD)
    sink = SSERunSink(_THREAD, _RUN_ID, buffer_size=2, stall_seconds=0.05)
    released = asyncio.Event()
    stream_started = asyncio.Event()
    messages = []
    emitted = []

    async def run() -> bool:
        assert await lock.acquire()
        try:
            for index in range(10):
                await sink.emit(TokenDelta(node="planner", token=str(index)))
                emitted.append(index)
        finally:
            await lock.release()
            released.set()
        return False

    async def receive():
        await asyncio.Future()

    async def send(message):
        body = message.get("body", b"")
        messages.append(body)
        if b"TEXT_MESSAGE_START" in body:
            stream_started.set()
            await released.wait()

    response = RunEventSourceResponse(sink, StatePatch(), run)
    await asyncio.wait_for(response({"type": "http"}, receive, send), timeout=3)
    assert stream_started.is_set()
    assert released.is_set()
    assert 0 < len(emitted) < 10
    assert "RUN_FINISHED" not in b"".join(messages).decode()
    successor = ThreadLock(redis, _THREAD)
    assert await successor.acquire()
    await successor.release()
