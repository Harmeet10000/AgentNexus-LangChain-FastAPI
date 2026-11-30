"""The recorded graph occurrences must survive both transport encoders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessageChunk

from app.features.agent_saul.adapters.inbound.agui.encoder import RunEncoder
from app.features.agent_saul.adapters.inbound.websocket.encoder import frame_for_projection
from app.features.agent_saul.application.projection.events import (
    InterruptOpened,
    RunTerminal,
    StatePatch,
    StatusChanged,
)
from app.features.agent_saul.application.projection.project import project
from app.features.agent_saul.domain.state import WorkflowStatus

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

_FIXTURE = Path(__file__).parents[2] / "unit/features/agent_saul/fixtures/astream_events_ws.json"


def _recorded_projection() -> list[object]:
    capture = json.loads(_FIXTURE.read_text())
    result: list[object] = []
    for raw in capture["events"]:
        chunk = raw.get("data", {}).get("chunk")
        event = {**raw, "data": {**raw.get("data", {})}}
        if chunk is not None:
            event["data"]["chunk"] = AIMessageChunk(**chunk)
        projected = project(event, 1)
        if projected is not None:
            result.append(projected)
    return result


def _wire_events(values: Sequence[object], encoder: RunEncoder) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for value in values:
        result.extend(
            event.model_dump(mode="json", by_alias=True)
            for event in encoder.encode(value)  # type: ignore[arg-type]
        )
    return result


def _tokens(events: Sequence[dict[str, Any]], *, transport: str) -> list[str]:
    event_type = "TEXT_MESSAGE_CONTENT" if transport == "agui" else "token"
    return [
        item.get("delta", "") if transport == "agui" else item.get("token", "")
        for item in events
        if item.get("type") == event_type
    ]


def _assert_transport_equivalent(
    websocket: Sequence[dict[str, Any]], agui: Sequence[dict[str, Any]]
) -> None:
    assert _tokens(websocket, transport="ws") == _tokens(agui, transport="agui")
    ws_steps = [
        (item["type"], item.get("node"), item.get("step"))
        for item in websocket
        if item["type"] in {"node_start", "node_end"}
    ]
    agui_steps = [
        (item["type"], item.get("node"), item.get("position"))
        for item in agui
        if item["type"] in {"STEP_STARTED", "STEP_FINISHED"}
    ]
    assert ws_steps == [
        ("node_start", "gateway", 1),
        ("node_end", "gateway", 1),
        ("node_start", "finalization", 2),
        ("node_end", "finalization", 2),
    ]
    assert agui_steps == [
        ("STEP_STARTED", "gateway", 1),
        ("STEP_FINISHED", "gateway", 1),
        ("STEP_STARTED", "finalization", 2),
        ("STEP_FINISHED", "finalization", 2),
    ]
    ws_statuses = [
        item["status"] for item in websocket if item["type"] in {"node_start", "state_update"}
    ]
    agui_statuses = [
        item.get("snapshot", {}).get("status") for item in agui if item["type"] == "STATE_SNAPSHOT"
    ] + [
        operation["value"]
        for item in agui
        if item["type"] == "STATE_DELTA"
        for operation in item.get("delta", [])
        if operation.get("path") == "/status"
    ]
    assert ws_statuses == agui_statuses
    ws_terminal = [item for item in websocket if item["type"] == "done"]
    agui_terminal = [item for item in agui if item["type"] == "RUN_FINISHED"]
    assert len(ws_terminal) == len(agui_terminal) == 1
    assert agui_terminal[0]["outcome"] == {"type": "success"}


def test_recorded_stream_occurrences_and_terminal_are_transport_equivalent() -> None:
    projected = _recorded_projection()
    projected.append(StatusChanged(status=WorkflowStatus.COMPLETED, step=2, total_steps=2))
    terminal = RunTerminal(
        thread_id="thread-fixture",
        summary=None,
        self_reviewed=False,
        reviewer_id=None,
        reviewer_role=None,
    )
    websocket = [
        encoded.model_dump(mode="json", by_alias=True)
        for occurrence in projected
        if (encoded := frame_for_projection(occurrence)) is not None
    ]
    agui_encoder = RunEncoder("thread-fixture", "run-fixture")
    agui = [
        event.model_dump(mode="json", by_alias=True) for event in agui_encoder.start(StatePatch())
    ]
    agui.extend(_wire_events(projected, agui_encoder))
    agui.extend(_wire_events([terminal], agui_encoder))
    websocket.append(frame_for_projection(terminal).model_dump(mode="json", by_alias=True))

    # Equal adjacent model tokens are separate source occurrences and must stay
    # separate through both encoders (the fixture deliberately contains O, O).
    assert _tokens(websocket, transport="ws") == ["O", "O", "K"]
    _assert_transport_equivalent(websocket, agui)

    mutated = [dict(item) for item in agui]
    content = next(item for item in mutated if item["type"] == "TEXT_MESSAGE_CONTENT")
    content["delta"] = "X"
    with pytest.raises(AssertionError):
        _assert_transport_equivalent(websocket, mutated)


def test_interrupt_descriptor_and_terminal_outcome_match_across_transports() -> None:
    interrupt = InterruptOpened(
        thread_id="thread-fixture",
        interrupt_type="plan_approval",
        interrupt_id="interrupt-fixture",
        payload={"type": "plan_approval", "message": "Review the plan"},
        message="Review the plan",
        response_schema={"type": "object", "properties": {"action": {"type": "string"}}},
        metadata={"version": 1},
    )
    websocket = frame_for_projection(interrupt).model_dump(mode="json", by_alias=True)
    agui_encoder = RunEncoder("thread-fixture", "run-fixture")
    agui = _wire_events([interrupt], agui_encoder)
    terminal = [item for item in agui if item["type"] == "RUN_FINISHED"]
    assert len(terminal) == 1
    assert terminal[0]["outcome"]["type"] == "interrupt"
    descriptor = terminal[0]["outcome"]["interrupts"][0]
    assert (descriptor["reason"], descriptor["message"]) == (
        websocket["interrupt_type"],
        websocket["message"],
    )
    assert descriptor["id"] == "interrupt-fixture"
