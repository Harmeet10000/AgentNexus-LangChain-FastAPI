"""Round-trip the execution vocabulary and guard the LangGraph boundary."""

from types import SimpleNamespace
from typing import Annotated

import pytest
from pydantic import Field, TypeAdapter

from app.features.agent_saul.application.projection.events import (
    InterruptOpened,
    ProjectionEvent,
    RunTerminal,
    StatePatch,
    StatusChanged,
    StepFinished,
    StepStarted,
    SubagentFinished,
    SubagentStarted,
    TokenDelta,
)
from app.features.agent_saul.application.projection.project import project
from app.features.agent_saul.domain.state import HITLInterruptType, WorkflowStatus

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "event",
    [
        TokenDelta(node="gateway", token="a", source_run_id="r", source_message_id="m"),
        StepStarted(node="gateway", step=1, status=WorkflowStatus.INITIALIZED),
        StepFinished(node="gateway", step=1, output_keys=["status"]),
        StatusChanged(status=WorkflowStatus.COMPLETED, step=2, total_steps=2),
        StatePatch(status=WorkflowStatus.COMPLETED, plan=(), step=2),
        InterruptOpened(
            thread_id="thread",
            interrupt_type=HITLInterruptType.PLAN_APPROVAL,
            interrupt_id="int_projection",
            payload={"plan": []},
            message="Review",
            response_schema={},
            metadata={},
        ),
        SubagentStarted(run_id="child", parent_run_id="run", name="specialist"),
        SubagentFinished(run_id="child", parent_run_id="run", name="specialist"),
        RunTerminal(thread_id="thread"),
    ],
)
def test_projection_event_round_trip(event: ProjectionEvent) -> None:
    adapter = TypeAdapter(Annotated[ProjectionEvent, Field(discriminator="kind")])
    decoded = adapter.validate_json(adapter.dump_json(event))
    assert type(decoded) is type(event)
    assert decoded == event


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"event": 1, "name": "gateway"},
        {"event": "on_chain_start", "name": "nested_chain"},
        {"event": "on_chat_model_stream", "data": {"chunk": "text"}},
        {"event": "on_chat_model_stream", "data": {"chunk": SimpleNamespace(content=[])}},
    ],
)
def test_project_ignores_non_projectable_events(raw: object) -> None:
    assert project(raw, 1) is None


def test_project_preserves_step_fallback_output_order_and_optional_status() -> None:
    event = project(
        {
            "event": "on_chain_end",
            "name": "finalization",
            "metadata": {"langgraph_step": "bad"},
            "data": {"output": {1: "ignore", "answer": "OK", "status": "completed"}},
        },
        2,
    )
    assert event == StepFinished(
        node="finalization",
        step=2,
        output_keys=["answer", "status"],
        status=WorkflowStatus.COMPLETED,
    )
