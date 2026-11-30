"""Minimal CopilotKit/AG-UI FastAPI runtime spike (task 1.1).

Run with `uv run uvicorn --app-dir openspec/changes/ag-ui-copilotkit-console/spike
backend:app --host 127.0.0.1 --port 8765`. The graph has no provider calls.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, TypedDict, cast, override

from ag_ui.core import CustomEvent, StateDeltaEvent
from ag_ui_langgraph import add_langgraph_fastapi_endpoint
from ag_ui_langgraph.types import CustomEventNames
from copilotkit import LangGraphAGUIAgent
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.messages import AnyMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from typing import Any

    from ag_ui.core import RunAgentInput
    from ag_ui_langgraph.agent import ProcessedEvents
    from langgraph.graph.state import CompiledStateGraph

STATE_PATCH = "spike_state_patch"


class SpikeState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    phase: str
    approved: bool


async def narrate(_state: SpikeState) -> SpikeState:
    await adispatch_custom_event(
        CustomEventNames.ManuallyEmitState.value,
        {"phase": "starting"},
    )
    await adispatch_custom_event(
        CustomEventNames.ManuallyEmitMessage.value,
        {
            "message": "Spike: preparing the approval checkpoint.",
            "message_id": "spike-prepare",
        },
    )
    await adispatch_custom_event(
        STATE_PATCH,
        [{"op": "replace", "path": "/phase", "value": "awaiting_approval"}],
    )
    return {"phase": "awaiting_approval"}


async def ask(_state: SpikeState) -> SpikeState:
    answer = interrupt(
        {"question": "Approve the spike?"},
        response_schema={
            "type": "object",
            "properties": {"approved": {"type": "boolean"}},
            "required": ["approved"],
        },
    )
    approved = bool(answer.get("approved"))
    await adispatch_custom_event(
        CustomEventNames.ManuallyEmitMessage.value,
        {
            "message": f"Spike: approval received ({approved}).",
            "message_id": "spike-resume",
        },
    )
    return {"phase": "done", "approved": approved}


def build_graph(saver: InMemorySaver) -> "CompiledStateGraph[Any]":
    builder = StateGraph(SpikeState)  # ty: ignore[invalid-argument-type] - LangGraph's TypedDict bound
    builder.add_node("narrate", cast("Any", narrate))
    builder.add_node("ask", cast("Any", ask))
    builder.add_edge(START, "narrate")
    builder.add_edge("narrate", "ask")
    builder.add_edge("ask", END)
    return cast("CompiledStateGraph[Any]", builder.compile(checkpointer=saver))


class ProjectedSpikeAgent(LangGraphAGUIAgent):
    """Turn the explicit spike patch into a typed AG-UI delta."""

    # Keep the SDK's keyword argument name for callers of the overridden method.
    @override
    async def run(self, input: "RunAgentInput") -> "AsyncGenerator[ProcessedEvents, None]":
        async for event in super().run(input):
            if isinstance(event, CustomEvent) and event.name == STATE_PATCH:
                yield StateDeltaEvent.model_validate({"delta": event.value})
            else:
                yield event


graph = build_graph(InMemorySaver())
native_agent = LangGraphAGUIAgent(
    name="spike",
    graph=graph,
    emit_interrupt_outcome=True,
    emit_raw_events=False,
)
projected_agent = ProjectedSpikeAgent(
    name="spike",
    graph=graph,
    emit_interrupt_outcome=True,
    emit_raw_events=False,
)

app = FastAPI(title="AG-UI CopilotKit spike")
add_langgraph_fastapi_endpoint(app, native_agent, "/agent")
add_langgraph_fastapi_endpoint(app, projected_agent, "/projected-agent")

frontend = Path(__file__).parent / "web" / "dist"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True))
