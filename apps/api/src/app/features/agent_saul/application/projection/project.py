"""Pure projection at the untyped LangGraph event boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pydantic import TypeAdapter, ValidationError

from app.features.agent_saul.application.projection.events import (
    StatePatch,
    StepFinished,
    StepStarted,
    SubagentFinished,
    SubagentStarted,
    TokenDelta,
)
from app.features.agent_saul.domain.state import IngestionDocumentState, PlanStep, WorkflowStatus
from app.features.agent_saul.graph.specialist_events import (
    SPECIALIST_ERROR,
    SPECIALIST_FINISH,
    SPECIALIST_RUN_ID,
    SPECIALIST_START,
)
from app.features.agent_saul.graph.state import GRAPH_NODE_NAMES

if TYPE_CHECKING:
    from app.features.agent_saul.application.projection.events import ProjectionEvent

_NODE_STATUS: dict[str, WorkflowStatus] = {
    "gateway": WorkflowStatus.INITIALIZED,
    "qna": WorkflowStatus.QNA_CLARIFICATION,
    "orchestrator": WorkflowStatus.PLAN_PENDING,
    "planner_generate": WorkflowStatus.PLAN_PENDING,
    "planner": WorkflowStatus.PLAN_AWAITING_APPROVAL,
    "ingestion": WorkflowStatus.INGESTING,
    "normalization": WorkflowStatus.NORMALIZING,
    "segmentation": WorkflowStatus.SEGMENTING,
    "entity_extraction": WorkflowStatus.EXTRACTING_ENTITIES,
    "relationship_mapping": WorkflowStatus.MAPPING_RELATIONSHIPS,
    "risk_analysis": WorkflowStatus.ANALYZING_RISKS,
    "compliance": WorkflowStatus.CHECKING_COMPLIANCE,
    "grounding_verification": WorkflowStatus.VERIFYING_GROUNDING,
    "human_review": WorkflowStatus.AWAITING_HUMAN_REVIEW,
    "finalization": WorkflowStatus.FINALIZING,
    "persist_memory": WorkflowStatus.PERSISTING_MEMORY,
}


def _object_dict(value: object) -> dict[object, object]:
    return cast("dict[object, object]", value) if isinstance(value, dict) else {}


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _specialist_event(name: str, data: dict[object, object]) -> ProjectionEvent | None:
    if name not in {SPECIALIST_START, SPECIALIST_FINISH, SPECIALIST_ERROR}:
        return None
    invocation = _optional_string(data.get("id"))
    parent = _optional_string(data.get("parent"))
    specialist = _optional_string(data.get("name"))
    if invocation is None or parent is None or specialist is None:
        return None
    if name == SPECIALIST_START:
        return SubagentStarted(run_id=invocation, parent_run_id=parent, name=specialist)
    return SubagentFinished(
        run_id=invocation,
        parent_run_id=parent,
        name=specialist,
        failed=name == SPECIALIST_ERROR,
    )


def project(event: object, step: int) -> ProjectionEvent | None:
    """Project one source occurrence without reordering or merging equal tokens.

    Source run and message IDs carry attribution. They repeat across chunks
    and are not delivery IDs. A resumed round has its own message lifecycle.
    """
    if not isinstance(event, dict):
        return None
    raw = _object_dict(event)
    event_type = raw.get("event")
    name = raw.get("name")
    source_run_id = _optional_string(raw.get("run_id"))
    metadata = _object_dict(raw.get("metadata"))
    data = _object_dict(raw.get("data"))

    if event_type == "on_custom_event" and isinstance(name, str):
        return _specialist_event(name, data)

    if event_type == "on_chat_model_stream":
        chunk = data.get("chunk")
        content = _optional_string(getattr(chunk, "content", None))
        if content is None:
            return None
        # Nested model calls are attributed to the enclosing graph node.
        node = metadata.get("langgraph_node", name)
        if not isinstance(node, str):
            node = name if isinstance(name, str) else ""
        return TokenDelta(
            node=node,
            token=content,
            source_run_id=source_run_id,
            subagent_run_id=_optional_string(metadata.get(SPECIALIST_RUN_ID)),
            source_message_id=_optional_string(getattr(chunk, "id", None)) or source_run_id,
        )

    if not isinstance(name, str) or name not in GRAPH_NODE_NAMES:
        return None
    source_step = metadata.get("langgraph_step")
    graph_step = source_step if isinstance(source_step, int) else step
    if event_type == "on_chain_start":
        return StepStarted(
            node=name,
            step=graph_step,
            status=_NODE_STATUS.get(name, WorkflowStatus.INITIALIZED),
            source_run_id=source_run_id,
        )
    if event_type == "on_chain_end":
        output = _object_dict(data.get("output"))
        status = output.get("status")
        return StepFinished(
            node=name,
            step=graph_step,
            output_keys=[key for key in output if isinstance(key, str)],
            status=WorkflowStatus(status)
            if isinstance(status, str) and status in WorkflowStatus
            else None,
            source_run_id=source_run_id,
        )
    return None


_PLAN = TypeAdapter(tuple[PlanStep, ...])
_READINESS = TypeAdapter(tuple[IngestionDocumentState, ...])


def _validated[T](adapter: TypeAdapter[T], value: object) -> T | None:
    if not isinstance(value, (list, tuple)):
        return None
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


def project_state(values: object) -> StatePatch:
    """Publish only the explicit state fields admitted to the console."""
    raw = _object_dict(values)
    status = raw.get("status")
    step = raw.get("current_step")
    return StatePatch(
        status=WorkflowStatus(status)
        if isinstance(status, str) and status in WorkflowStatus
        else None,
        step=step if type(step) is int and step >= 0 else None,
        plan=_validated(_PLAN, raw.get("plan")),
        document_readiness=_validated(_READINESS, raw.get("ingestion_state")),
    )


def project_step_state(event: object) -> StatePatch | None:
    """Read safe state updates from a normalized chain-end occurrence."""
    raw = _object_dict(event)
    output = _object_dict(_object_dict(raw.get("data")).get("output"))
    patch = project_state(output)
    if (
        patch.status is None
        and patch.step is None
        and patch.plan is None
        and patch.document_readiness is None
    ):
        return None
    return patch
