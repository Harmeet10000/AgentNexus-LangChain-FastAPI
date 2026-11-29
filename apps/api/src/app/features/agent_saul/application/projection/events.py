"""The closed set of facts an execution transport can encode."""

from typing import Any, Literal

from pydantic import BaseModel

from app.features.agent_saul.application.interrupts import DecisionContext
from app.features.agent_saul.domain.state import (
    HITLInterruptType,
    IngestionDocumentState,
    PlanStep,
    WorkflowStatus,
)


class TokenDelta(BaseModel, frozen=True):
    kind: Literal["token_delta"] = "token_delta"
    node: str
    token: str
    source_run_id: str | None = None
    source_message_id: str | None = None
    subagent_run_id: str | None = None


class StepStarted(BaseModel, frozen=True):
    kind: Literal["step_started"] = "step_started"
    node: str
    step: int
    status: WorkflowStatus
    source_run_id: str | None = None


class StepFinished(BaseModel, frozen=True):
    kind: Literal["step_finished"] = "step_finished"
    node: str
    step: int
    output_keys: list[str]
    status: WorkflowStatus | None = None
    source_run_id: str | None = None


class StatusChanged(BaseModel, frozen=True):
    kind: Literal["status_changed"] = "status_changed"
    status: WorkflowStatus
    step: int
    total_steps: int


class StatePatch(BaseModel, frozen=True):
    """Typed state updates. A transport applies them to its synchronized state."""

    kind: Literal["state_patch"] = "state_patch"
    status: WorkflowStatus | None = None
    plan: tuple[PlanStep, ...] | None = None
    step: int | None = None
    document_readiness: tuple[IngestionDocumentState, ...] | None = None


class InterruptOpened(BaseModel, frozen=True):
    kind: Literal["interrupt_opened"] = "interrupt_opened"
    thread_id: str
    interrupt_type: HITLInterruptType
    interrupt_id: str
    payload: dict[str, Any]
    message: str
    response_schema: dict[str, Any]
    metadata: dict[str, Any]
    decision_context: DecisionContext | None = None


class SubagentStarted(BaseModel, frozen=True):
    kind: Literal["subagent_started"] = "subagent_started"
    run_id: str
    parent_run_id: str
    name: str


class SubagentFinished(BaseModel, frozen=True):
    kind: Literal["subagent_finished"] = "subagent_finished"
    run_id: str
    parent_run_id: str
    name: str
    failed: bool = False


class RunTerminal(BaseModel, frozen=True):
    """A successful completion of the graph execution."""

    kind: Literal["run_terminal"] = "run_terminal"
    thread_id: str
    summary: str | None = None
    self_reviewed: bool = False
    reviewer_id: str | None = None
    reviewer_role: str | None = None


type ProjectionEvent = (
    TokenDelta
    | StepStarted
    | StepFinished
    | StatusChanged
    | StatePatch
    | InterruptOpened
    | SubagentStarted
    | SubagentFinished
    | RunTerminal
)
