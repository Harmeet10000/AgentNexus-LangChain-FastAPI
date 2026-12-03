"""The bounded AG-UI wire input and narrower Agent Saul run command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, JsonValue, model_validator

from app.features.agent_saul.application.interrupts import DecisionContext
from app.features.agent_saul.domain.state import (
    HITLInterruptType,
    IngestionDocumentStatus,
    PlanActionType,
    WorkflowStatus,
)

if TYPE_CHECKING:
    from typing import Self

    from app.features.agent_saul.application.projection.events import InterruptOpened


class RunMessage(BaseModel, extra="forbid", frozen=True):
    id: str = Field(min_length=1, max_length=128)
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4096)


class RunScope(BaseModel, extra="forbid", frozen=True):
    model_config = {"populate_by_name": True}

    allowed_doc_ids: tuple[str, ...] = Field(alias="allowedDocIds", min_length=1, max_length=64)
    primary_doc_id: str | None = Field(alias="primaryDocId", default=None, max_length=100)

    @model_validator(mode="after")
    def require_bounded_doc_ids(self) -> Self:
        if any(not doc_id or len(doc_id) > 100 for doc_id in self.allowed_doc_ids):
            message = "Document ids must contain 1 to 100 characters"
            raise ValueError(message)
        return self


class ProjectedPlanStep(BaseModel, extra="forbid", frozen=True):
    """Bounded plan item emitted by Agent Saul's public state projection."""

    step_id: str = Field(min_length=1, max_length=128)
    action: PlanActionType
    description: str = Field(max_length=4096)
    input_keys: tuple[Annotated[str, Field(max_length=128)], ...] = Field(default=(), max_length=32)
    depends_on: tuple[Annotated[str, Field(max_length=128)], ...] = Field(default=(), max_length=32)


class ProjectedDocumentReadiness(BaseModel, extra="forbid", frozen=True):
    """Bounded readiness item emitted in the public state projection."""

    document_id: str = Field(min_length=1, max_length=100)
    status: IngestionDocumentStatus
    warning_count: int = Field(default=0, ge=0, le=10_000)
    error_code: str | None = Field(default=None, max_length=128)
    retryable: bool = False


class ProjectedRunState(BaseModel, extra="forbid", frozen=True):
    """Client-echoed AG-UI snapshot; informational and never an authority source."""

    status: WorkflowStatus
    plan: tuple[ProjectedPlanStep, ...] = Field(max_length=64)
    step: int = Field(ge=0, le=10_000)
    document_readiness: tuple[ProjectedDocumentReadiness, ...] = Field(max_length=64)
    total_steps: int | None = Field(default=None, ge=0, le=10_000)


class ResumeAnswer(BaseModel, extra="forbid", frozen=True):
    interrupt_id: str = Field(alias="interruptId", min_length=1, max_length=128)
    value: JsonValue

    @model_validator(mode="after")
    def require_bounded_value(self) -> Self:
        if len(json.dumps(self.value, separators=(",", ":"))) > 16_384:
            message = "Resume values must not exceed 16384 JSON characters"
            raise ValueError(message)
        return self


class RunTool(BaseModel, extra="forbid", frozen=True):
    """Protocol-shaped tool declaration; this endpoint deliberately executes none."""

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(max_length=1024)
    parameters: JsonValue | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict, max_length=16)


class RunContext(BaseModel, extra="forbid", frozen=True):
    """Protocol-shaped context item; this endpoint accepts only an empty list."""

    description: str = Field(max_length=256)
    value: str = Field(max_length=4096)


class RunAgentInput(BaseModel, extra="forbid", frozen=True):
    """Strict, bounded AG-UI 1.0.5 wire envelope accepted by the console route."""

    model_config = {"populate_by_name": True}

    thread_id: UUID = Field(alias="threadId")
    run_id: UUID = Field(alias="runId")
    protocol_version: Literal["1.0"] | None = Field(default=None, alias="protocolVersion")
    messages: tuple[RunMessage, ...] = Field(default=(), max_length=128)
    state: RunScope | ProjectedRunState | None = None
    tools: tuple[RunTool, ...] = Field(default=(), max_length=16)
    context: tuple[RunContext, ...] = Field(default=(), max_length=16)
    forwarded_props: dict[str, JsonValue] = Field(
        default_factory=dict, alias="forwardedProps", max_length=16
    )
    resume: tuple[ResumeAnswer, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def reject_unsupported_semantics(self) -> Self:
        if self.tools:
            message = "Client-provided tools are not supported"
            raise ValueError(message)
        if self.context:
            message = "Client-provided context is not supported"
            raise ValueError(message)
        if self.forwarded_props:
            message = "Client-provided forwardedProps are not supported"
            raise ValueError(message)
        if self.resume:
            if self.state is not None and not isinstance(self.state, ProjectedRunState):
                message = "A resume state must be the bounded server-projected AG-UI state"
                raise ValueError(message)
        elif self.state is not None and not isinstance(self.state, RunScope):
            message = "A new run state must contain the initial document scope"
            raise ValueError(message)
        return self

    def to_command(self) -> RunCommand:
        """Drop protocol metadata and return only the authority-checked app input."""
        return RunCommand(
            thread_id=self.thread_id,
            messages=self.messages,
            state=self.state if isinstance(self.state, RunScope) and not self.resume else None,
            resume=self.resume,
        )


class RunCommand(BaseModel, extra="forbid", frozen=True):
    """Narrow Agent Saul command; protocol-only fields never enter the service."""

    thread_id: UUID
    messages: tuple[RunMessage, ...] = Field(default=(), max_length=128)
    state: RunScope | None = None
    resume: tuple[ResumeAnswer, ...] = Field(default=(), max_length=32)

    @property
    def user_message(self) -> RunMessage | None:
        return next(
            (message for message in reversed(self.messages) if message.role == "user"), None
        )

    @model_validator(mode="after")
    def require_command_scope(self) -> Self:
        interrupt_ids = [answer.interrupt_id for answer in self.resume]
        if len(set(interrupt_ids)) != len(interrupt_ids):
            message = "Resume interrupt ids must be unique"
            raise ValueError(message)
        if not self.resume and (self.user_message is None or not self.user_message.content.strip()):
            message = "A run requires a user message or a resume answer"
            raise ValueError(message)
        if not self.resume and self.state is None:
            message = "A start run requires a document scope"
            raise ValueError(message)
        return self


class ConsoleBootstrap(BaseModel, extra="forbid", frozen=True):
    """Authenticated console epoch and coarse Agent Saul capability facts."""

    identity_epoch: str = Field(min_length=64, max_length=64)
    new_reviews_available: bool


class ConsoleInterruptMetadata(BaseModel, frozen=True):
    ui: str
    decision_context: DecisionContext | None = Field(
        default=None, serialization_alias="decisionContext"
    )


class ConsoleInterrupt(BaseModel, frozen=True):
    """The public decision view shared by live and restored interrupts."""

    id: str
    reason: HITLInterruptType
    message: str
    response_schema: dict[str, JsonValue] = Field(serialization_alias="responseSchema")
    metadata: ConsoleInterruptMetadata

    @classmethod
    def from_event(cls, event: InterruptOpened) -> ConsoleInterrupt:
        return cls(
            id=event.interrupt_id,
            reason=event.interrupt_type,
            message=event.message,
            response_schema=event.response_schema,
            metadata=ConsoleInterruptMetadata(
                ui=str(event.metadata.get("ui", "")),
                decision_context=event.decision_context,
            ),
        )


class ConsolePrimaryDocument(BaseModel, extra="forbid", frozen=True):
    """Current checkpoint identity plus live, owner-authorized readiness."""

    document_id: str = Field(min_length=1, max_length=100, serialization_alias="documentId")
    readiness_status: Literal[
        "completed", "completed_with_warnings", "not_ready", "failed", "unavailable"
    ] = Field(serialization_alias="readinessStatus")


class ConsoleInterruptPage(BaseModel, frozen=True):
    interrupts: tuple[ConsoleInterrupt, ...]
    primary_document: ConsolePrimaryDocument | None = Field(
        default=None, serialization_alias="primaryDocument"
    )
