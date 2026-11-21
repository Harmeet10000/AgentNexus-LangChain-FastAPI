"""Transport-neutral Agent Saul application DTOs.

Inbound values (``SessionCommand``) are what the transport adapter hands the
service; outbound values (``SessionEvent``) are what the service hands the
transport adapter.  Neither side carries a wire discriminator or a WebSocket
frame shape — serialization, aliases, and the ``type`` field live in the inbound
HTTP transport layer (``app.features.agent_saul.adapters.inbound.http.dto``).
"""

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from app.features.agent_saul.domain.state import (
    HITLInterruptType,
    PlanStep,
    WorkflowStatus,
)

# ---------------------------------------------------------------------------
# Inbound commands (transport → application)
# ---------------------------------------------------------------------------


class StartSessionCommand(BaseModel, frozen=True):
    """Start a turn on a new or persisted thread."""

    kind: ClassVar[str] = "start"

    doc_id: str | None = Field(default=None, description="Legacy primary document ID")
    allowed_doc_ids: list[str] = Field(min_length=1)
    primary_doc_id: str | None = None
    user_query: str = Field(min_length=1, max_length=4096)
    thread_id: str | None = Field(
        default=None,
        description="Omit to start a new thread; supply to resume a persisted thread",
    )
    permissions: dict[str, bool] = Field(default_factory=dict)

    model_config = {"extra": "forbid"}


class ResumeCommand(BaseModel, frozen=True):
    """Resume a graph paused by ``interrupt()``."""

    kind: ClassVar[str] = "resume"

    thread_id: str
    action: Literal["approve", "reject", "modify"]
    feedback: str | None = Field(default=None, max_length=8192)
    modified_plan: list[PlanStep] | None = None
    overrides: list[dict[str, Any]] | None = None
    # Deprecated compatibility field. Deliberately ignored by the service;
    # reviewer authority comes from live tenant membership.
    reviewer_role: str | None = None

    model_config = {"extra": "forbid"}


class PingCommand(BaseModel, frozen=True):
    kind: ClassVar[str] = "ping"

    model_config = {"extra": "forbid"}


SessionCommand = StartSessionCommand | ResumeCommand | PingCommand


# ---------------------------------------------------------------------------
# Outbound events (application → transport)
# ---------------------------------------------------------------------------


class TokenEvent(BaseModel, frozen=True):
    """Streaming LLM token from within an active node."""

    node: str
    token: str


class NodeStartEvent(BaseModel, frozen=True):
    """A top-level graph node began execution."""

    node: str
    step: int
    status: WorkflowStatus


class NodeEndEvent(BaseModel, frozen=True):
    """A top-level graph node finished; ``output_keys`` names changed state."""

    node: str
    step: int
    output_keys: list[str]


class HITLInterruptEvent(BaseModel, frozen=True):
    """The graph paused at ``interrupt()`` awaiting a resume command."""

    thread_id: str
    interrupt_type: HITLInterruptType
    payload: dict[str, Any]
    message: str


class StateUpdateEvent(BaseModel, frozen=True):
    """Coarse-grained status transition between pipeline stages."""

    status: WorkflowStatus
    step: int
    total_steps: int


class ErrorEvent(BaseModel, frozen=True):
    node: str | None
    code: str
    message: str
    retryable: bool


class PongEvent(BaseModel, frozen=True):
    """Reply to a client keepalive."""


class DoneEvent(BaseModel, frozen=True):
    """Terminal event for a completed turn."""

    thread_id: str
    summary: str | None = None
    self_reviewed: bool = False
    reviewer_id: str | None = None
    reviewer_role: str | None = None


SessionEvent = (
    TokenEvent
    | NodeStartEvent
    | NodeEndEvent
    | HITLInterruptEvent
    | StateUpdateEvent
    | ErrorEvent
    | PongEvent
    | DoneEvent
)


# ---------------------------------------------------------------------------
# Session creation read model
# ---------------------------------------------------------------------------


class CreateSessionResult(BaseModel, frozen=True):
    thread_id: str
    ws_url: str = Field(description="Fully qualified WS endpoint the client should connect to")
