"""Agent Saul transport DTOs: HTTP request/response and the WebSocket wire format.

The application layer owns transport-neutral ``SessionCommand``/``SessionEvent``
values (``app.features.agent_saul.application.dto``).  This module is the
boundary that translates between those values and the client-facing wire:
discriminated ``type`` frames, aliases, and JSON shapes live here only.

Inbound:  wire frame → ``to_*_command`` → application command
Outbound: application event → ``frame_for_event`` → wire frame
"""

from typing import Annotated, Any, Literal, assert_never

from pydantic import BaseModel, Field, TypeAdapter, model_validator

from app.features.agent_saul.application.dto import (
    DoneEvent,
    ErrorEvent,
    HITLInterruptEvent,
    NodeEndEvent,
    NodeStartEvent,
    PingCommand,
    PongEvent,
    ResumeCommand,
    SessionCommand,
    SessionEvent,
    StartSessionCommand,
    StateUpdateEvent,
    TokenEvent,
)
from app.features.agent_saul.domain.state import (
    HITLInterruptType,
    PlanStep,
    WorkflowStatus,
)

# ---------------------------------------------------------------------------
# HTTP request
# ---------------------------------------------------------------------------


class CreateSessionRequest(BaseModel):
    """POST /agent-saul/sessions — pre-flight before WS connection."""

    doc_id: str | None = None
    allowed_doc_ids: list[str] = Field(default_factory=list)
    primary_doc_id: str | None = None
    user_query: str = Field(min_length=1, max_length=4096)
    permissions: dict[str, bool] = Field(default_factory=dict)

    model_config = {"extra": "forbid"}

    @model_validator(mode="before")
    @classmethod
    def normalize_document_scope(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        doc_id = value.get("doc_id")
        raw_ids_obj = value.get("allowed_doc_ids")
        raw_ids = raw_ids_obj if isinstance(raw_ids_obj, list) else []
        ids = list(dict.fromkeys([*raw_ids, *([doc_id] if doc_id else [])]))
        if not ids:
            message = "at least one document ID is required"
            raise ValueError(message)
        primary = value.get("primary_doc_id") or doc_id or ids[0]
        if primary not in ids:
            message = "primary_doc_id must be included in allowed_doc_ids"
            raise ValueError(message)
        return {**value, "allowed_doc_ids": ids, "primary_doc_id": primary, "doc_id": primary}


# ---------------------------------------------------------------------------
# Inbound WS messages (client → server)
# ---------------------------------------------------------------------------


class WSStartMessage(BaseModel, frozen=True):
    """First message on a new WS connection.  Kicks off the graph."""

    type: Literal["start"] = "start"
    # ``doc_id`` remains accepted for rolling-client compatibility. New
    # clients should send ``allowed_doc_ids`` and optionally ``primary_doc_id``.
    doc_id: str | None = Field(default=None, description="Legacy primary document ID")
    allowed_doc_ids: list[str] = Field(default_factory=list)
    primary_doc_id: str | None = None
    user_query: str = Field(min_length=1, max_length=4096)
    thread_id: str | None = Field(
        default=None,
        description="Omit to start a new thread; supply to resume a persisted thread",
    )
    permissions: dict[str, bool] = Field(default_factory=dict)

    model_config = {"extra": "forbid"}

    @model_validator(mode="before")
    @classmethod
    def normalize_document_scope(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        doc_id = value.get("doc_id")
        raw_ids_obj = value.get("allowed_doc_ids")
        raw_ids = raw_ids_obj if isinstance(raw_ids_obj, list) else []
        ids = list(dict.fromkeys([*raw_ids, *([doc_id] if doc_id else [])]))
        if not ids:
            message = "at least one document ID is required"
            raise ValueError(message)
        primary = value.get("primary_doc_id") or doc_id or ids[0]
        if primary not in ids:
            message = "primary_doc_id must be included in allowed_doc_ids"
            raise ValueError(message)
        return {**value, "allowed_doc_ids": ids, "primary_doc_id": primary, "doc_id": primary}


class WSResumeMessage(BaseModel, frozen=True):
    """Sent by the client to resume a graph paused by interrupt()."""

    type: Literal["resume"] = "resume"
    thread_id: str
    action: Literal["approve", "reject", "modify"]
    feedback: str | None = Field(default=None, max_length=8192)
    modified_plan: list[PlanStep] | None = None
    # Human review fields — populated when action relates to human_review HITL
    overrides: list[dict[str, Any]] | None = None
    # Deprecated compatibility field. It is deliberately ignored by the
    # service; reviewer authority comes from live tenant membership.
    reviewer_role: str | None = None

    model_config = {"extra": "forbid"}


class WSPingMessage(BaseModel, frozen=True):
    type: Literal["ping"] = "ping"

    model_config = {"extra": "forbid"}


WSInboundMessage = WSStartMessage | WSResumeMessage | WSPingMessage
WSInbound = Annotated[WSInboundMessage, Field(discriminator="type")]

# Module-level TypeAdapter — built once, reused on every WS frame parse.
ws_inbound_adapter: TypeAdapter[WSInbound] = TypeAdapter(WSInbound)


# ---------------------------------------------------------------------------
# Outbound WS frames (server → client)
# ---------------------------------------------------------------------------


class WSTokenFrame(BaseModel, frozen=True):
    """Streaming LLM token from within an active node."""

    type: Literal["token"] = "token"
    node: str
    token: str


class WSNodeStartFrame(BaseModel, frozen=True):
    """Emitted when a top-level graph node begins execution."""

    type: Literal["node_start"] = "node_start"
    node: str
    step: int
    status: WorkflowStatus


class WSNodeEndFrame(BaseModel, frozen=True):
    """Emitted when a top-level graph node finishes. output_keys tells the
    client which state fields changed — avoids sending full state diffs."""

    type: Literal["node_end"] = "node_end"
    node: str
    step: int
    output_keys: list[str]


class WSHITLInterruptFrame(BaseModel, frozen=True):
    """Graph paused at interrupt(). Client must send WSResumeMessage to continue."""

    type: Literal["hitl_interrupt"] = "hitl_interrupt"
    thread_id: str
    interrupt_type: HITLInterruptType
    payload: dict[str, Any]
    message: str


class WSStateUpdateFrame(BaseModel, frozen=True):
    """Coarse-grained status transition between pipeline stages."""

    type: Literal["state_update"] = "state_update"
    status: WorkflowStatus
    step: int
    total_steps: int


class WSErrorFrame(BaseModel, frozen=True):
    type: Literal["error"] = "error"
    node: str | None
    code: str
    message: str
    retryable: bool


class WSPongFrame(BaseModel, frozen=True):
    type: Literal["pong"] = "pong"


class WSDoneFrame(BaseModel, frozen=True):
    """Terminal frame.  Client should close the WS after receiving this."""

    type: Literal["done"] = "done"
    thread_id: str
    summary: str | None = None
    self_reviewed: bool = False
    reviewer_id: str | None = None
    reviewer_role: str | None = None


WSOutbound = (
    WSTokenFrame
    | WSNodeStartFrame
    | WSNodeEndFrame
    | WSHITLInterruptFrame
    | WSStateUpdateFrame
    | WSErrorFrame
    | WSPongFrame
    | WSDoneFrame
)


# ---------------------------------------------------------------------------
# HTTP response
# ---------------------------------------------------------------------------


class CreateSessionResponse(BaseModel, frozen=True):
    thread_id: str
    ws_url: str = Field(description="Fully qualified WS endpoint the client should connect to")


# ---------------------------------------------------------------------------
# Inbound mapping: wire frame → application command
# ---------------------------------------------------------------------------


def to_start_command(message: WSStartMessage) -> StartSessionCommand:
    return StartSessionCommand(
        doc_id=message.doc_id,
        allowed_doc_ids=list(message.allowed_doc_ids),
        primary_doc_id=message.primary_doc_id,
        user_query=message.user_query,
        thread_id=message.thread_id,
        permissions=dict(message.permissions),
    )


def to_resume_command(message: WSResumeMessage) -> ResumeCommand:
    return ResumeCommand(
        thread_id=message.thread_id,
        action=message.action,
        feedback=message.feedback,
        modified_plan=message.modified_plan,
        overrides=message.overrides,
        reviewer_role=message.reviewer_role,
    )


def to_session_command(message: WSInboundMessage) -> SessionCommand:
    if isinstance(message, WSStartMessage):
        return to_start_command(message)
    if isinstance(message, WSResumeMessage):
        return to_resume_command(message)
    if isinstance(message, WSPingMessage):
        return PingCommand()
    assert_never(message)


# ---------------------------------------------------------------------------
# Outbound presentation: application event → wire frame
# ---------------------------------------------------------------------------


def frame_for_event(event: SessionEvent) -> WSOutbound:
    if isinstance(event, TokenEvent):
        return WSTokenFrame(node=event.node, token=event.token)
    if isinstance(event, NodeStartEvent):
        return WSNodeStartFrame(node=event.node, step=event.step, status=event.status)
    if isinstance(event, NodeEndEvent):
        return WSNodeEndFrame(node=event.node, step=event.step, output_keys=event.output_keys)
    if isinstance(event, HITLInterruptEvent):
        return WSHITLInterruptFrame(
            thread_id=event.thread_id,
            interrupt_type=event.interrupt_type,
            payload=event.payload,
            message=event.message,
        )
    if isinstance(event, StateUpdateEvent):
        return WSStateUpdateFrame(
            status=event.status,
            step=event.step,
            total_steps=event.total_steps,
        )
    if isinstance(event, ErrorEvent):
        return WSErrorFrame(
            node=event.node,
            code=event.code,
            message=event.message,
            retryable=event.retryable,
        )
    if isinstance(event, PongEvent):
        return WSPongFrame()
    if isinstance(event, DoneEvent):
        return WSDoneFrame(
            thread_id=event.thread_id,
            summary=event.summary,
            self_reviewed=event.self_reviewed,
            reviewer_id=event.reviewer_id,
            reviewer_role=event.reviewer_role,
        )
    assert_never(event)
