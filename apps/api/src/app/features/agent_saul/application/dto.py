"""Transport-neutral Agent Saul application DTOs.

Inbound values (``SessionCommand``) are what the transport adapter hands the
service; outbound values (``SessionEvent``) are what the service hands the
transport adapter.  Neither side carries a wire discriminator or a WebSocket
frame shape — serialization, aliases, and the ``type`` field live in the inbound
HTTP transport layer (``app.features.agent_saul.adapters.inbound.http.dto``).
"""

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from app.features.agent_saul.application.projection.events import ProjectionEvent
from app.features.agent_saul.domain.state import PlanStep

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


class InterruptResumeAnswer(BaseModel, frozen=True):
    """AG-UI answer addressed to one currently open public interrupt id."""

    interrupt_id: str = Field(min_length=1, max_length=128)
    value: Any

    model_config = {"extra": "forbid"}


class ResumeCommand(BaseModel, frozen=True):
    """Resume a graph paused by ``interrupt()``."""

    kind: ClassVar[str] = "resume"

    thread_id: str
    action: Literal["approve", "reject", "modify"] = "approve"
    feedback: str | None = Field(default=None, max_length=8192)
    modified_plan: list[PlanStep] | None = None
    overrides: list[dict[str, Any]] | None = None
    interrupt_answers: tuple[InterruptResumeAnswer, ...] = Field(default=(), max_length=32)
    resume_value: dict[str, Any] | None = None
    # Deprecated compatibility field. Deliberately ignored by the service;
    # reviewer authority comes from live tenant membership.
    reviewer_role: str | None = None

    model_config = {"extra": "forbid"}


class PingCommand(BaseModel, frozen=True):
    kind: ClassVar[str] = "ping"

    model_config = {"extra": "forbid"}


SessionCommand = StartSessionCommand | ResumeCommand | PingCommand


class FindingsReviewRead(BaseModel, frozen=True):
    status: Literal["reviewed", "not_reviewed", "unavailable"]
    reviewed_at: str | None = None


class FinalReportRead(BaseModel, frozen=True):
    """Typed application result for an owner-authorized report read."""

    status: Literal["absent", "available", "unavailable"]
    findings_reviewed: FindingsReviewRead
    report_finalized: Literal["verified", "unavailable"]
    report_version: str | None
    report: dict[str, object] | None


# ---------------------------------------------------------------------------
# Outbound events (application → transport)
# ---------------------------------------------------------------------------


class ErrorEvent(BaseModel, frozen=True):
    node: str | None
    code: str
    message: str
    retryable: bool


class PongEvent(BaseModel, frozen=True):
    """Reply to a client keepalive."""


type SessionEvent = ProjectionEvent | ErrorEvent | PongEvent


# ---------------------------------------------------------------------------
# Session creation read model
# ---------------------------------------------------------------------------


class CreateSessionResult(BaseModel, frozen=True):
    thread_id: str
    ws_url: str = Field(description="Fully qualified WS endpoint the client should connect to")
