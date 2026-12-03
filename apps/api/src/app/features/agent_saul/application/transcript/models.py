"""Persistence-neutral transcript models shared by application consumers."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.features.agent_saul.application.transcript.projection import (
    TRANSCRIPT_SCHEMA_VERSION,
    SessionStatus,
    TurnRows,
)


class ApplyOutcome(BaseModel):
    """What an atomic transcript projection application did."""

    model_config = ConfigDict(frozen=True)

    applied: bool
    reason: str = "applied"
    rows_inserted: int = 0
    turn_seq: int | None = None
    turn_opened: bool = False


class TranscriptTurnContext(BaseModel):
    """Projection and recorder state for one transcript turn."""

    model_config = ConfigDict(frozen=True)

    existing_keys: frozenset[str] = frozenset()
    turn_rows: TurnRows = TurnRows()
    session_status: SessionStatus | None = None
    turn_count: int = 0
    last_checkpoint_id: str | None = None
    last_checkpoint_ts: datetime | None = None


class TranscriptMessage(BaseModel):
    """Transcript row read model, ordered by turn, ordinal, then cursor id."""

    model_config = ConfigDict(frozen=True)

    row_id: int
    turn_seq: int
    ordinal: int
    kind: str
    role: str
    content: str | None
    model: str | None = None
    tokens_used: int | None = None
    redacted: bool = False
    created_at: datetime | None = None
    extra_metadata: dict[str, Any] = Field(default_factory=dict)


class FindingsReviewFact(BaseModel):
    """Safe status of the durable findings-review audit fact."""

    model_config = ConfigDict(frozen=True)

    status: Literal["reviewed", "not_reviewed", "unavailable"]
    reviewed_at: datetime | None = None


class SessionMeta(BaseModel):
    """Persistence-neutral session metadata read model."""

    model_config = ConfigDict(frozen=True)

    row_id: int = 0
    session_id: str
    user_id: str
    title: str | None = None
    status: str = SessionStatus.ACTIVE.value
    schema_version: int = TRANSCRIPT_SCHEMA_VERSION
    turn_count: int = 0
    last_checkpoint_id: str | None = None
    last_checkpoint_ts: datetime | None = None
    gc_pending: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None
    tenant_id: str | None = None
    document_scope: tuple[str, ...] = ()
    attention_required: bool = False
    interrupt_reason: str | None = None
