"""Application-owned transcript persistence port.

One cohesive seam matches the single transaction boundary implemented by the
concrete repository. Only methods that application modules actually call belong
here; the SQLAlchemy implementation lives in the Postgres outbound adapter.
The factory seam below lets the application obtain that repository without
knowing which external system implements it.
"""

from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, Protocol

from app.features.agent_saul.application.transcript.errors import TranscriptError, TranscriptResult
from app.features.agent_saul.application.transcript.models import (
    ApplyOutcome,
    FindingsReviewFact,
    SessionMeta,
    TranscriptMessage,
    TranscriptTurnContext,
)
from app.features.agent_saul.application.transcript.projection import Projection


class TranscriptCancellationUnitOfWork(Protocol):
    """Caller-owned transaction surface for one cancellation transition."""

    @property
    def commit_failure(self) -> TranscriptError | None: ...

    async def mark_cancelled(self, *, session_id: str, user_id: str) -> TranscriptResult[bool]: ...


class TranscriptCancellationUnitOfWorkFactory(Protocol):
    """Open the short transaction used to persist an aborted HTTP phase."""

    def __call__(self) -> AbstractAsyncContextManager[TranscriptCancellationUnitOfWork]: ...


class TranscriptRepository(Protocol):
    """Transcript persistence surface consumed by the application layer."""

    async def ensure_session(
        self,
        *,
        session_id: str,
        user_id: str,
        tenant_id: str | None = None,
        document_scope: Sequence[str] = (),
    ) -> TranscriptResult[bool]: ...

    async def record_plan_decision_fact(
        self,
        *,
        session_id: str,
        user_id: str,
        decision_key: str,
        modified: bool,
        checkpoint_id: str | None = None,
    ) -> TranscriptResult[bool]: ...

    async def record_review_decision_fact(
        self,
        *,
        session_id: str,
        user_id: str,
        action: str,
        interrupt_type: str,
        reviewer_id: str,
        reviewer_role: str,
        self_reviewed: bool,
        checkpoint_id: str | None = None,
    ) -> TranscriptResult[bool]: ...

    async def apply_projection(
        self,
        projection: Projection,
        *,
        user_id: str,
        session_id: str,
        usage: Mapping[str, int] | None = None,
        usage_metadata: Mapping[str, Mapping[str, Any]] | None = None,
        prior_checkpoint_id: str | None,
        interrupt_reason: str | None = None,
    ) -> TranscriptResult[ApplyOutcome]: ...

    async def insert_rows_only(
        self,
        projection: Projection,
        *,
        user_id: str,
        session_id: str,
    ) -> TranscriptResult[ApplyOutcome]: ...

    async def get_sweep_context(
        self,
        *,
        session_id: str,
    ) -> TranscriptResult[tuple[str, TranscriptTurnContext]]: ...

    async def peek_session_checkpoint(
        self,
        *,
        session_id: str,
    ) -> TranscriptResult[tuple[str | None, datetime | None]]: ...

    async def list_stale_sessions(
        self,
        *,
        older_than: datetime,
        terminal_statuses: frozenset[str],
        limit: int = 20,
    ) -> TranscriptResult[Sequence[SessionMeta]]: ...

    async def list_gc_candidates(
        self,
        *,
        older_than: datetime,
        limit: int = 20,
    ) -> TranscriptResult[Sequence[SessionMeta]]: ...

    async def stamp_gc_audit(
        self,
        *,
        session_id: str,
        deleted_checkpoint_id: str | None,
        swept_at: datetime,
        pending: bool = True,
    ) -> TranscriptResult[bool]: ...

    async def confirm_gc_audit(
        self,
        *,
        session_id: str,
        confirmed_at: datetime,
    ) -> TranscriptResult[bool]: ...

    async def get_turn_context(
        self,
        *,
        session_id: str,
        user_id: str,
    ) -> TranscriptResult[TranscriptTurnContext]: ...

    async def get_session_meta(
        self,
        *,
        session_id: str,
        user_id: str,
    ) -> TranscriptResult[SessionMeta]: ...

    async def get_session_meta_for_tenant(
        self, *, session_id: str, user_id: str, tenant_id: str
    ) -> TranscriptResult[SessionMeta]: ...

    async def list_session_summaries(
        self,
        *,
        user_id: str,
        tenant_id: str,
        authorized_document_ids: Sequence[str],
        limit: int,
        after_updated_at: datetime | None = None,
        after_id: int | None = None,
        status: str | None = None,
        attention_required: bool | None = None,
        document_id: str | None = None,
    ) -> TranscriptResult[Sequence[SessionMeta]]: ...

    async def read_transcript(
        self,
        *,
        session_id: str,
        user_id: str,
        limit: int = 500,
        after_turn_seq: int | None = None,
        after_ordinal: int | None = None,
        after_id: int | None = None,
    ) -> TranscriptResult[Sequence[TranscriptMessage]]: ...

    async def get_findings_review_fact(
        self, *, session_id: str, user_id: str, tenant_id: str
    ) -> TranscriptResult[FindingsReviewFact]: ...


class TranscriptRepositoryFactory(Protocol):
    """Narrow application-owned seam for obtaining one transcript repository."""

    def __call__(self) -> TranscriptRepository: ...
