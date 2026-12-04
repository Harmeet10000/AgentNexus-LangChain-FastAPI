"""Drive new and resumed Agent Saul runs through an application event sink."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, assert_never, cast
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from psycopg import Error as PostgresError
from redis.exceptions import RedisError
from returns.result import Failure, Success

from app.features.agent_saul.application.dto import (
    CreateSessionResult,
    ErrorEvent,
    FinalReportRead,
    FindingsReviewRead,
    ResumeCommand,
    StartSessionCommand,
)
from app.features.agent_saul.application.interrupts import (
    decision_context,
    interrupt_metadata,
    public_interrupt_id,
    resolve_resume_answers,
    response_schema,
)
from app.features.agent_saul.application.observability import (
    record_interrupt_wait,
    record_resume_refusal,
    record_run_duration,
)
from app.features.agent_saul.application.ports.document_source import (
    DOCUMENT_SOURCE_CONFIG_KEY,
    DocumentReadiness,
    DocumentTextFailureCode,
    document_content_source_from_config,
)
from app.features.agent_saul.application.ports.sink import RunConsumerOverflowError
from app.features.agent_saul.application.projection.events import (
    InterruptOpened,
    RunTerminal,
    StepFinished,
)
from app.features.agent_saul.application.projection.project import (
    project,
    project_state,
    project_step_state,
)
from app.features.agent_saul.application.runtime import thread_owner_violates
from app.features.agent_saul.application.thread_lock import ThreadLock
from app.features.agent_saul.application.transcript.projection import PAUSE_WINDOW
from app.features.agent_saul.application.transcript.recorder import PlanResumeEvidence, TurnRecorder
from app.features.agent_saul.domain.budget import BudgetLedger, BudgetLimits
from app.features.agent_saul.domain.errors import (
    AgentSaulDocumentIngestionFailedError,
    AgentSaulDocumentNotFoundError,
    AgentSaulDocumentNotReadyError,
    AgentSaulInfrastructureError,
    AgentSaulRunThreadNotFoundError,
    AgentSaulValidationError,
)
from app.features.agent_saul.domain.state import (
    FinalReport,
    HITLInterruptType,
    PlanStep,
    WorkflowStatus,
    initial_ingestion_state,
)
from app.features.agent_saul.graph.state import (
    _MIGRATABLE_STATE_SCHEMA_VERSIONS,
    STATE_SCHEMA_VERSION,
    StateSchemaVersionError,
    hydrate_state,
    legacy_resume_update,
)
from app.features.auth.public import LegalRole
from app.platform.config import get_settings
from app.platform.http.result.logging import log_expected_failure
from app.platform.observability.logging import logger, trace_layer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from typing import Any

    from redis.asyncio import Redis

    from app.features.agent_saul.application.ports.document_source import (
        DocumentContentResult,
        DocumentContentSource,
        DocumentReadinessState,
        DocumentTextFailure,
    )
    from app.features.agent_saul.application.ports.live_authorization import LiveAuthorizationReader
    from app.features.agent_saul.application.ports.sink import RunSink
    from app.features.agent_saul.application.ports.transcript_repository import (
        TranscriptCancellationUnitOfWorkFactory,
        TranscriptRepositoryFactory,
    )
    from app.features.agent_saul.application.projection.events import StatePatch
    from app.features.agent_saul.application.runtime import SaulThreadContext
    from app.features.agent_saul.domain.errors import AgentSaulError, AgentSaulResult
    from app.features.agent_saul.domain.state import Citation, EvidenceRef


def _document_preflight_error(
    failure: DocumentTextFailure,
    *,
    user_id: str,
    doc_id: str,
) -> AgentSaulError:
    """Document-content source failure → agent_saul's HTTP-facing union.

    Same user-scoping semantics as the WS thread owner gate: a foreign
    doc_id reads as NOT_FOUND, revealing nothing about other users' rows.
    """
    match failure.code:
        case DocumentTextFailureCode.NOT_FOUND:
            return AgentSaulDocumentNotFoundError(
                message=failure.message or "Requested document does not exist for this user",
                details={"source": "document_content_source"},
                doc_id=doc_id,
                user_id=user_id,
            )
        case DocumentTextFailureCode.UNAVAILABLE:
            return AgentSaulInfrastructureError(
                message="Document content source is unavailable",
                details={"doc_id": doc_id, "user_id": user_id},
            )
        case DocumentTextFailureCode.EMPTY:
            return AgentSaulValidationError(
                message="Requested document has no retrievable content",
                details={"doc_id": doc_id, "user_id": user_id},
            )
        case _ as unreachable:
            assert_never(unreachable)


def _document_readiness_error(
    readiness: DocumentReadiness,
    *,
    user_id: str,
    doc_id: str,
) -> AgentSaulError | None:
    """Translate a persisted ingestion state into a session admission error."""
    if readiness.status == "completed":
        return None
    details: dict[str, object] = {
        "doc_id": doc_id,
        "user_id": user_id,
        "ingestion_status": readiness.status,
        "warning_count": readiness.warning_count,
        "warnings": list(readiness.warnings),
    }
    if readiness.error_code is not None:
        details["error_code"] = readiness.error_code
    if readiness.error_message is not None:
        details["error_message"] = readiness.error_message
    if readiness.status == "completed_with_warnings":
        if get_settings().DOCUMENTS_PHASE3_INGESTION_ENABLED:
            return None
        return AgentSaulDocumentNotReadyError(
            message="Warning-bearing ingestion is held while Phase 3 is disabled",
            details=details,
            source="document_content_source",
            doc_id=doc_id,
            status=readiness.status,
        )
    if readiness.status == "failed":
        return AgentSaulDocumentIngestionFailedError(
            message=readiness.error_message or "Document ingestion failed",
            details=details,
            source="document_content_source",
            doc_id=doc_id,
            status=readiness.status,
        )
    return AgentSaulDocumentNotReadyError(
        message="Document ingestion is not complete",
        details=details,
        source="document_content_source",
        doc_id=doc_id,
        status=readiness.status,
    )


async def _source_readiness(
    source: DocumentContentSource,
    *,
    user_id: str,
    doc_id: str,
    tenant_id: str | None,
) -> DocumentContentResult[DocumentReadiness]:
    """Read readiness while keeping old source doubles source-compatible.

    The protocol now includes ``check_readiness``.  The compatibility fallback
    is intentionally only for injected legacy test doubles and old deployments;
    the production Postgres adapter always implements the status query.
    """
    checker = getattr(source, "check_readiness", None)
    if not callable(checker):
        return Success(DocumentReadiness(status="completed"))
    kwargs: dict[str, str] = {"user_id": user_id, "doc_id": doc_id}
    if tenant_id is not None:
        kwargs["tenant_id"] = tenant_id
    return await cast("Any", checker)(**kwargs)


@dataclass(slots=True)
class ActiveRun:
    """Lease and recorder shared by successive turns on one connection."""

    lock: ThreadLock
    config: RunnableConfig
    recorder: TurnRecorder
    transcript_ready: bool = False
    awaiting_resume: bool = False
    awaiting_turn: bool = False
    step: int = 0


@dataclass(frozen=True)
class CurrentSessionReview:
    """One owner-authorized checkpoint projection for a selected review."""

    interrupts: tuple[InterruptOpened, ...]
    primary_document_id: str | None
    primary_document_readiness: DocumentReadinessState | None


class AgentSaulService:
    """Drive one turn at a time under the authenticated thread context."""

    def __init__(
        self,
        graph: CompiledStateGraph[Any],
        redis: Redis,
        context: SaulThreadContext,
        sink: RunSink,
        *,
        transcript_repository_factory: TranscriptRepositoryFactory,
        transcript_cancellation_uow_factory: TranscriptCancellationUnitOfWorkFactory,
        document_source: DocumentContentSource,
        live_authorization_reader: LiveAuthorizationReader,
        cancel_on_abort: bool = False,
    ) -> None:
        self._graph = graph
        self._redis = redis
        self._context = context
        self._correlation_id = context.correlation_id
        self._sink = sink
        self._transcript_repository_factory = transcript_repository_factory
        self._transcript_cancellation_uow_factory = transcript_cancellation_uow_factory
        self._document_source = document_source
        self._live_authorization_reader = live_authorization_reader
        self._cancel_on_abort = cancel_on_abort
        self._resume_accepted = False
        self._resume_refused = False
        self._run_started = False
        self._terminal_logged = False
        self._log = logger.bind(correlation_id=context.correlation_id)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    @staticmethod
    def create_session(
        *, websocket_url: str, thread_id: str
    ) -> AgentSaulResult[CreateSessionResult]:
        """Create the HTTP pre-flight response before entering the WS boundary."""
        return Success(CreateSessionResult(thread_id=thread_id, ws_url=websocket_url))

    @staticmethod
    async def create_session_for_document(
        *,
        websocket_url: str,
        thread_id: str,
        doc_id: str,
        user_id: str,
        document_source: DocumentContentSource,
        tenant_id: str | None = None,
        allowed_doc_ids: list[str] | None = None,
    ) -> AgentSaulResult[CreateSessionResult]:
        """HTTP pre-flight with document existence + ownership validation.

        The gateway read style keeps shape-only doc_id checks at WS admission;
        this endpoint closes the hole where a nonexistent or foreign doc_id
        sailed through to a turn that fails at ingestion. A rejected doc is a
        typed failure on the Result, never a raise.
        """
        requested_ids = list(dict.fromkeys(allowed_doc_ids or [doc_id]))
        if doc_id not in requested_ids:
            requested_ids.insert(0, doc_id)
        for requested_doc_id in requested_ids:
            kwargs: dict[str, str] = {"user_id": user_id, "doc_id": requested_doc_id}
            if tenant_id is not None:
                kwargs["tenant_id"] = tenant_id
            preflight = await document_source.ensure_document(**kwargs)
            if isinstance(preflight, Failure):
                failure = preflight.failure()
                error = _document_preflight_error(failure, user_id=user_id, doc_id=requested_doc_id)
                log_expected_failure(error, operation="create_session_document_preflight")
                return Failure(error)
            readiness = await _source_readiness(
                document_source,
                user_id=user_id,
                doc_id=requested_doc_id,
                tenant_id=tenant_id,
            )
            if isinstance(readiness, Failure):
                failure = readiness.failure()
                error = _document_preflight_error(failure, user_id=user_id, doc_id=requested_doc_id)
                log_expected_failure(error, operation="create_session_readiness_preflight")
                return Failure(error)
            readiness_error = _document_readiness_error(
                readiness.unwrap(), user_id=user_id, doc_id=requested_doc_id
            )
            if readiness_error is not None:
                log_expected_failure(
                    readiness_error, operation="create_session_readiness_preflight"
                )
                return Failure(readiness_error)
        return AgentSaulService.create_session(websocket_url=websocket_url, thread_id=thread_id)

    async def prepare_run(self, command: StartSessionCommand) -> AgentSaulResult[StatePatch]:
        """Read authorized initial state without acquiring a lease or running a graph."""
        configuration = self._build_config(self._context.thread_id)
        try:
            snapshot = await self._graph.aget_state(configuration)
        except (PostgresError, RedisError, OSError) as exc:
            exc.add_note(f"thread_id={self._context.thread_id}, operation=prepare_run")
            self._log.bind(error_type=type(exc).__name__).warning("saul_run_preflight_unavailable")
            return Failure(AgentSaulInfrastructureError(message="Run state is unavailable"))
        saved = snapshot.values
        if saved:
            saved_scope = saved.get("allowed_doc_ids") or [saved.get("doc_id")]
            authorized = self._context.allowed_doc_ids
            owner = saved.get("user_id")
            if (
                owner != self._context.user_id
                or saved.get("tenant_id") != self._context.tenant_id
                or not all(doc is None or doc in authorized for doc in saved_scope)
            ):
                return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))
        if not set(command.allowed_doc_ids).issubset(self._context.allowed_doc_ids):
            return Failure(AgentSaulValidationError(message="Run document scope is unauthorized"))
        scope_error = await self._document_scope_readiness_error(
            config=configuration, user_id=self._context.user_id, doc_ids=command.allowed_doc_ids
        )
        if scope_error is not None:
            return Failure(scope_error)
        return Success(project_state(saved))

    async def prepare_resume(self) -> AgentSaulResult[StatePatch]:
        """Read the owner-scoped checkpoint snapshot before opening an SSE resume."""
        result = await self._authorized_resume_snapshot()
        return result.map(lambda snapshot: project_state(snapshot.values))

    async def _authorized_resume_snapshot(self) -> AgentSaulResult[StateSnapshot]:
        """Load one checkpoint and authorize its persisted scope against current grants."""
        configuration = self._build_config(self._context.thread_id)
        try:
            snapshot = await self._graph.aget_state(configuration)
        except (PostgresError, RedisError, OSError) as exc:
            exc.add_note(f"thread_id={self._context.thread_id}, operation=prepare_resume")
            self._log.bind(error_type=type(exc).__name__).warning(
                "saul_resume_preflight_unavailable"
            )
            return Failure(AgentSaulInfrastructureError(message="Run state is unavailable"))
        saved = snapshot.values if isinstance(snapshot.values, dict) else {}
        saved_scope = saved.get("allowed_doc_ids") or [saved.get("doc_id")]
        if saved and (
            saved.get("user_id") != self._context.user_id
            or saved.get("tenant_id") != self._context.tenant_id
            or not all(doc is None or doc in self._context.allowed_doc_ids for doc in saved_scope)
        ):
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))
        doc_ids = [doc for doc in saved_scope if isinstance(doc, str)]
        if not doc_ids:
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))
        scope_error = await self._document_scope_readiness_error(
            config=configuration, user_id=self._context.user_id, doc_ids=doc_ids
        )
        if scope_error is not None:
            return Failure(scope_error)
        return Success(snapshot)

    async def read_current_interrupts(self) -> AgentSaulResult[tuple[InterruptOpened, ...]]:
        """Project only current, authorized interrupt decisions for this thread."""
        result = await self._authorized_resume_snapshot()
        if isinstance(result, Failure):
            return Failure(result.failure())
        snapshot = result.unwrap()
        opened_at = _coerce_ts(snapshot.created_at)
        if opened_at is None or (datetime.now(tz=UTC) - opened_at) > PAUSE_WINDOW:
            return Success(())
        try:
            hydrate_state(dict(snapshot.values))
        except StateSchemaVersionError:
            return Failure(AgentSaulValidationError(message="Saved interrupt is unavailable"))
        projected: list[InterruptOpened] = []
        for index, interrupt in enumerate(self._interrupts_of(snapshot)):
            value = (
                interrupt.get("value", interrupt)
                if isinstance(interrupt, Mapping)
                else getattr(interrupt, "value", None)
            )
            if not isinstance(value, Mapping):
                return Failure(AgentSaulValidationError(message="Saved interrupt is unavailable"))
            projected_interrupt = _project_interrupt(
                self._context.thread_id, snapshot, interrupt, index, dict(value)
            )
            if projected_interrupt is None:
                return Failure(AgentSaulValidationError(message="Saved interrupt is unavailable"))
            projected.append(projected_interrupt)
        return Success(tuple(projected))

    async def read_current_session_review(self) -> AgentSaulResult[CurrentSessionReview]:
        """Read the selected session's current prompts and persisted primary doc.

        The primary id is exposed only when it is present in the checkpoint,
        inside the checkpoint's saved scope, still in the caller's live grants,
        and confirmed by the document source. Readiness is a separate live read;
        failure to read readiness leaves that fact unavailable without hiding
        the independently authorized document identity.
        """
        configuration = self._build_config(self._context.thread_id)
        try:
            snapshot = await self._graph.aget_state(configuration)
        except (PostgresError, RedisError, OSError) as exc:
            exc.add_note(
                f"thread_id={self._context.thread_id}, operation=read_current_session_review"
            )
            self._log.bind(error_type=type(exc).__name__).warning("saul_session_review_read_failed")
            return Failure(AgentSaulInfrastructureError(message="Run state is unavailable"))

        values = snapshot.values if isinstance(snapshot.values, Mapping) else {}
        if not _checkpoint_owned_by(values, self._context):
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))
        saved_scope = _checkpoint_document_scope(values)
        if not saved_scope or any(doc not in self._context.allowed_doc_ids for doc in saved_scope):
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))

        primary_document_id, readiness_status = await self._read_primary_document(
            values, saved_scope, configuration
        )
        interrupts_result = _project_current_interrupts(snapshot, self._context.thread_id, values)
        if isinstance(interrupts_result, Failure):
            return Failure(interrupts_result.failure())

        return Success(
            CurrentSessionReview(
                interrupts=interrupts_result.unwrap(),
                primary_document_id=primary_document_id,
                primary_document_readiness=readiness_status,
            )
        )

    async def read_final_report(  # noqa: PLR0914 — keep authorization and provenance checks explicit
        self,
    ) -> AgentSaulResult[FinalReportRead]:
        """Read the exact persisted report snapshot and independent review audit fact."""
        repository = self._transcript_repository_factory()
        meta_result = await repository.get_session_meta_for_tenant(
            session_id=self._context.thread_id,
            user_id=self._context.user_id,
            tenant_id=self._context.tenant_id,
        )
        if isinstance(meta_result, Failure):
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))
        meta = meta_result.unwrap()
        if not meta.document_scope or any(
            document_id not in self._context.allowed_doc_ids for document_id in meta.document_scope
        ):
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))

        review_result = await repository.get_findings_review_fact(
            session_id=self._context.thread_id,
            user_id=self._context.user_id,
            tenant_id=self._context.tenant_id,
        )
        if isinstance(review_result, Failure):
            return Failure(AgentSaulInfrastructureError(message="Review status is unavailable"))
        review_fact = review_result.unwrap()
        findings_reviewed = FindingsReviewRead(
            status=review_fact.status,
            reviewed_at=(review_fact.reviewed_at.isoformat() if review_fact.reviewed_at else None),
        )

        configuration = self._build_config(self._context.thread_id)
        try:
            snapshot = await self._graph.aget_state(configuration)
        except (PostgresError, RedisError, OSError) as exc:
            exc.add_note(f"thread_id={self._context.thread_id}, operation=read_final_report")
            self._log.bind(error_type=type(exc).__name__).warning(
                "saul_final_report_checkpoint_unavailable"
            )
            return Failure(AgentSaulInfrastructureError(message="Report is unavailable"))

        values = snapshot.values if isinstance(snapshot.values, Mapping) else {}
        if not values:
            return Success(
                FinalReportRead(
                    status="unavailable",
                    findings_reviewed=findings_reviewed,
                    report_finalized="unavailable",
                    report_version=None,
                    report=None,
                )
            )
        saved_scope = _checkpoint_document_scope(values)
        if (
            not _checkpoint_owned_by(values, self._context)
            or not saved_scope
            or any(
                document_id not in meta.document_scope
                or document_id not in self._context.allowed_doc_ids
                for document_id in saved_scope
            )
        ):
            return Failure(AgentSaulRunThreadNotFoundError(message="Run thread was not found"))

        raw_report = values.get("final_report")
        if raw_report is None:
            return Success(
                FinalReportRead(
                    status="absent",
                    findings_reviewed=findings_reviewed,
                    report_finalized="unavailable",
                    report_version=None,
                    report=None,
                )
            )
        try:
            report = (
                raw_report
                if isinstance(raw_report, FinalReport)
                else FinalReport.model_validate(raw_report)
            )
        except (TypeError, ValueError):
            return Success(
                FinalReportRead(
                    status="unavailable",
                    findings_reviewed=findings_reviewed,
                    report_finalized="unavailable",
                    report_version=None,
                    report=None,
                )
            )

        checkpoint_id = _snapshot_checkpoint_id(snapshot)
        evidence_ids = {
            evidence.evidence_id
            for finding in (*report.risk_findings, *report.compliance_findings)
            for evidence in finding.evidence_refs
        }
        finalized = (
            report.finalization_provenance == "agent_saul_finalization_v1"
            and report.finalization_id is not None
            and bool(checkpoint_id)
            and report.document_id in meta.document_scope
            and report.document_id in self._context.allowed_doc_ids
            and all(
                evidence.document_id in meta.document_scope
                and evidence.document_id in self._context.allowed_doc_ids
                for finding in (*report.risk_findings, *report.compliance_findings)
                for evidence in finding.evidence_refs
            )
            and all(
                citation.evidence_id is None or citation.evidence_id in evidence_ids
                for citation in (
                    *report.citations,
                    *(item for finding in report.risk_findings for item in finding.citations),
                    *(item for finding in report.compliance_findings for item in finding.citations),
                )
            )
        )
        if not finalized:
            return Success(
                FinalReportRead(
                    status="unavailable",
                    findings_reviewed=findings_reviewed,
                    report_finalized="unavailable",
                    report_version=None,
                    report=None,
                )
            )
        report_version = sha256(
            f"{self._context.thread_id}:{report.finalization_id}".encode()
        ).hexdigest()[:24]
        return Success(
            FinalReportRead(
                status="available",
                findings_reviewed=findings_reviewed,
                report_finalized="verified",
                report_version=report_version,
                report=_bounded_report_projection(report),
            )
        )

    async def _read_primary_document(
        self,
        values: Mapping[str, Any],
        saved_scope: tuple[str, ...],
        configuration: RunnableConfig,
    ) -> tuple[str | None, DocumentReadinessState | None]:
        candidate = values.get("primary_doc_id")
        if (
            not isinstance(candidate, str)
            or not candidate
            or len(candidate) > 100
            or candidate not in saved_scope
        ):
            return None, None
        source = document_content_source_from_config(configuration)
        if source is None:
            return None, None
        presence_kwargs: dict[str, str] = {
            "user_id": self._context.user_id,
            "doc_id": candidate,
        }
        if self._context.tenant_id:
            presence_kwargs["tenant_id"] = self._context.tenant_id
        presence = await source.ensure_document(**presence_kwargs)
        if isinstance(presence, Failure):
            return None, None
        readiness = await _source_readiness(
            source,
            user_id=self._context.user_id,
            doc_id=candidate,
            tenant_id=self._context.tenant_id or None,
        )
        readiness_status = readiness.unwrap().status if isinstance(readiness, Success) else None
        return candidate, readiness_status

    @trace_layer("service")
    async def start_run(
        self, command: StartSessionCommand, *, active: ActiveRun | None = None
    ) -> bool:
        """Start a turn and report whether it is awaiting a resume command."""
        started = time.perf_counter()
        try:
            result = await self._run_phase(command, active=active)
        except Exception as exc:
            record_run_duration(time.perf_counter() - started, phase="start", outcome="failed")
            self._log_terminal_error(exc)
            raise
        record_run_duration(
            time.perf_counter() - started,
            phase="start",
            outcome="paused" if result else "stopped",
        )
        return result

    @trace_layer("service")
    async def resume_run(self, command: ResumeCommand, *, active: ActiveRun | None = None) -> bool:
        """Resume a live or persisted pause and report whether it pauses again."""
        started = time.perf_counter()
        self._resume_accepted = False
        self._resume_refused = False
        try:
            result = await self._run_phase(command, active=active)
        except Exception as exc:
            record_run_duration(time.perf_counter() - started, phase="resume", outcome="failed")
            self._log_terminal_error(exc)
            raise
        if not self._resume_accepted and not self._resume_refused:
            record_resume_refusal("other")
        record_run_duration(
            time.perf_counter() - started,
            phase="resume",
            outcome="paused" if result else "stopped",
        )
        return result

    @contextlib.asynccontextmanager
    async def run_scope(self) -> AsyncGenerator[ActiveRun | None, None]:
        """Keep the thread lease through an interactive client's reply wait.

        A single-phase caller can omit the scope to release its lease as soon
        as the phase stops or pauses. An interactive adapter can share one
        scope across phases to preserve the legacy connection lifetime.
        """
        thread_id = self._context.thread_id
        config = self._build_config(thread_id)
        lock = ThreadLock(self._redis, thread_id)
        recorder = TurnRecorder(
            repo=self._transcript_repository_factory(),
            graph=self._graph,
            config=config,
            thread_id=thread_id,
            user_id=self._context.user_id,
            tenant_id=self._context.tenant_id,
            document_scope=self._context.allowed_doc_ids,
            redis=self._redis,
            lock=lock,
            timeout_ms=get_settings().SAUL_PROJECTION_TIMEOUT_MS,
        )
        config["callbacks"] = [recorder.usage_handler]

        if not await lock.acquire():
            await self._refuse_thread(thread_id)
            yield None
            return

        active = ActiveRun(lock=lock, config=config, recorder=recorder)
        try:
            yield active
        finally:
            current_task = asyncio.current_task()
            cleanup_cancelled = (
                current_task is not None and current_task.cancelling()
            ) or isinstance(sys.exception(), RunConsumerOverflowError)

            async def cleanup() -> None:
                """Finish transcript cleanup outside the cancelled producer task."""
                try:
                    # A refused foreign checkpoint cannot become a discovery row
                    # through cleanup. Abort projection is enabled after bootstrap.
                    if active.transcript_ready:
                        await recorder.on_abort()
                        if getattr(self, "_cancel_on_abort", False) and cleanup_cancelled:
                            # Keep the lease until this short status transaction completes so a new
                            # phase cannot overtake the durable cancellation fact.
                            async with self._transcript_cancellation_uow_factory() as unit_of_work:
                                cancelled = await recorder.mark_cancelled(unit_of_work)
                            if unit_of_work.commit_failure is not None:
                                cancelled = Failure(unit_of_work.commit_failure)
                            if isinstance(cancelled, Failure):
                                self._log.bind(thread_id=thread_id).warning(
                                    "saul_cancelled_status_persist_failed"
                                )
                            else:
                                self._log.bind(
                                    thread_id=thread_id,
                                    tenant_id=self._context.tenant_id,
                                    correlation_id=self._correlation_id,
                                ).info("saul_agui_run_cancelled")
                except Exception as exc:  # noqa: BLE001 — cleanup must not mask session error
                    exc.add_note(f"thread_id={thread_id}, operation=t3_abort")
                    self._log.bind(
                        thread_id=thread_id,
                        error=str(exc),
                        error_notes=list(getattr(exc, "__notes__", ())),
                    ).warning("saul_t3_abort_failed")
                finally:
                    await lock.release()

            try:
                cleanup_task = asyncio.create_task(cleanup(), name=f"saul-cleanup-{thread_id}")
                if cleanup_cancelled:
                    await asyncio.shield(cleanup_task)
                else:
                    await cleanup_task
            except asyncio.CancelledError:
                # The child owns the transaction and lease. Let it finish even
                # when a second disconnect cancellation reaches this task.
                await asyncio.shield(cleanup_task)
                raise

    async def _run_phase(
        self, command: StartSessionCommand | ResumeCommand, *, active: ActiveRun | None
    ) -> bool:
        thread_id = self._context.thread_id
        if (
            isinstance(command, ResumeCommand) or command.thread_id
        ) and command.thread_id != thread_id:
            await self._send_error(
                node=None,
                code="THREAD_ID_MISMATCH",
                message="Command thread_id does not match active session",
                retryable=False,
            )
            return False
        if active is not None:
            return await self._drive_phase(command, active)
        async with self.run_scope() as opened:
            return opened is not None and await self._drive_phase(command, opened)

    async def _drive_phase(
        self, command: StartSessionCommand | ResumeCommand, active: ActiveRun
    ) -> bool:
        thread_id = self._context.thread_id
        if not active.transcript_ready:
            current_input = await self._prepare_first_phase(command, active)
        elif active.awaiting_resume and isinstance(command, ResumeCommand):
            active.awaiting_resume = False
            current_input = await self._apply_resume(
                command,
                thread_id=thread_id,
                recorder=active.recorder,
                config=active.config,
            )
        elif active.awaiting_turn and isinstance(command, StartSessionCommand):
            # A completed turn leaves the connection's lease and recorder
            # alive. Feed only the new turn delta into LangGraph; its message
            # reducer preserves the conversation while the initial-state
            # channels reset the workflow for the new question.
            active.awaiting_turn = False
            active.step = 0
            current_input = await self._start_input(
                command,
                config=active.config,
                thread_id=thread_id,
                user_id=self._context.user_id,
            )
            if current_input is None:
                # Keep the socket usable when a subsequent turn is rejected by
                # a transient document/readiness check.
                active.awaiting_turn = True
        else:
            return False
        if current_input is None:
            return False
        if isinstance(command, ResumeCommand) and isinstance(current_input, Command):
            self._resume_accepted = True
            self._log.bind(
                thread_id=thread_id,
                tenant_id=self._context.tenant_id,
                correlation_id=self._correlation_id,
                action=command.action,
            ).info("saul_agui_run_resumed")
        if isinstance(command, StartSessionCommand):
            self._run_started = True
            self._terminal_logged = False
            self._log.bind(
                thread_id=thread_id,
                tenant_id=self._context.tenant_id,
                correlation_id=self._correlation_id,
            ).info("saul_agui_run_started")
        if await self._stream_round_guarded(
            lock=active.lock,
            config=active.config,
            current_input=current_input,
            step=active.step,
            thread_id=thread_id,
        ):
            return False

        snapshot = await self._assess_round(
            recorder=active.recorder, thread_id=thread_id, config=active.config
        )
        if snapshot is None:
            # ``_assess_round`` has emitted either a successful terminal event
            # or a typed terminal error. Keep this connection available for a
            # follow-up user turn; the caller decides whether to wait for it.
            active.awaiting_turn = True
            return False
        if isinstance(snapshot.metadata, dict):
            active.step = int(snapshot.metadata.get("step", active.step))
        active.awaiting_resume = await self._emit_hitl_prompt(
            thread_id,
            self._interrupts_of(snapshot)[0].value,
            active.recorder,
            snapshot,
            config=active.config,
        )
        active.awaiting_turn = not active.awaiting_resume
        return active.awaiting_resume

    async def _prepare_first_phase(
        self, command: StartSessionCommand | ResumeCommand, active: ActiveRun
    ) -> dict[str, Any] | Command[Any] | None:
        thread_id = self._context.thread_id
        user_id = self._context.user_id
        if not await self._gate_and_reconcile(
            recorder=active.recorder,
            config=active.config,
            thread_id=thread_id,
            user_id=user_id,
            first_resume=command if isinstance(command, ResumeCommand) else None,
        ):
            return None
        bootstrap = await active.recorder.bootstrap_session()
        if isinstance(bootstrap, Failure):
            error = bootstrap.failure()
            await self._send_error(
                node=None,
                code="SESSION_BOOT_FAILED",
                message="Transcript could not be initialised; run refused",
                retryable=True,
            )
            self._log.bind(
                thread_id=thread_id,
                error_code=str(error.code),
                error_operation=getattr(error, "operation", None),
            ).warning("saul_t0_refused_run")
            return None
        active.transcript_ready = True
        if isinstance(command, ResumeCommand):
            return await self._resume_after_reconnect(
                command, recorder=active.recorder, config=active.config, thread_id=thread_id
            )
        return await self._start_input(
            command, config=active.config, thread_id=thread_id, user_id=user_id
        )

    @staticmethod
    def _interrupts_of(snapshot: StateSnapshot) -> list[Any]:
        """Pending interrupts across tasks (P5a over task objects)."""
        interrupts: list[Any] = []
        for task in snapshot.tasks or ():
            raw = (
                task.get("interrupts", ())
                if isinstance(task, Mapping)
                else getattr(task, "interrupts", ())
            )
            if isinstance(raw, list | tuple):
                interrupts.extend(raw)
        return interrupts

    async def _stream_round_guarded(
        self,
        *,
        lock: Any,
        config: RunnableConfig,
        current_input: Any,
        step: int,
        thread_id: str,
    ) -> bool:
        """One stream round under the lease, True when the run must stop.

        The round runs as a task racing ``lock.lease_lost`` so a lost fence
        stops an ACTIVE graph execution, not just the gaps between rounds
        (§5.5): once the fence is gone a successor may resume this thread
        and produce checkpoints this run would trample. A round that dies
        normally propagates its exception (§9) — never masked as success.
        """
        stream_task = asyncio.create_task(
            self._stream_round(config=config, current_input=current_input, step=step),
            name=f"saul-stream-round-{thread_id}",
        )
        lost = asyncio.create_task(lock.lease_lost.wait())
        try:
            await asyncio.wait({stream_task, lost}, return_when=asyncio.FIRST_COMPLETED)
            # The EVENT is the loss signal — the waiter task's done-ness is
            # not: the cleanup below cancels (and so completes) it even when
            # the stream just finished under a healthy lease.
            if lock.lease_lost.is_set() or not lock.is_alive():
                if not stream_task.done():
                    # Stop an ACTIVE graph execution BEFORE the frame goes
                    # out: once the fence is gone a successor may resume this
                    # thread and produce checkpoints this run would trample.
                    stream_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stream_task
                else:
                    _ = stream_task.result()  # surface a failed round (§9)
                await self._send_error(
                    node=None,
                    code="LOCK_LOST",
                    message="Thread exclusion was lost; this run must stop",
                    retryable=False,
                )
                self._log.bind(thread_id=thread_id).warning("saul_lock_lost_aborting")
                return True
            # Stream finished while the lease held: surface its failure (§9)
            # — never mask a graph error as a successful round.
            stream_task.result()
            return False
        finally:
            # Cleanup on EVERY exit path — including the guard itself being
            # cancelled (client disconnect): the run scope's cleanup releases
            # the lock, and a still-running stream would then write
            # checkpoints on a thread whose fence is gone.
            for task in (lost, stream_task):
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _stream_round(
        self,
        *,
        config: RunnableConfig,
        current_input: Any,
        step: int,
    ) -> None:
        """Stream one graph round's events as application events."""
        async for event in self._graph.astream_events(
            current_input,
            config=config,
            version="v2",
        ):
            mapped = project(event, step)
            if mapped is not None:
                await self._sink.emit(mapped)
                if (
                    isinstance(mapped, StepFinished)
                    and (patch := project_step_state(event)) is not None
                ):
                    await self._sink.emit(patch)

    async def _hydrate_or_refuse(
        self,
        config: RunnableConfig,
        initial_input: dict[str, Any],
        thread_id: str,
    ) -> dict[str, Any] | None:
        """Schema-gate the thread before anything runs; None = refused.

        Persisted values may predate schema_version: hydrate a copy of them
        to version-check, refusing incompatible shapes with a typed frame —
        never by resuming unmigrated state (§9). Hydration is VALIDATION
        here, not run input: the graph starts from ``initial_input`` only.
        An empty delta with an empty checkpoint (nothing to gate) returns
        ``{}``.
        """
        persisted = await self._graph.aget_state(config)
        if persisted.values:
            # §9 gate only: persisted values ride along inside the checkpoint,
            # so hydration here exists to REFUSE incompatible shapes, not to
            # feed the run. The graph gets only this turn's delta — replaying
            # the full hydrated state would also clobber the pending-turn
            # channels (plan, current_step, …) the checkpoint legitimately
            # holds for a paused-then-resumed thread (§6).
            try:
                _ = hydrate_state(dict(persisted.values))
            except StateSchemaVersionError as exc:
                exc.add_note(f"thread_id={thread_id}")
                self._log.bind(thread_id=thread_id, error=str(exc)).warning(
                    "saul_session_state_schema_refused"
                )
                await self._send_error(
                    node=None,
                    code="STATE_SCHEMA_INCOMPATIBLE",
                    message=(
                        "Saved session state is incompatible with this runtime; start a new session"
                    ),
                    retryable=False,
                )
                return None
        if not initial_input:
            return {}  # empty delta + empty checkpoint: nothing to gate
        try:
            return hydrate_state(dict(initial_input))
        except StateSchemaVersionError as exc:
            exc.add_note(f"thread_id={thread_id}")
            self._log.bind(thread_id=thread_id, error=str(exc)).warning(
                "saul_session_state_schema_refused"
            )
            await self._send_error(
                node=None,
                code="STATE_SCHEMA_INCOMPATIBLE",
                message="Saved session state is incompatible with this runtime; start a new session",
                retryable=False,
            )
            return None

    async def _resume_after_reconnect(
        self,
        first_resume: ResumeCommand,
        *,
        recorder: TurnRecorder,
        config: RunnableConfig,
        thread_id: str,
    ) -> Command[Any] | None:
        """§6 reconnect-resume: hydrate gate, re-emit the saved HITL frame,
        then treat the client's first-frame resume as its reply.

        Doc §6 248: connect, hydrate gate, identity check, reconcile, expiry
        (all done in the gate), re-emit the HITL frame re-derived from
        ``state.tasks`` — the reconnect client's ``resume`` frame IS the reply
        to that re-emitted prompt. Returns the ``Command(resume=...)`` for the
        loop, or ``None`` when the reconnect was refused.
        """
        snapshot = await self._graph.aget_state(config)
        interrupts = self._interrupts_of(snapshot)
        if not interrupts:
            await self._send_error(
                node=None,
                code="NOT_PAUSED",
                message="Thread has no pending interrupt to resume",
                retryable=False,
            )
            return None
        # hydrate_state gate (§6 248): refuse incompatible persisted state
        # before any resume payload is applied.
        hydrated = await self._hydrate_or_refuse(config, {}, thread_id)
        if hydrated is None:
            return None
        first_interrupt = interrupts[0]
        first_value = (
            first_interrupt.get("value", first_interrupt)
            if isinstance(first_interrupt, Mapping)
            else getattr(first_interrupt, "value", None)
        )
        if not isinstance(first_value, Mapping):
            await self._send_error(
                node=None,
                code="INVALID_INTERRUPT",
                message="Saved interrupt payload is malformed",
                retryable=False,
            )
            return None
        if not first_resume.interrupt_answers:
            await self._emit_hitl_prompt(
                thread_id,
                {str(key): value for key, value in first_value.items()},
                recorder,
                snapshot,
                config=config,
                log_transition=False,
            )
        return await self._apply_resume(
            first_resume, thread_id=thread_id, recorder=recorder, config=config
        )

    async def _start_input(
        self,
        start: StartSessionCommand,
        *,
        config: RunnableConfig,
        thread_id: str,
        user_id: str,
    ) -> dict[str, Any] | None:
        """Validate document scope and hydrate a new turn's input."""
        scope_error = await self._validate_document_scope(start, config, user_id)
        if scope_error is not None:
            readiness_code = (
                "DOCUMENT_INGESTION_FAILED"
                if scope_error.startswith("Document ingestion failed")
                else "DOCUMENT_NOT_READY"
                if scope_error.startswith("Document ingestion is not complete")
                else "DOCUMENT_READINESS_UNAVAILABLE"
                if scope_error.startswith("Document ingestion status is unavailable")
                else "DOCUMENT_SCOPE_INVALID"
            )
            await self._send_error(
                node="gateway",
                code=readiness_code,
                message=scope_error,
                retryable=readiness_code
                in {"DOCUMENT_NOT_READY", "DOCUMENT_READINESS_UNAVAILABLE"},
            )
            return None
        return await self._hydrate_or_refuse(
            config,
            self._build_initial_state(start, thread_id, user_id),
            thread_id,
        )

    async def _validate_document_scope(
        self, start: StartSessionCommand, config: RunnableConfig, user_id: str
    ) -> str | None:
        """Prove every requested document belongs to the live tenant.

        The browser may select IDs, but it cannot widen the tenant boundary.
        A single-document legacy client follows the same check as a new
        multi-document client.
        """
        source = document_content_source_from_config(config)
        if source is None:
            return "Document content source is unavailable"
        authorized_doc_ids = set(self._context.allowed_doc_ids)
        for doc_id in start.allowed_doc_ids:
            if doc_id not in authorized_doc_ids:
                return "One or more selected documents are outside the authorized corpus"
            kwargs: dict[str, str] = {"user_id": user_id, "doc_id": doc_id}
            if self._context.tenant_id:
                kwargs["tenant_id"] = self._context.tenant_id
            result = await source.ensure_document(**kwargs)
            if isinstance(result, Failure):
                return "One or more selected documents are unavailable"
            readiness = await _source_readiness(
                source,
                user_id=user_id,
                doc_id=doc_id,
                tenant_id=self._context.tenant_id or None,
            )
            if isinstance(readiness, Failure):
                return "Document ingestion status is unavailable"
            current = readiness.unwrap()
            if current.status == "failed":
                return f"Document ingestion failed for {doc_id}" + (
                    f": {current.error_message}" if current.error_message else ""
                )
            if (
                current.status == "completed_with_warnings"
                and not get_settings().DOCUMENTS_PHASE3_INGESTION_ENABLED
            ):
                return "Warning-bearing ingestion is held while Phase 3 is disabled"
            if current.status not in {"completed", "completed_with_warnings"}:
                warning_suffix = (
                    f" ({current.warning_count} warnings)" if current.warning_count else ""
                )
                return f"Document ingestion is not complete for {doc_id}{warning_suffix}"
        return None

    async def _document_scope_readiness_error(
        self,
        *,
        config: RunnableConfig,
        user_id: str,
        doc_ids: list[str],
    ) -> AgentSaulError | None:
        """Re-check ownership and terminal ingestion state for a saved scope."""
        source = document_content_source_from_config(config)
        if source is None:
            return AgentSaulInfrastructureError(
                message="Document content source is unavailable",
                details={"thread_id": self._context.thread_id},
                source="document_content_source",
            )
        for doc_id in doc_ids:
            kwargs: dict[str, str] = {"user_id": user_id, "doc_id": doc_id}
            if self._context.tenant_id:
                kwargs["tenant_id"] = self._context.tenant_id
            presence = await source.ensure_document(**kwargs)
            if isinstance(presence, Failure):
                return _document_preflight_error(presence.failure(), user_id=user_id, doc_id=doc_id)
            readiness = await _source_readiness(
                source,
                user_id=user_id,
                doc_id=doc_id,
                tenant_id=self._context.tenant_id or None,
            )
            if isinstance(readiness, Failure):
                return _document_preflight_error(
                    readiness.failure(), user_id=user_id, doc_id=doc_id
                )
            error = _document_readiness_error(readiness.unwrap(), user_id=user_id, doc_id=doc_id)
            if error is not None:
                return error
        return None

    async def _assess_round(
        self,
        *,
        recorder: TurnRecorder,
        thread_id: str,
        config: RunnableConfig,
    ) -> StateSnapshot | None:
        """Return the interrupted checkpoint or emit the terminal outcome."""
        state_snapshot = await self._graph.aget_state(config)

        # Graph has no pending nodes → pipeline completed
        if not state_snapshot.next:
            final_state = state_snapshot.values
            final_report = final_state.get("final_report")
            if final_report is None:
                graph_errors = final_state.get("errors") or []
                terminal_error = next(
                    (
                        item
                        for item in reversed(graph_errors)
                        if (isinstance(item, Mapping) and item.get("node") and item.get("code"))
                        or (getattr(item, "node", None) and getattr(item, "code", None))
                    ),
                    None,
                )
                if isinstance(terminal_error, Mapping):
                    error_node = str(terminal_error.get("node") or "finalization")
                    error_code = str(terminal_error.get("code") or "FINAL_REPORT_MISSING")
                    error_message = str(
                        terminal_error.get("message")
                        or "The run reached its terminal state without a final report"
                    )
                    error_retryable = bool(terminal_error.get("retryable", False))
                elif terminal_error is not None:
                    error_node = str(getattr(terminal_error, "node", None) or "finalization")
                    error_code = str(
                        getattr(terminal_error, "code", None) or "FINAL_REPORT_MISSING"
                    )
                    error_message = str(
                        getattr(terminal_error, "message", None)
                        or "The run reached its terminal state without a final report"
                    )
                    error_retryable = bool(getattr(terminal_error, "retryable", False))
                else:
                    error_node = "finalization"
                    error_code = "FINAL_REPORT_MISSING"
                    error_message = "The run reached its terminal state without a final report"
                    error_retryable = False
                await self._send_error(
                    node=error_node,
                    code=error_code,
                    message=error_message,
                    retryable=error_retryable,
                )
                # The graph reached END, but this is not a successful terminal
                # state. Project the same snapshot the transcript projector
                # sees so the non-retryable wire error and persisted status
                # agree on failure.
                await recorder.on_end()
                return None
            summary = final_report.summary if final_report else None
            review = final_state.get("human_review")
            await self._sink.emit(
                RunTerminal(
                    thread_id=thread_id,
                    summary=summary,
                    self_reviewed=bool(
                        final_report.self_reviewed
                        if final_report is not None
                        else final_state.get("self_reviewed", False)
                    ),
                    reviewer_id=(
                        final_report.reviewer_id
                        if final_report is not None
                        else getattr(review, "reviewer_id", None)
                    ),
                    reviewer_role=(
                        final_report.reviewer_role
                        if final_report is not None
                        else getattr(review, "reviewer_role", None)
                    ),
                )
            )
            # T2 runs AFTER the DoneFrame is on the wire (§5.2).
            await recorder.on_end()
            self._log.bind(
                thread_id=thread_id,
                tenant_id=self._context.tenant_id,
                correlation_id=self._correlation_id,
                outcome="success",
            ).info("saul_agui_run_terminal")
            self._terminal_logged = True
            return None

        pause = self._interrupts_of(state_snapshot)
        if not pause:
            # Graph paused without an interrupt — unexpected topology state
            self._log.error(
                "saul_graph_paused_no_interrupt",
                thread_id=thread_id,
                next_nodes=state_snapshot.next,
            )
            await self._send_error(
                node=None,
                code="UNEXPECTED_PAUSE",
                message="Graph paused without a pending interrupt",
                retryable=False,
            )
            return None
        return state_snapshot

    async def _gate_and_reconcile(  # noqa: PLR0912, PLR0914, PLR0915 — connect-time owner/status/HITL gate
        self,
        *,
        recorder: TurnRecorder,
        config: RunnableConfig,
        thread_id: str,
        user_id: str,
        first_resume: ResumeCommand | None = None,
    ) -> bool:
        """Connect-time discipline (doc §12.5 / §6): owner gate, reconcile, expiry.

        Reconcile projects whatever the checkpoint holds *before* anything new
        runs, so a crash mid-turn heals via the lineage keys, not replay. On a
        paused thread:

        - ``start`` frame within the 24 h window → refuse
          SESSION_PAUSED_AWAITING_RESUME (D2 — a resume claim, not a new turn).
        - ``start`` frame past the window → the turn is closed
          abandoned_expired by the reconcile projection above and the new
          start proceeds (close-and-proceed, D2).
        - ``resume`` frame with a valid claim and a paused interrupt within
          the window → proceed to the resume-reconnect path (§6).
        - ``resume`` frame past the window → SESSION_PAUSE_EXPIRED: the turn
          is already closed by the projector; nothing may resume (§8).
        - anything else on a paused thread → refused. The OWNER identity is
          gated for EVERY first frame above, start and resume alike (§9).
        """
        snapshot = await self._graph.aget_state(config)

        # Identity gate — EVERY first frame (§9): the state's owner is the
        # only user this thread may serve, before anything about its state
        # (paused or not) is revealed. Threads with no persisted owner yet
        # (clean checkpoint lineage) gate on acquisition alone.
        state_user = snapshot.values.get("user_id") if snapshot.values else None
        if thread_owner_violates(state_user, user_id):
            self._log.bind(thread_id=thread_id).warning("saul_first_frame_identity_refused")
            await self._send_error(
                node=None,
                code="THREAD_NOT_OWNED",
                message="This thread belongs to another user",
                retryable=False,
            )
            return False
        state_tenant = snapshot.values.get("tenant_id") if snapshot.values else None
        if state_tenant and self._context.tenant_id and state_tenant != self._context.tenant_id:
            await self._send_error(
                node=None,
                code="TENANT_SCOPE_MISMATCH",
                message="This thread belongs to another tenant",
                retryable=False,
            )
            return False

        raw_persisted_ids = snapshot.values.get("allowed_doc_ids") if snapshot.values else None
        persisted_ids = list(raw_persisted_ids) if isinstance(raw_persisted_ids, list) else []
        if not persisted_ids and snapshot.values:
            legacy_doc_id = snapshot.values.get("doc_id")
            if isinstance(legacy_doc_id, str) and legacy_doc_id:
                persisted_ids = [legacy_doc_id]
        if persisted_ids:
            source = document_content_source_from_config(config)
            if source is None:
                await self._send_error(
                    node="gateway",
                    code="DOCUMENT_SCOPE_INVALID",
                    message="Document content source is unavailable",
                    retryable=True,
                )
                return False
            for doc_id in persisted_ids:
                if str(doc_id) not in set(self._context.allowed_doc_ids):
                    await self._send_error(
                        node="gateway",
                        code="DOCUMENT_SCOPE_INVALID",
                        message="A saved document is no longer available to this tenant",
                        retryable=False,
                    )
                    return False
                kwargs: dict[str, str] = {"user_id": user_id, "doc_id": str(doc_id)}
                if self._context.tenant_id:
                    kwargs["tenant_id"] = self._context.tenant_id
                scope_result = await source.ensure_document(**kwargs)
                if isinstance(scope_result, Failure):
                    await self._send_error(
                        node="gateway",
                        code="DOCUMENT_SCOPE_INVALID",
                        message="A saved document is no longer available to this tenant",
                        retryable=False,
                    )
                    return False
                readiness = await _source_readiness(
                    source,
                    user_id=user_id,
                    doc_id=str(doc_id),
                    tenant_id=self._context.tenant_id or None,
                )
                if isinstance(readiness, Failure):
                    await self._send_error(
                        node="gateway",
                        code="DOCUMENT_READINESS_UNAVAILABLE",
                        message="Document ingestion status is unavailable; retry shortly",
                        retryable=True,
                    )
                    return False
                current = readiness.unwrap()
                if current.status not in {"completed", "completed_with_warnings"}:
                    code = (
                        "DOCUMENT_INGESTION_FAILED"
                        if current.status == "failed"
                        else "DOCUMENT_NOT_READY"
                    )
                    message = current.error_message or (
                        "Document ingestion is not complete; retry after ingestion finishes"
                    )
                    await self._send_error(
                        node="gateway",
                        code=code,
                        message=message,
                        retryable=current.status != "failed",
                    )
                    return False

        # Only an authenticated owner may let checkpoint evidence reach the
        # transcript repository. In particular, an orphan checkpoint owned by
        # another user must be refused before reconciliation can create its
        # discovery row under the connecting user's identity.
        await recorder.reconcile()
        if not _recorder_resume_alive(recorder):
            await self._send_lock_lost(thread_id)
            return False
        snapshot = await self._graph.aget_state(config)

        paused = self._interrupts_of(snapshot)
        if not paused:
            if first_resume is not None:
                await self._send_error(
                    node=None,
                    code="NOT_PAUSED",
                    message="Thread has no pending interrupt to resume",
                    retryable=False,
                )
                return False
            return True

        created_at = _coerce_ts(snapshot.created_at)
        past_window = created_at is not None and (datetime.now(tz=UTC) - created_at) > PAUSE_WINDOW

        if first_resume is None:
            if past_window:
                self._log.bind(thread_id=thread_id).info("saul_paused_turn_expired")
                return True  # turn_closed(abandoned_expired) already projected above
            self._log.bind(thread_id=thread_id).info("saul_thread_paused_refusing_new_start")
            await self._send_error(
                node=None,
                code="SESSION_PAUSED_AWAITING_RESUME",
                message="This thread is paused awaiting HITL resume; a resume connection may claim it",
                retryable=True,
            )
            return False

        # Resume-reconnect claim: the window decides next (§8) — the owner
        # identity already passed above (same gate as the start frame).
        if past_window:
            self._log.bind(thread_id=thread_id).info("saul_paused_turn_expired_resume_refused")
            await self._send_error(
                node=None,
                code="SESSION_PAUSE_EXPIRED",
                message="Paused turn exceeded its 24 h window and was closed",
                retryable=False,
            )
            return False
        # Inside the window: the normal loop resumes after re-derivation —
        # the schema gate and HITL re-emit live in _resume_after_reconnect.
        return True

    async def _refuse_thread(self, thread_id: str) -> None:
        """THREAD_BUSY for a second connection; retryable refusal on outage."""
        code = "THREAD_BUSY"
        message = "Another connection is active on this thread"
        try:
            await self._redis.ping()
        except RedisError:
            code = "TRANSCRIPT_UNAVAILABLE"
            message = "Persistence services are unavailable; retry shortly"
        self._log.bind(thread_id=thread_id, code=code).warning("saul_thread_refused")
        await self._send_error(node=None, code=code, message=message, retryable=True)

    async def _write_checkpoint_channels(
        self, *, config: RunnableConfig, values: dict[str, Any]
    ) -> bool:
        """Replace scalar channels in the current checkpoint without advancing it.

        ``CompiledStateGraph.aupdate_state`` applies a value as if a node ran, so
        it consumes the pending ``__interrupt__`` write and makes the thread
        unresumable. Budget bookkeeping must keep that write and its stable
        native id, so write the current checkpoint with only the requested
        channels replaced and restore its pending writes verbatim.
        """
        checkpointer = getattr(self._graph, "checkpointer", None)
        if checkpointer is None:
            return True
        saved = await checkpointer.aget_tuple(config)
        if saved is None:
            return True
        checkpoint = deepcopy(dict(saved.checkpoint))
        current_values = dict(checkpoint.get("channel_values") or {})
        current_values.update(values)
        checkpoint["channel_values"] = current_values
        versions = dict(checkpoint.get("channel_versions") or {})
        for channel in values:
            versions[channel] = checkpointer.get_next_version(versions.get(channel), None)
        checkpoint["channel_versions"] = versions
        await checkpointer.aput(saved.config, checkpoint, dict(saved.metadata or {}), versions)
        # Keep the checkpoint id stable: pending writes are keyed by that id
        # and remain attached across ``aput``.  Replaying ``pending_writes``
        # here is lossy because CheckpointTuple omits each write's original
        # index; separate one-write calls can overwrite writes from one task.
        return True

    async def _persist_budget_pause(
        self, *, config: RunnableConfig, state_snapshot: object, thread_id: str
    ) -> bool:
        """Persist the active wall-clock segment at the actual interrupt boundary."""
        values = getattr(state_snapshot, "values", None)
        raw = values.get("budget_ledger") if isinstance(values, dict) else None
        if raw is None:
            return True
        try:
            ledger = raw if isinstance(raw, BudgetLedger) else BudgetLedger.model_validate(raw)
            paused = ledger.pause()
            if paused == ledger:
                return True
            return await self._write_checkpoint_channels(
                config=config, values={"budget_ledger": paused}
            )
        except Exception as exc:  # noqa: BLE001 — pause must fail closed
            exc.add_note(f"thread_id={thread_id}, operation=budget_pause")
            self._log.bind(thread_id=thread_id).exception("saul_budget_pause_persist_failed")
            return False

    async def _persist_budget_resume(
        self,
        *,
        config: RunnableConfig,
        state_snapshot: StateSnapshot,
        thread_id: str,
        lease_checker: Callable[[], bool] | None = None,
    ) -> bool:
        """Start a new active segment only after a validated resume."""
        values = getattr(state_snapshot, "values", None)
        raw = values.get("budget_ledger") if isinstance(values, dict) else None
        if raw is None:
            return True
        try:
            ledger = raw if isinstance(raw, BudgetLedger) else BudgetLedger.model_validate(raw)
            resumed = ledger.resume()
            if resumed == ledger:
                return True
            if lease_checker is not None and not lease_checker():
                return False
            if not await self._write_checkpoint_channels(
                config=config, values={"budget_ledger": resumed}
            ):
                return False
            if lease_checker is not None and not lease_checker():
                return False
        except Exception as exc:  # noqa: BLE001 — resume must fail closed
            exc.add_note(f"thread_id={thread_id}, operation=budget_resume")
            self._log.bind(thread_id=thread_id).exception("saul_budget_resume_persist_failed")
            return False
        else:
            return True

    async def _emit_hitl_prompt(
        self,
        thread_id: str,
        interrupt_value: dict[str, Any],
        recorder: TurnRecorder,
        state_snapshot: StateSnapshot,
        *,
        config: RunnableConfig,
        log_transition: bool = True,
    ) -> bool:
        """Re-emit the saved HITL frame (live loop and reconnect-resume, §6).

        T1 rides right after the frame is on the wire (never delaying the
        client). Returns False when the pre-wait expiry check already closed
        the turn and put SESSION_PAUSE_EXPIRED on the wire (§8).
        """
        interrupts = self._interrupts_of(state_snapshot)
        projected = (
            _project_interrupt(thread_id, state_snapshot, interrupts[0], 0, interrupt_value)
            if interrupts
            else None
        )
        if projected is None:
            await self._send_error(
                node=None,
                code="INVALID_INTERRUPT",
                message="Saved interrupt identity is unavailable",
                retryable=False,
            )
            return False
        await self._sink.emit(projected)
        if not await self._persist_budget_pause(
            config=config, state_snapshot=state_snapshot, thread_id=thread_id
        ):
            return False
        # T1 after the frame (§5.2); the client is reading either way.
        pause_result = await recorder.on_pause()
        if isinstance(pause_result, Failure):
            self._log.bind(thread_id=thread_id).warning("saul_t1_pause_project_failed")

        created_at = _coerce_ts(getattr(state_snapshot, "created_at", None))
        if created_at is not None and (datetime.now(tz=UTC) - created_at) > PAUSE_WINDOW:
            await self._send_error(
                node=None,
                code="SESSION_PAUSE_EXPIRED",
                message="Paused turn exceeded its 24 h window and was closed",
                retryable=False,
            )
            return False

        if log_transition:
            self._log.bind(
                thread_id=thread_id,
                tenant_id=self._context.tenant_id,
                correlation_id=self._correlation_id,
                interrupt_type=projected.interrupt_type,
            ).info("saul_agui_interrupt")
        return True

    async def _apply_resume(  # noqa: PLR0912, PLR0914, PLR0915 — resume authorization and evidence gate
        self,
        command: ResumeCommand,
        *,
        thread_id: str,
        recorder: TurnRecorder,
        config: RunnableConfig,
    ) -> Command[Any] | None:
        """Turn a validated resume frame into ``Command(resume=...)`` (§5.2).

        Shared by the live receive loop and the reconnect-resume first frame.
        A resume arriving past the 24 h window is refused with
        SESSION_PAUSE_EXPIRED — the projector closed the turn (§8).
        """
        if not _recorder_resume_alive(recorder):
            await self._send_lock_lost(thread_id)
            return None

        # §8 expiry authority: the deadline is re-checked from the FRESH
        # snapshot at the actual resume attempt — a reply that arrives
        # after the 24 h window (the user walked away with the prompt on
        # screen) still closes the turn instead of resuming it.
        fresh_snapshot = await self._graph.aget_state(config)
        interrupt_answers = getattr(command, "interrupt_answers", ())
        if interrupt_answers:
            snapshot_metadata = getattr(fresh_snapshot, "metadata", None)
            raw_checkpoint_step = (
                snapshot_metadata.get("step") if isinstance(snapshot_metadata, Mapping) else None
            )
            pending_interrupts = self._interrupts_of(fresh_snapshot)
            if (
                any(not _native_interrupt_id(item) for item in pending_interrupts)
                and type(raw_checkpoint_step) is not int
            ):
                await self._send_error(
                    node=None,
                    code="INTERRUPT_RESUME_INVALID",
                    message="The current pause has no stable checkpoint identity",
                    retryable=False,
                )
                return None
            checkpoint_step = raw_checkpoint_step if type(raw_checkpoint_step) is int else 0
            try:
                normalized = resolve_resume_answers(
                    thread_id,
                    checkpoint_step,
                    pending_interrupts,
                    interrupt_answers,
                    state=(
                        fresh_snapshot.values if isinstance(fresh_snapshot.values, dict) else None
                    ),
                )
            except (TypeError, ValueError):
                await self._send_error(
                    node=None,
                    code="INTERRUPT_RESUME_INVALID",
                    message="The resume answer does not match the current pause",
                    retryable=False,
                )
                return None
            if len(normalized) != 1:
                await self._send_error(
                    node=None,
                    code="INTERRUPT_RESUME_INVALID",
                    message="The current graph pause cannot accept multiple answers",
                    retryable=False,
                )
                return None
            _interrupt_type, native_id, answer_value = normalized[0]
            graph_resume_value: dict[str, object]
            if native_id is None:
                if len(self._interrupts_of(fresh_snapshot)) != 1:
                    await self._send_error(
                        node=None,
                        code="INTERRUPT_RESUME_INVALID",
                        message="The current pause has no resumable native identity",
                        retryable=False,
                    )
                    return None
                graph_resume_value = answer_value
            else:
                graph_resume_value = {native_id: answer_value}
            raw_modified_plan = answer_value.get("modified_plan")
            modified_plan = (
                [PlanStep.model_validate(step) for step in raw_modified_plan]
                if isinstance(raw_modified_plan, list)
                else None
            )
            command = command.model_copy(
                update={
                    "action": answer_value.get("action", "approve"),
                    "feedback": answer_value.get("feedback"),
                    "modified_plan": modified_plan,
                    "overrides": answer_value.get("overrides"),
                    "resume_value": graph_resume_value,
                    "interrupt_answers": (),
                }
            )
        fresh_values = fresh_snapshot.values if isinstance(fresh_snapshot.values, dict) else {}
        persisted_ids = fresh_values.get("allowed_doc_ids")
        if not isinstance(persisted_ids, list) or not persisted_ids:
            legacy_doc_id = fresh_values.get("doc_id")
            persisted_ids = [legacy_doc_id] if isinstance(legacy_doc_id, str) else []
        session_context = getattr(self, "_context", None)
        readiness_error = (
            await self._document_scope_readiness_error(
                config=config,
                user_id=str(fresh_values.get("user_id") or session_context.user_id),
                doc_ids=[str(doc_id) for doc_id in persisted_ids if isinstance(doc_id, str)],
            )
            if session_context is not None
            else None
        )
        if readiness_error is not None:
            details = readiness_error.details or {}
            status = str(details.get("ingestion_status") or "unavailable")
            code = (
                "DOCUMENT_INGESTION_FAILED"
                if isinstance(readiness_error, AgentSaulDocumentIngestionFailedError)
                else "DOCUMENT_NOT_READY"
                if isinstance(readiness_error, AgentSaulDocumentNotReadyError)
                else "DOCUMENT_READINESS_UNAVAILABLE"
            )
            await self._send_error(
                node="gateway",
                code=code,
                message=readiness_error.message,
                retryable=readiness_error.retryable,
            )
            self._log.bind(
                thread_id=thread_id,
                ingestion_status=status,
                error_code=str(readiness_error.code),
            ).warning("saul_resume_document_readiness_refused")
            return None
        live_roles, live_self_review, live_revision = await self._live_authorization()
        if session_context is not None and live_revision != session_context.role_revision:
            await self._send_error(
                node="human_review",
                code="AUTHORIZATION_CHANGED",
                message="Authorization changed; reconnect with a fresh session",
                retryable=False,
            )
            return None
        recorded_version = fresh_values.get("schema_version")
        try:
            _ = hydrate_state(dict(fresh_values))
        except StateSchemaVersionError as exc:
            exc.add_note(f"thread_id={thread_id}")
            await self._send_error(
                node=None,
                code="STATE_SCHEMA_INCOMPATIBLE",
                message="Paused state is not a supported resumable schema",
                retryable=False,
            )
            return None
        if (
            recorded_version != STATE_SCHEMA_VERSION
            and recorded_version is not None
            and (
                type(recorded_version) is not int
                or recorded_version not in _MIGRATABLE_STATE_SCHEMA_VERSIONS
            )
        ):
            return None
        # The pending node is resumed directly, so the graph's initial
        # hydration node is bypassed.  Carry the safe migrated scalar
        # channels in the Command update for every explicitly supported
        # predecessor (including v0/missing-version checkpoints).
        fresh_interrupts = self._interrupts_of(fresh_snapshot)
        interrupt_type = _interrupt_type_from_snapshot(fresh_snapshot)
        if (
            live_roles is not None
            and interrupt_type
            in {HITLInterruptType.PLAN_APPROVAL, HITLInterruptType.HUMAN_REVIEW_REQUIRED}
            and command.action in {"approve", "reject", "modify"}
        ):
            if LegalRole.REVIEWER.value not in live_roles:
                await self._send_error(
                    node="human_review",
                    code="REVIEWER_ROLE_REQUIRED",
                    message="A live tenant reviewer role is required for approval or overrides",
                    retryable=False,
                )
                return None
            if (
                not live_self_review
                and session_context is not None
                and str(session_context.user_id) == str(fresh_values.get("user_id"))
            ):
                await self._send_error(
                    node="human_review",
                    code="SELF_REVIEW_DISABLED",
                    message="This tenant requires an independent reviewer",
                    retryable=False,
                )
                return None
        checkpoint_id = _snapshot_checkpoint_id(fresh_snapshot)
        decision_modified = (
            False
            if command.action == "approve"
            else True
            if command.action == "modify" and bool(command.modified_plan)
            else None
        )
        plan_resume = (
            PlanResumeEvidence._from_interrupt(
                fresh_interrupts[0],
                modified=decision_modified is True,
                checkpoint_id=checkpoint_id,
            )
            if fresh_interrupts and decision_modified is not None
            else None
        )
        if (
            decision_modified is not None
            and fresh_interrupts
            and _is_plan_approval_interrupt(fresh_interrupts[0])
            and plan_resume is None
        ):
            await self._send_error(
                node="planner",
                code="RESUME_EVIDENCE_INVALID",
                message="Current plan approval cannot be bound to its checkpoint",
                retryable=False,
            )
            return None
        fresh_created = _coerce_ts(getattr(fresh_snapshot, "created_at", None))
        if fresh_created is not None and (datetime.now(tz=UTC) - fresh_created) > PAUSE_WINDOW:
            await recorder.reconcile()  # appends turn_closed(abandoned_expired)
            if not _recorder_resume_alive(recorder):
                await self._send_lock_lost(thread_id)
                return None
            self._log.bind(thread_id=thread_id).info("saul_resume_after_expiry_refused")
            await self._send_error(
                node=None,
                code="SESSION_PAUSE_EXPIRED",
                message="Paused turn exceeded its 24 h window and was closed",
                retryable=False,
            )
            return None

        legacy_plan, legacy_plan_error = _legacy_planner_proposal(fresh_snapshot)
        if legacy_plan_error is not None:
            await self._send_error(
                node="planner",
                code="LEGACY_PLAN_INCOMPATIBLE",
                message="Saved execution plan is incompatible with this runtime",
                retryable=False,
            )
            self._log.bind(thread_id=thread_id).warning("saul_legacy_plan_refused")
            return None

        # Build the resume payload the interrupted node's interrupt() call returns.
        resume_payload: dict[str, Any] = getattr(command, "resume_value", None) or {
            "action": command.action,
            "feedback": command.feedback,
            "modified_plan": (
                [step.model_dump() for step in command.modified_plan]
                if command.modified_plan
                else None
            ),
            "overrides": command.overrides,
            # Reviewer authority is resolved from the authenticated session
            # and tenant membership. Never persist a client-supplied role.
            "reviewer_role": (
                LegalRole.REVIEWER.value
                if live_roles is not None and LegalRole.REVIEWER.value in live_roles
                else None
            ),
            "reviewer_id": session_context.user_id if session_context is not None else None,
        }
        review_interrupt = interrupt_type in {
            HITLInterruptType.PLAN_APPROVAL,
            HITLInterruptType.HUMAN_REVIEW_REQUIRED,
        }
        if (
            review_interrupt
            and command.action in {"approve", "reject", "modify"}
            and session_context is not None
        ):
            audit = getattr(recorder, "record_review_decision", None)
            if not callable(audit):
                await self._send_error(
                    node="human_review",
                    code="REVIEW_AUDIT_UNAVAILABLE",
                    message="Review decision could not be durably recorded",
                    retryable=True,
                )
                return None
            audit_result = await audit(
                action=command.action,
                interrupt_type=(interrupt_type.value if interrupt_type is not None else "unknown"),
                reviewer_id=session_context.user_id,
                reviewer_role=LegalRole.REVIEWER.value,
                self_reviewed=str(session_context.user_id) == str(fresh_values.get("user_id")),
                checkpoint_id=checkpoint_id,
            )
            if not _recorder_resume_alive(recorder):
                await self._send_lock_lost(thread_id)
                return None
            if isinstance(audit_result, Failure):
                await self._send_error(
                    node="human_review",
                    code="REVIEW_AUDIT_UNAVAILABLE",
                    message="Review decision could not be durably recorded",
                    retryable=True,
                )
                return None
        # T1' — project-before-resume (§5.2): retry once internally, then
        # proceed fail-open with a reconcile hint; never block the resume
        # on transcript health.
        if not _recorder_resume_alive(recorder):
            await self._send_lock_lost(thread_id)
            return None
        resume_projection = await recorder.prepare_resume(plan_resume=plan_resume)
        if (
            isinstance(resume_projection, Failure)
            and plan_resume is not None
            and getattr(resume_projection.failure(), "operation", None) == "plan_decision_fact"
        ):
            # Plan approval/modify has a second durable witness (the fact
            # written before Command).  Projection remains fail-open, but a
            # failed fact must stop the resume explicitly.
            await self._send_error(
                node="planner",
                code="PLAN_DECISION_FACT_UNAVAILABLE",
                message="Plan decision could not be durably recorded; resume refused",
                retryable=True,
            )
            return None
        if isinstance(resume_projection, Failure):
            self._log.bind(thread_id=thread_id).warning("saul_t1p_before_resume_project_failed")
        if not _recorder_resume_alive(recorder):
            await self._send_lock_lost(thread_id)
            return None
        if not await self._persist_budget_resume(
            config=config,
            state_snapshot=fresh_snapshot,
            thread_id=thread_id,
            lease_checker=lambda: _recorder_resume_alive(recorder),
        ):
            if not _recorder_resume_alive(recorder):
                await self._send_lock_lost(thread_id)
                return None
            await self._send_error(
                node=None,
                code="BUDGET_STATE_UNAVAILABLE",
                message="Budget state could not be durably resumed",
                retryable=True,
            )
            return None
        if not _recorder_resume_alive(recorder):
            await self._send_lock_lost(thread_id)
            return None
        legacy_update = (
            _legacy_resume_update(fresh_snapshot, legacy_plan)
            if recorded_version != STATE_SCHEMA_VERSION or "checkpoint_id" in fresh_values
            else None
        )
        if legacy_update is not None and session_context is not None:
            # Legacy checkpoints predate the operation policy; hydration fails
            # their unknown scope closed. The resumed node must run under the
            # LIVE session's server-derived operation set, never the empty
            # placeholder — otherwise an upgradeable legacy thread would be
            # refused at the first orchestrator dispatch.
            legacy_update["allowed_operations"] = list(session_context.allowed_operations)
            legacy_update["legal_roles"] = [role.value for role in session_context.legal_roles]
        # Final fence: no async work may occur between this check and handing
        # the Command to the graph loop.  A lost lease must never issue a
        # resume payload that can advance the checkpoint.
        if not _recorder_resume_alive(recorder):
            await self._send_lock_lost(thread_id)
            return None
        created_at = _coerce_ts(getattr(fresh_snapshot, "created_at", None))
        if created_at is not None:
            record_interrupt_wait(max(0.0, (datetime.now(tz=UTC) - created_at).total_seconds()))
        self._resume_accepted = True
        return Command(update=legacy_update, resume=resume_payload)

    async def _live_authorization(self) -> tuple[tuple[str, ...] | None, bool, int]:
        """Re-resolve live role state before applying a durable HITL reply."""
        session_context = getattr(self, "_context", None)
        if session_context is None:
            # Internal resume/replay callers can exercise this method without a
            # live WebSocket session.  There is no authenticated action to
            # authorize in that shape; production sessions always provide both
            # constructor-injected values through the router.
            return None, False, -1
        authorization = await self._live_authorization_reader.read(
            tenant_id=session_context.tenant_id,
            user_id=session_context.user_id,
        )
        if authorization is None:
            return (), False, -1
        return (
            authorization.legal_roles,
            authorization.self_review_allowed,
            authorization.role_revision,
        )

    async def _send_lock_lost(self, thread_id: str) -> None:
        await self._send_error(
            node=None,
            code="LOCK_LOST",
            message="Thread exclusion was lost; this run must stop",
            retryable=False,
        )
        self._log.bind(thread_id=thread_id).warning("saul_lock_lost_before_resume")

    async def _send_error(
        self,
        *,
        node: str | None,
        code: str,
        message: str,
        retryable: bool,
    ) -> None:
        refusal_reason = {
            "AUTHORIZATION_CHANGED": "authorization",
            "REVIEWER_ROLE_REQUIRED": "authorization",
            "SELF_REVIEW_DISABLED": "authorization",
            "SESSION_PAUSE_EXPIRED": "expired",
            "NOT_PAUSED": "stale_interrupt",
            "INTERRUPT_RESUME_INVALID": "stale_interrupt",
            "INVALID_INTERRUPT": "invalid",
            "STATE_SCHEMA_INCOMPATIBLE": "invalid",
        }.get(code)
        if refusal_reason is not None:
            # These codes are only emitted by the resume gate. Deriving the
            # refusal from its typed wire code keeps this boundary independent
            # of mutable run-phase flags and permits direct gate composition.
            self._resume_refused = True
            reason = refusal_reason
            record_resume_refusal(reason)
        else:
            reason = "run_failed"
        if getattr(self, "_run_started", False) and not getattr(self, "_terminal_logged", False):
            self._terminal_logged = True
            context = getattr(self, "_context", None)
            self._log.bind(
                thread_id=getattr(context, "thread_id", None),
                tenant_id=getattr(context, "tenant_id", None),
                correlation_id=self._correlation_id,
                outcome="error",
                reason=reason,
            ).info("saul_agui_run_terminal")
        await self._sink.emit(
            ErrorEvent(node=node, code=code, message=message, retryable=retryable)
        )

    def _log_terminal_error(self, error: Exception) -> None:
        if self._run_started and not self._terminal_logged:
            self._terminal_logged = True
            self._log.bind(
                thread_id=self._context.thread_id,
                tenant_id=self._context.tenant_id,
                correlation_id=self._correlation_id,
                outcome="error",
                error_type=type(error).__name__,
            ).info("saul_agui_run_terminal")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_config(self, thread_id: str) -> RunnableConfig:
        """Run config for every round of this session's turn loop.

        The document content source is injected through ``configurable``: the
        Postgres checkpointer repopulates persisted configurable from
        ``thread_id``/``checkpoint_ns``/``checkpoint_id`` only, so this
        per-session object stays in-process while every resume round keeps
        carrying it.
        """
        return RunnableConfig(
            configurable={
                "thread_id": thread_id,
                DOCUMENT_SOURCE_CONFIG_KEY: self._document_source,
            },
            run_id=uuid4(),
            tags=["agent_saul"],
            metadata={"correlation_id": self._correlation_id},
        )

    def _build_initial_state(
        self,
        start: StartSessionCommand,
        thread_id: str,
        user_id: str,
    ) -> dict[str, Any]:
        """Build the minimal initial LegalAgentState dict.

        All Annotated accumulation fields (segments, extracted_entities,
        relationships, errors) start as empty lists — their reducers will
        append on each node return.
        """
        return {
            "user_id": user_id,
            "thread_id": thread_id,
            "correlation_id": self._correlation_id,
            "evidence_checkpoint_id": None,
            "schema_version": STATE_SCHEMA_VERSION,
            "doc_id": start.primary_doc_id or start.doc_id or start.allowed_doc_ids[0],
            "primary_doc_id": start.primary_doc_id or start.doc_id or start.allowed_doc_ids[0],
            "allowed_doc_ids": list(start.allowed_doc_ids),
            "tenant_id": self._context.tenant_id,
            "legal_roles": [role.value for role in self._context.legal_roles],
            "allowed_operations": list(self._context.allowed_operations),
            "capabilities": list(self._context.capabilities),
            "document_versions": [],
            "document_contracts": [],
            "self_review_allowed": self._context.self_review_allowed,
            "self_reviewed": False,
            "document_text": None,
            "ingestion_state": initial_ingestion_state(start.allowed_doc_ids),
            # D4: the explicit saul_kind tag is the turn-boundary contract —
            # the projector derives turn existence purely from this tagged
            # HumanMessage surviving checkpoint serialization (verified
            # against the pinned JsonPlusSerializer).
            "messages": [
                HumanMessage(
                    content=start.user_query,
                    additional_kwargs={"saul_kind": "query"},
                    id=str(uuid4()),
                )
            ],
            "user_query": start.user_query,
            "qna_confidence": 0.0,
            "plan": [],
            "current_step": 0,
            "plan_approved": False,
            "plan_rejection_feedback": None,
            "orchestrator_action": None,
            "normalized_document": None,
            "segments": [],
            "extracted_entities": [],
            "relationships": [],
            "risk_analysis": None,
            "compliance_result": None,
            "grounding": None,
            "human_review": None,
            "final_report": None,
            "long_term_refs": [],
            "working_memory": {},
            "status": WorkflowStatus.INITIALIZED,
            "errors": [],
            "retry_count": 0,
            # Kept as an empty compatibility field until the state schema's
            # server-owned authorization context lands; client permissions
            # are never copied into graph state.
            "permissions": {},
            "budget_ledger": BudgetLedger(
                limits=BudgetLimits(
                    model_calls=get_settings().SAUL_MAX_MODEL_CALLS,
                    retrieval_calls=get_settings().SAUL_MAX_RETRIEVAL_CALLS,
                    tool_calls=get_settings().SAUL_MAX_TOOL_CALLS,
                    deep_research_fanout=get_settings().SAUL_MAX_DEEP_RESEARCH_FANOUT,
                    token_usage=get_settings().SAUL_MAX_TOKEN_USAGE,
                    wall_clock_seconds=get_settings().SAUL_MAX_WALL_CLOCK_SECONDS,
                )
            ),
        }


def _coerce_ts(raw: object) -> datetime | None:
    """Checkpoint ``created_at`` arrives as an ISO string or None."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return None


def _checkpoint_owned_by(values: Mapping[str, Any], context: SaulThreadContext) -> bool:
    return bool(values) and (
        values.get("user_id") == context.user_id and values.get("tenant_id") == context.tenant_id
    )


def _checkpoint_document_scope(values: Mapping[str, Any]) -> tuple[str, ...]:
    raw_scope = values.get("allowed_doc_ids")
    if isinstance(raw_scope, list) and raw_scope:
        if any(not isinstance(doc, str) or not doc for doc in raw_scope):
            return ()
        return tuple(doc for doc in raw_scope if isinstance(doc, str))
    legacy_doc_id = values.get("doc_id")
    return (legacy_doc_id,) if isinstance(legacy_doc_id, str) and legacy_doc_id else ()


def _project_current_interrupts(
    snapshot: StateSnapshot,
    thread_id: str,
    values: Mapping[str, Any],
) -> AgentSaulResult[tuple[InterruptOpened, ...]]:
    opened_at = _coerce_ts(snapshot.created_at)
    if opened_at is None or datetime.now(tz=UTC) - opened_at > PAUSE_WINDOW:
        return Success(())
    try:
        hydrate_state(dict(values))
    except StateSchemaVersionError:
        return Failure(AgentSaulValidationError(message="Saved interrupt is unavailable"))
    projected: list[InterruptOpened] = []
    for index, interrupt in enumerate(AgentSaulService._interrupts_of(snapshot)):
        value = (
            interrupt.get("value", interrupt)
            if isinstance(interrupt, Mapping)
            else getattr(interrupt, "value", None)
        )
        if not isinstance(value, Mapping):
            return Failure(AgentSaulValidationError(message="Saved interrupt is unavailable"))
        projected_interrupt = _project_interrupt(thread_id, snapshot, interrupt, index, dict(value))
        if projected_interrupt is None:
            return Failure(AgentSaulValidationError(message="Saved interrupt is unavailable"))
        projected.append(projected_interrupt)
    return Success(tuple(projected))


def _project_interrupt(
    thread_id: str,
    snapshot: StateSnapshot,
    interrupt: object,
    index: int,
    value: dict[str, Any],
) -> InterruptOpened | None:
    try:
        interrupt_type = HITLInterruptType(value.get("type"))
    except (TypeError, ValueError):
        return None
    native_id = _native_interrupt_id(interrupt)
    metadata = getattr(snapshot, "metadata", None)
    step = metadata.get("step") if isinstance(metadata, Mapping) else None
    if not native_id and type(step) is not int:
        return None
    message = value.get("message")
    return InterruptOpened(
        thread_id=thread_id,
        interrupt_type=interrupt_type,
        interrupt_id=public_interrupt_id(
            thread_id,
            checkpoint_step=step if type(step) is int else 0,
            interrupt_index=index,
            native_id=native_id,
        ),
        payload=value,
        message=message[:4096] if isinstance(message, str) else "Human input required",
        response_schema=response_schema(interrupt_type),
        metadata=interrupt_metadata(interrupt_type),
        decision_context=decision_context(interrupt_type, value, dict(snapshot.values)),
    )


def _legacy_planner_proposal(snapshot: StateSnapshot) -> tuple[list[PlanStep] | None, str | None]:
    """Recover a proposal from an old combined planner checkpoint.

    Before the planner/approval split, the proposal existed only in the
    pending interrupt payload; the node had not returned a state update yet.
    A resumed old checkpoint therefore has an empty ``state.plan``.  The
    service must copy that exact displayed proposal into the state update sent
    with ``Command(resume=...)`` or refuse explicitly when it is malformed.
    """
    values = snapshot.values if isinstance(snapshot.values, Mapping) else {}
    raw_state_plan = values.get("plan")
    # A truthy legacy state plan is already the proposal and must be validated
    # before it can reach a direct resume.  Treating an arbitrary truthy object
    # as "present" silently bypasses the schema gate.
    if raw_state_plan:
        if not isinstance(raw_state_plan, list):
            return None, "Saved execution plan is incompatible with this runtime"
        try:
            return [PlanStep.model_validate(step) for step in raw_state_plan], None
        except (TypeError, ValueError):
            return None, "Saved execution plan is incompatible with this runtime"
    for interrupt in AgentSaulService._interrupts_of(snapshot):
        value = (
            interrupt.get("value", interrupt)
            if isinstance(interrupt, Mapping)
            else getattr(interrupt, "value", None)
        )
        if not isinstance(value, Mapping):
            continue
        interrupt_type = value.get("type")
        if interrupt_type not in {
            HITLInterruptType.PLAN_APPROVAL,
            HITLInterruptType.PLAN_APPROVAL.value,
        }:
            continue
        raw_plan = value.get("plan")
        if not isinstance(raw_plan, list) or not raw_plan:
            return None, "Saved planner proposal is missing or empty"
        try:
            return [PlanStep.model_validate(step) for step in raw_plan], None
        except (TypeError, ValueError):
            return None, "Saved planner proposal is incompatible with this runtime"
    return None, None


def _legacy_resume_update(
    snapshot: StateSnapshot,
    proposal: list[PlanStep] | None,
) -> dict[str, Any]:
    """Build a safe v2 channel update for a direct legacy-node resume.

    A ``Command`` resumes the pending node directly; the graph entry
    ``state_hydration`` node is not revisited.  Carry the hydrated scalar
    channels and current schema marker explicitly, while omitting reducer
    channels whose replay would duplicate accumulated values.
    """
    values = snapshot.values if isinstance(snapshot.values, dict) else {}
    update = legacy_resume_update(dict(values))
    if proposal is not None:
        update["plan"] = proposal
    return update


def _interrupt_value(interrupt: object) -> object:
    if isinstance(interrupt, Mapping):
        return interrupt.get("value", interrupt)
    return getattr(interrupt, "value", None)


def _native_interrupt_id(interrupt: object) -> str | None:
    raw_id = (
        interrupt.get("id") if isinstance(interrupt, Mapping) else getattr(interrupt, "id", None)
    )
    return raw_id if isinstance(raw_id, str) and raw_id else None


def _snapshot_checkpoint_id(snapshot: StateSnapshot) -> str:
    configurable = (
        snapshot.config.get("configurable") if isinstance(snapshot.config, dict) else None
    )
    checkpoint_id = configurable.get("checkpoint_id") if isinstance(configurable, dict) else None
    return checkpoint_id if isinstance(checkpoint_id, str) else ""


def _bounded_report_projection(report: FinalReport) -> dict[str, object]:
    """Keep the stable report read bounded and free of graph/checkpoint internals."""

    def clip(value: str | None, maximum: int) -> str | None:
        return value[:maximum] if value is not None else None

    evidence_ids = {
        evidence.evidence_id
        for finding in (*report.risk_findings, *report.compliance_findings)
        for evidence in finding.evidence_refs
    }

    def citation(item: Citation) -> dict[str, object]:
        return {
            "claim": clip(item.claim, 800) or "",
            "source": clip(item.source, 240) or "",
            "confidence": item.confidence,
            "evidenceId": (
                clip(item.evidence_id, 128) if item.evidence_id in evidence_ids else None
            ),
            "contractIndex": item.contract_index,
        }

    def evidence_ref(item: EvidenceRef) -> dict[str, object]:
        return {
            "evidenceId": clip(item.evidence_id, 128) or "",
            "documentId": clip(item.document_id, 100) or "",
            "documentVersion": item.document_version,
            "contractIndex": item.contract_index,
            "pipelineVersion": clip(item.pipeline_version, 100),
            "pageNo": item.page_no,
            "graphIndexed": item.graph_indexed,
        }

    risk_findings = [
        {
            "findingId": clip(item.risk_id, 128) or "",
            "clauseId": clip(item.clause_id, 128) or "",
            "label": item.label.value,
            "title": clip(item.title, 300) or "",
            "explanation": clip(item.explanation, 2000) or "",
            "suggestedRevision": clip(item.suggested_revision, 2000),
            "supportStatus": item.support_status.value,
            "contractIndex": item.contract_index,
            "citations": [citation(entry) for entry in item.citations[:4]],
            "evidence": [evidence_ref(entry) for entry in item.evidence_refs[:4]],
        }
        for item in report.risk_findings[:50]
    ]
    compliance_findings = [
        {
            "findingId": clip(item.finding_id, 128) or "",
            "clauseId": clip(item.clause_id, 128) or "",
            "statute": clip(item.statute, 300) or "",
            "isCompliant": item.is_compliant,
            "explanation": clip(item.explanation, 2000) or "",
            "insufficientBasis": item.insufficient_basis,
            "supportStatus": item.support_status.value,
            "contractIndex": item.contract_index,
            "citations": [citation(entry) for entry in item.citations[:4]],
            "evidence": [evidence_ref(entry) for entry in item.evidence_refs[:4]],
        }
        for item in report.compliance_findings[:50]
    ]
    overrides = [
        {
            "clauseId": clip(item.clause_id, 128) or "",
            "originalLabel": clip(item.original_label, 100) or "",
            "overrideLabel": clip(item.override_label, 100) or "",
            "reasonCode": clip(item.reason_code, 100) or "",
            "comment": clip(item.comment, 1200),
            "contractIndex": item.contract_index,
        }
        for item in report.human_overrides[:50]
    ]
    return {
        "documentId": report.document_id,
        "summary": report.summary[:8000],
        "riskFindings": risk_findings,
        "complianceFindings": compliance_findings,
        "humanOverrides": overrides,
        "suggestedActions": [item[:1000] for item in report.suggested_actions[:50]],
        "citations": [citation(item) for item in report.citations[:50]],
        "complianceStatus": report.compliance_status.value,
        "groundingStatus": report.grounding_status.value,
        "evidencePolicy": report.evidence_policy[:100],
        "coverage": {
            str(key)[:100]: value
            for key, value in list(report.coverage.items())[:100]
            if isinstance(value, int) and value >= 0
        },
        "unresolvedClaims": [item[:1000] for item in report.unresolved_claims[:50]],
        "notAssessableReasons": [item[:200] for item in report.not_assessable_reasons[:25]],
        "ingestionWarnings": [item[:500] for item in report.ingestion_warnings[:25]],
        "selfReviewed": report.self_reviewed,
        "reviewerRole": clip(report.reviewer_role, 100),
        "contractIndices": report.contract_indices[:100],
    }


def _is_plan_approval_interrupt(interrupt: object) -> bool:
    value = (
        interrupt.get("value", interrupt)
        if isinstance(interrupt, Mapping)
        else getattr(interrupt, "value", None)
    )
    return isinstance(value, Mapping) and value.get("type") in {
        HITLInterruptType.PLAN_APPROVAL,
        HITLInterruptType.PLAN_APPROVAL.value,
    }


def _interrupt_type_from_snapshot(snapshot: StateSnapshot) -> HITLInterruptType | None:
    """Return the typed HITL kind without trusting client resume fields."""
    interrupts = AgentSaulService._interrupts_of(snapshot)
    if not interrupts:
        return None
    interrupt = interrupts[0]
    value = (
        interrupt.get("value", interrupt)
        if isinstance(interrupt, Mapping)
        else getattr(interrupt, "value", None)
    )
    raw = value.get("type") if isinstance(value, Mapping) else None
    try:
        return HITLInterruptType(raw)
    except (TypeError, ValueError):
        return None


def _recorder_resume_alive(recorder: TurnRecorder) -> bool:
    checker = getattr(recorder, "resume_is_allowed", None)
    return checker() if callable(checker) else True
