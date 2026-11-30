"""Import-safe composition descriptor for the documents slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.platform.messaging.names import DOCUMENTS_DELETION_EXPIRY, DOCUMENTS_STUCK_SWEEP
from app.platform.module import Module

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.features.documents.application.access_audit import DocumentAccessAuditRecorder
    from app.features.documents.application.evidence.service import EvidenceService
    from app.features.documents.application.ports.evidence import EvidenceRepository


def build_routes() -> Sequence[Any]:
    """Bind document-owned HTTP routes only in an API process."""
    from .adapters.inbound.http.router import (  # noqa: PLC0415 — only the API process loads these FastAPI routes
        router,
    )

    return (router,)


def build_evidence_service(
    *,
    repo: EvidenceRepository | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    redis: Redis | None = None,
    handle_ttl_seconds: int | None = None,
    audit_recorder: DocumentAccessAuditRecorder | None = None,
    graphiti: Any | None = None,
) -> EvidenceService:
    """Compose the evidence application service from concrete adapters."""
    from .adapters.outbound.audit import (  # noqa: PLC0415 — descriptor discovery must avoid Postgres audit adapters
        PostgresDocumentAccessAuditRecorder,
    )
    from .adapters.outbound.postgres.evidence_repository import (  # noqa: PLC0415 — descriptor discovery must avoid the SQLAlchemy evidence repository
        SessionFactoryEvidenceRepository,
    )
    from .application.evidence.service import (  # noqa: PLC0415 — load the evidence use case when the process wires the evidence repository
        DEFAULT_HANDLE_TTL_SECONDS,
        EvidenceService,
        InMemoryEvidenceHandleStore,
        RedisEvidenceHandleStore,
    )

    if repo is not None and session_factory is not None:
        message = "pass either repo or session_factory, not both"
        raise ValueError(message)
    if repo is None:
        if session_factory is None:
            message = "repo or session_factory is required"
            raise ValueError(message)
        repo = SessionFactoryEvidenceRepository(session_factory)
    if handle_ttl_seconds is None:
        handle_ttl_seconds = DEFAULT_HANDLE_TTL_SECONDS
    handle_store = (
        RedisEvidenceHandleStore(redis) if redis is not None else InMemoryEvidenceHandleStore()
    )
    if audit_recorder is None and session_factory is not None:
        audit_recorder = PostgresDocumentAccessAuditRecorder(session_factory)
    return EvidenceService(
        repo=repo,
        handle_store=handle_store,
        handle_ttl_seconds=handle_ttl_seconds,
        audit_recorder=audit_recorder,
        graphiti=graphiti,
        redis=redis,
    )


def build_ingestion_consumers() -> Sequence[Any]:
    """Bind ingestion-queue consumers only inside an ingestion worker."""
    from .adapters.inbound.worker.ingestion_tasks import (  # noqa: PLC0415 — only the matching worker loads and registers these Celery tasks
        ingest_document,
        ingest_document_terminal,
    )

    return (ingest_document, ingest_document_terminal)


def build_maintenance_consumers() -> Sequence[Any]:
    """Bind the default-queue document observer only inside a worker."""
    from .adapters.inbound.worker.maintenance_tasks import (  # noqa: PLC0415 — only the matching worker loads and registers these Celery tasks
        sweep_expired_document_deletions,
        sweep_stuck_documents,
    )

    return (sweep_stuck_documents, sweep_expired_document_deletions)


def build_schedules() -> Mapping[str, Any]:
    """Build document maintenance schedules."""
    from celery.schedules import (  # noqa: PLC0415 — only the scheduler process loads Celery's schedule implementation
        crontab,
    )

    return {
        "documents-stuck-sweep-periodic": {
            "task": DOCUMENTS_STUCK_SWEEP,
            # The sweep only observes stale non-terminal work. Re-drive remains
            # with the idempotent resume driver, never with the scheduler.
            "schedule": crontab(minute="*/15"),
            "options": {"expires": 60},
        },
        "documents-deletion-expiry-daily": {
            "task": DOCUMENTS_DELETION_EXPIRY,
            "schedule": crontab(hour=3, minute=20),
            "options": {"expires": 60},
        },
    }


MODULE = Module(
    name="documents",
    routes=(build_routes,),
    consumers=(build_ingestion_consumers, build_maintenance_consumers),
    schedules=(build_schedules,),
)
