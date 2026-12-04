"""Dependency wiring for unified document feature."""

from typing import TYPE_CHECKING, Annotated, cast

from fastapi import Depends, Request, WebSocket
from langchain_core.language_models import BaseChatModel
from redis.asyncio import Redis
from returns.result import Failure
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.capabilities.ai.langchain import build_chat_model
from app.features.audit.module import build_audit_reader, build_audit_recorder
from app.features.auth.adapters.inbound.http.dependencies import (
    CurrentAuthorizationContext,
    WebSocketAuthorizationContext,
)
from app.features.auth.public import AuthorizationContext
from app.features.documents.adapters.outbound.deletion.cache import (
    RedisRetrievalCachePurger,
    UnavailableRetrievalCachePurger,
)
from app.features.documents.adapters.outbound.deletion.graphiti import (
    DriverGraphitiEpisodeRemover,
    UnavailableGraphitiEpisodeRemover,
)
from app.features.documents.adapters.outbound.deletion.idempotency import (
    RedisIdempotencyRecordPurger,
)
from app.features.documents.adapters.outbound.deletion.storage import (
    StorageOriginalObjectRemover,
    UnavailableOriginalObjectRemover,
)
from app.features.documents.adapters.outbound.deletion.tombstone import (
    AuditLogDeletionTombstoneStore,
)
from app.features.documents.adapters.outbound.postgres.deletion_repository import (
    PostgresDocumentDeletionRepository,
)
from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_queue import (
    RetrievalFeedbackQueueQuery,
)
from app.features.documents.adapters.outbound.postgres.retrieval_feedback_service import (
    RetrievalFeedbackService,
)
from app.features.documents.application.commands.delete_document import (
    DeletionPolicyGate,
    DocumentDeletionService,
)
from app.features.documents.application.commands.upload_document import DocumentCommandService
from app.features.documents.application.queries.documents import DocumentQueryService
from app.platform.config import get_settings
from app.platform.db.postgres import get_postgres_db, independent_session
from app.platform.db.redis import get_redis
from app.platform.http.same_origin import has_same_origin
from app.platform.resilience.rate_limit.adapters.redis.throttle import RateLimitService
from app.utils import ForbiddenException, InfrastructureException, NotFoundException
from app.utils.storage import StorageService

if TYPE_CHECKING:
    from app.capabilities.ai.generation import TextGenerator
    from app.features.documents.application.access_audit import DocumentAccessAuditRecorder
    from app.platform.config.settings import Settings


async def get_document_repository(
    session: Annotated[AsyncSession, Depends(get_postgres_db)],
) -> DocumentRepository:
    return DocumentRepository(session)


def _get_document_llm() -> BaseChatModel:
    # Deliberately NOT called at dependency-resolution time. Constructing the
    # model provider client while the caller is still unauthenticated lets its
    # failure (missing package, bad key) surface as a 500 that masks the 401
    # the request had already earned — FastAPI resolves a path operation's
    # dependencies as a set and answers with whichever raised first.
    return build_chat_model(
        model_name=None,
        temperature=0.1,
        implementation="generic",
    )


async def get_document_command_service(
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    request: Request,
) -> DocumentCommandService:
    object_store: StorageService | None = getattr(request.app.state, "object_store", None)
    if object_store is None:
        settings: Settings = get_settings()
        if settings.S3_BUCKET_NAME:
            object_store: StorageService = StorageService.from_settings(settings=settings)
    recorder = getattr(getattr(request.app.state, "evidence_service", None), "audit_recorder", None)
    return DocumentCommandService(
        repo=repo,
        object_store=object_store,
        audit_recorder=cast("DocumentAccessAuditRecorder | None", recorder),
    )


async def get_document_query_service(
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    redis: Annotated[Redis, Depends(dependency=get_redis)],
    request: Request,
) -> DocumentQueryService:
    # The context grader rides the optional text-generation seam the lifespan
    # provisions. Absence (generation disabled) stays `None`: the service keeps
    # grading on its legacy inline path, so this injection never raises.
    grader = cast("TextGenerator | None", getattr(request.app.state, "text_generator", None))
    recorder = getattr(getattr(request.app.state, "evidence_service", None), "audit_recorder", None)
    return DocumentQueryService(
        repo=repo,
        llm_factory=_get_document_llm,
        redis=redis,
        graphiti=getattr(request.app.state, "graphiti", None),
        grader=grader,
        audit_recorder=cast("DocumentAccessAuditRecorder | None", recorder),
        # The compile-once retrieval engine (mount-retrieval-graph 4.x): the
        # ask endpoints serve through it. Absence (provisioning degraded at
        # lifespan) stays ``None`` and the service fails closed with a typed
        # unavailability — it never falls back to another answering path.
        retrieval_engine=getattr(request.app.state, "retrieval_engine", None),
    )


async def get_document_deletion_service(
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    request: Request,
) -> DocumentDeletionService:
    """Compose the D1 deletion machinery behind its policy gate (harden 7.2).

    Composition is deliberately inert: the service checks the gate BEFORE any
    store or remover is touched. A missing approval returns the typed
    ``deletion_policy_not_approved`` refusal even while a
    backend is degraded — the refusal must not depend on infrastructure
    availability. Adapters are wired from the request's provisioned state; a
    backend the lifespan degraded to ``None`` composes the matching typed
    ``Unavailable*`` adapter, so an approved gate fails the sequence with a
    feature error instead of an untyped 500.
    """
    settings = get_settings()
    state = request.app.state
    redis_client = getattr(state, "redis", None)
    object_store = getattr(state, "object_store", None)
    neo4j_driver = getattr(getattr(state, "graphiti", None), "driver", None)
    neo4j_driver = getattr(neo4j_driver, "client", None)
    recorder = getattr(getattr(state, "evidence_service", None), "audit_recorder", None)
    return DocumentDeletionService(
        policy_gate=DeletionPolicyGate.from_settings(settings),
        repository=PostgresDocumentDeletionRepository(repo),
        tombstones=AuditLogDeletionTombstoneStore(
            recorder=build_audit_recorder(repo.session),
            reader=build_audit_reader(repo.session),
        ),
        original_remover=(
            StorageOriginalObjectRemover(object_store)
            if object_store is not None
            else UnavailableOriginalObjectRemover()
        ),
        episode_remover=(
            DriverGraphitiEpisodeRemover(
                neo4j_driver,
                database=settings.NEO4J_DATABASE,
            )
            if neo4j_driver is not None
            else UnavailableGraphitiEpisodeRemover()
        ),
        cache_purger=(
            RedisRetrievalCachePurger(redis_client)
            if redis_client is not None
            else UnavailableRetrievalCachePurger()
        ),
        idempotency_purger=RedisIdempotencyRecordPurger(
            db_engine=getattr(state, "db_engine", None),
            redis=redis_client,
        ),
        access_audit=cast("DocumentAccessAuditRecorder | None", recorder),
    )


async def get_retrieval_feedback_service(
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> RetrievalFeedbackService:
    """Compose append-only feedback capture and review on the request transaction."""
    return RetrievalFeedbackService(
        recorder=build_audit_recorder(repo.session),
        reader=build_audit_reader(repo.session),
        session=repo.session,
    )


def get_retrieval_feedback_queue_query(
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> RetrievalFeedbackQueueQuery:
    """Compose the gated read model with the deployment cursor-signing key."""
    settings = get_settings()
    return RetrievalFeedbackQueueQuery(
        session=repo.session,
        cursor_secret=settings.OAUTH_STATE_SECRET.get_secret_value().encode("utf-8"),
        console_enabled=settings.RETRIEVAL_FEEDBACK_CONSOLE_ENABLED,
    )


async def get_current_user_id(context: CurrentAuthorizationContext) -> str:
    return context.user_id


async def get_document_session_factory_ws(
    websocket: WebSocket,
) -> async_sessionmaker[AsyncSession]:
    """Return the session maker for WebSocket-scoped work.

    A WebSocket dependency cannot borrow the request-scoped session returned
    by ``get_postgres_db``: that dependency's cleanup runs only when the
    socket closes, so every open socket would pin a pool connection for the
    lifetime of its conversation.
    """
    return websocket.app.state.db_session_local


async def get_document_session_factory(
    request: Request,
) -> async_sessionmaker[AsyncSession]:
    """Return the lifespan-owned session maker without opening a transaction."""
    return request.app.state.db_session_local


async def _tenant_document_ids(repo: DocumentRepository, tenant_id: str) -> tuple[str, ...]:
    """Load the tenant's complete document allowlist from the repository."""
    result = await repo.list_document_ids_for_tenant(tenant_id=tenant_id)
    if isinstance(result, Failure):
        message = "Unable to resolve tenant document capability"
        raise InfrastructureException(message)
    return result.unwrap()


async def _tenant_document_ids_from_factory(
    session_factory: async_sessionmaker[AsyncSession], tenant_id: str
) -> tuple[str, ...]:
    """Load the tenant capability in a session that closes before returning.

    WebSocket handlers outlive any request scope, so the lookup owns and
    releases its own connection instead of holding one across the session.
    """
    async with independent_session(session_factory) as session:
        return await _tenant_document_ids(DocumentRepository(session), tenant_id)


async def get_document_authorization(
    context: CurrentAuthorizationContext,
    session_factory: Annotated[
        async_sessionmaker[AsyncSession], Depends(get_document_session_factory)
    ],
) -> AuthorizationContext:
    """Expose a complete server-derived capability to document handlers.

    The request's document IDs are only filters.  The capability itself comes
    from a tenant-scoped SQL query, so forged IDs can never widen authority.
    """
    thread_id = context.thread_id or f"http:{context.session_id or context.user_id}"
    async with independent_session(session_factory) as session:
        allowed_doc_ids = await _tenant_document_ids(DocumentRepository(session), context.tenant_id)
    return context.for_thread(thread_id).model_copy(
        update={"allowed_doc_ids": allowed_doc_ids},
    )


async def get_stream_document_authorization(
    context: CurrentAuthorizationContext,
    session: Annotated[AsyncSession, Depends(get_postgres_db, scope="function")],
) -> AuthorizationContext:
    """Finish the allowlist transaction before sending any streaming response."""
    thread_id = context.thread_id or f"http:{context.session_id or context.user_id}"
    return context.for_thread(thread_id).model_copy(
        update={
            "allowed_doc_ids": await _tenant_document_ids(
                DocumentRepository(session), context.tenant_id
            )
        }
    )


async def get_document_authorization_ws(
    websocket: WebSocket,
    context: WebSocketAuthorizationContext,
    session_factory: Annotated[
        async_sessionmaker[AsyncSession], Depends(get_document_session_factory_ws)
    ],
) -> AuthorizationContext:
    """WebSocket twin of ``get_document_authorization``.

    Derives the same server capability, but only through WebSocket-safe
    dependencies: the HTTP authorization context is unreachable from a WS
    handshake because HTTPBearer and ``Request`` cannot execute in a
    WebSocket dependency graph. The capability query runs in a short-lived
    session so a streaming socket never holds a database connection.
    """
    thread_id = (
        str(websocket.path_params.get("thread_id") or "")
        or f"ws:{context.session_id or context.user_id}"
    )
    return context.for_thread(thread_id).model_copy(
        update={
            "allowed_doc_ids": await _tenant_document_ids_from_factory(
                session_factory, context.tenant_id
            )
        },
    )


DocumentCommandServiceDep = Annotated[DocumentCommandService, Depends(get_document_command_service)]
DocumentQueryServiceDep = Annotated[DocumentQueryService, Depends(get_document_query_service)]
DocumentDeletionServiceDep = Annotated[
    DocumentDeletionService, Depends(get_document_deletion_service)
]
RetrievalFeedbackServiceDep = Annotated[
    RetrievalFeedbackService,
    Depends(get_retrieval_feedback_service),
]
RetrievalFeedbackQueueQueryDep = Annotated[
    RetrievalFeedbackQueueQuery,
    Depends(get_retrieval_feedback_queue_query),
]
UserIdDep = Annotated[str, Depends(get_current_user_id)]
StreamDocumentAuthorizationDep = Annotated[
    AuthorizationContext, Depends(get_stream_document_authorization)
]
DocumentAuthorizationDep = Annotated[AuthorizationContext, Depends(get_document_authorization)]
DocumentAuthorizationWsDep = Annotated[AuthorizationContext, Depends(get_document_authorization_ws)]


async def limit_retrieval_feedback_queue(
    request: Request,
    authorization: DocumentAuthorizationDep,
) -> None:
    """Hide the opt-in read surface and charge one shared quota per tenant."""
    if not get_settings().RETRIEVAL_FEEDBACK_CONSOLE_ENABLED:
        resource = "Retrieval feedback console"
        raise NotFoundException(resource)

    limiter = RateLimitService(request.app.state.redis)
    await limiter.check_limit(
        identifier=f"retrieval-feedback-queue:tenant:{authorization.tenant_id}",
        burst=30,
        rate=30,
        period_seconds=60,
    )


async def require_retrieval_feedback_console_origin(request: Request) -> None:
    """Apply the console CSRF marker while preserving flag-off API compatibility."""
    if not get_settings().RETRIEVAL_FEEDBACK_CONSOLE_ENABLED:
        return
    if not has_same_origin(request) or not request.headers.get("x-agent-console", "").strip():
        raise ForbiddenException(detail="A same-origin console request is required")
