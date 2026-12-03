"""Authenticated v2 Agent Saul runs over AG-UI SSE."""

import hmac
import json
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request, Response
from pydantic import ValidationError
from redis.exceptions import RedisError
from returns.result import Failure, Success

from app.features.agent_saul.adapters.inbound.agui.dependencies import (
    admit_console_bootstrap,
    admit_console_origin,
    admit_console_read,
)
from app.features.agent_saul.adapters.inbound.agui.dto import (
    ConsoleBootstrap,
    ConsoleInterrupt,
    ConsoleInterruptPage,
    ConsolePrimaryDocument,
    RunAgentInput,
)
from app.features.agent_saul.adapters.inbound.agui.stream import RunEventSourceResponse, SSERunSink
from app.features.agent_saul.adapters.inbound.http.dependencies import (
    AgentSaulDepsAnnotated,
    DocumentContentSourceDep,
    make_agent_saul_service,
)
from app.features.agent_saul.application.dto import (
    ErrorEvent,
    InterruptResumeAnswer,
    ResumeCommand,
    StartSessionCommand,
)
from app.features.agent_saul.application.runtime import (
    SaulThreadContext,
    agent_saul_runtime_available,
)
from app.features.agent_saul.application.thread_lock import ThreadLock
from app.features.agent_saul.domain.errors import (
    AgentSaulInfrastructureError,
    AgentSaulRunAlreadyActiveError,
    AgentSaulValidationError,
)
from app.features.auth.adapters.inbound.http.dependencies import (
    CurrentAuthorizationContext,
    TenantMembershipServiceDep,
)
from app.features.documents.adapters.inbound.http.dependencies import StreamDocumentAuthorizationDep
from app.platform.config import get_settings
from app.platform.http.result.render import APIResponse, render_result

if TYPE_CHECKING:
    from app.features.agent_saul.domain.errors import AgentSaulError

router = APIRouter(prefix="/agent-saul/agui", tags=["agent-saul"])


def _console_identity_epoch(authorization: CurrentAuthorizationContext) -> str:
    """Return a keyed, non-reversible epoch for the live principal context."""
    session_epoch = authorization.claims.sid or authorization.claims.jti
    identity_material = json.dumps(
        [
            authorization.user_id,
            authorization.tenant_id,
            authorization.role_revision,
            authorization.claims.authz_revision,
            session_epoch,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode()
    key = get_settings().JWT_SECRET_KEY.get_secret_value().encode()
    return hmac.new(key, b"agent-console-identity-v1\0" + identity_material, sha256).hexdigest()


@router.get(
    "/bootstrap",
    dependencies=[Depends(admit_console_bootstrap)],
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def console_bootstrap(
    request: Request,
    authorization: CurrentAuthorizationContext,
    response: Response,
) -> APIResponse[ConsoleBootstrap]:
    """Project an opaque identity epoch and coarse run capability fact."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Vary"] = "Cookie, Authorization, X-Tenant-Id"
    return render_result(
        Success(
            ConsoleBootstrap(
                identity_epoch=_console_identity_epoch(authorization),
                new_reviews_available=agent_saul_runtime_available(request.app.state),
            )
        ),
        response,
    )


def _thread_context(
    thread_id: str, authorization: StreamDocumentAuthorizationDep
) -> SaulThreadContext:
    return SaulThreadContext(
        user_id=authorization.user_id,
        tenant_id=authorization.tenant_id,
        thread_id=thread_id,
        legal_roles=authorization.legal_roles,
        self_review_allowed=authorization.self_review_allowed,
        role_revision=authorization.role_revision,
        allowed_doc_ids=authorization.allowed_doc_ids,
        allowed_operations=authorization.allowed_operations,
        capabilities=authorization.capabilities,
    )


@router.get(
    "/sessions/{thread_id}/interrupts",
    dependencies=[Depends(admit_console_read)],
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
)
async def read_console_interrupts(
    thread_id: UUID,
    response: Response,
    *,
    authorization: StreamDocumentAuthorizationDep,
    deps: AgentSaulDepsAnnotated,
    document_source: DocumentContentSourceDep,
    tenant_membership_service: TenantMembershipServiceDep,
) -> APIResponse[ConsoleInterruptPage]:
    """Read current decision controls without acquiring a lease or starting a run."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie, Authorization, X-Tenant-Id"
    context = _thread_context(str(thread_id), authorization)
    service = make_agent_saul_service(
        deps=deps,
        context=context,
        sink=SSERunSink(context.thread_id, str(uuid4())),
        document_source=document_source,
        tenant_membership_service=tenant_membership_service,
        cancel_on_abort=True,
    )
    result = await service.read_current_session_review()
    if isinstance(result, Failure):
        safe_error = result.failure().model_copy(
            update={"message": "The current decision could not be loaded.", "details": None}
        )
        return render_result(Failure(safe_error), response)
    review = result.unwrap()
    return render_result(
        Success(
            ConsoleInterruptPage(
                interrupts=tuple(ConsoleInterrupt.from_event(event) for event in review.interrupts),
                primary_document=(
                    ConsolePrimaryDocument(
                        document_id=review.primary_document_id,
                        readiness_status=(review.primary_document_readiness or "unavailable"),
                    )
                    if review.primary_document_id is not None
                    else None
                ),
            )
        ),
        response,
    )


@router.post(
    "/runs",
    dependencies=[Depends(admit_console_origin)],
    response_model=APIResponse[None],
    include_in_schema=get_settings().AGENT_CONSOLE_ENABLED,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Ordered AG-UI events"}},
)
async def run_agent(
    request: RunAgentInput,
    response: Response,
    *,
    authorization: StreamDocumentAuthorizationDep,
    deps: AgentSaulDepsAnnotated,
    document_source: DocumentContentSourceDep,
    tenant_membership_service: TenantMembershipServiceDep,
) -> RunEventSourceResponse | APIResponse[Any]:
    try:
        command = request.to_command()
    except ValidationError:
        error = AgentSaulValidationError(message="The run request is invalid.")
        return render_result(Failure(error), response)
    thread_id = str(command.thread_id)
    context = _thread_context(thread_id, authorization)
    sink = SSERunSink(thread_id, str(request.run_id))
    service = make_agent_saul_service(
        deps=deps,
        context=context,
        sink=sink,
        document_source=document_source,
        tenant_membership_service=tenant_membership_service,
        cancel_on_abort=True,
    )
    if command.resume:
        resume = ResumeCommand(
            thread_id=thread_id,
            interrupt_answers=tuple(
                InterruptResumeAnswer(
                    interrupt_id=answer.interrupt_id,
                    value=answer.value,
                )
                for answer in command.resume
            ),
        )
        initial = await service.prepare_resume()
        if isinstance(initial, Failure):
            error = initial.failure().model_copy(
                update={"details": None, "message": "The requested run could not resume."}
            )
            return render_result(Failure(error), response)

        async def resume_run() -> bool:
            return await service.resume_run(resume)

        return RunEventSourceResponse(sink, initial.unwrap(), resume_run)

    scope, message = command.state, command.user_message
    if scope is None or message is None:
        return render_result(
            Failure(AgentSaulValidationError(message="A scoped user message is required")),
            response,
        )
    authorized_scope = authorization.narrow_document_ids(scope.allowed_doc_ids)
    if not authorized_scope:
        return render_result(
            Failure(AgentSaulValidationError(message="An authorized document scope is required")),
            response,
        )
    primary = (
        scope.primary_doc_id if scope.primary_doc_id in authorized_scope else authorized_scope[0]
    )
    start = StartSessionCommand(
        thread_id=thread_id,
        doc_id=primary,
        primary_doc_id=primary,
        allowed_doc_ids=list(authorized_scope),
        user_query=message.content,
    )
    initial = await service.prepare_run(start)
    if isinstance(initial, Failure):
        # Keep content-source details out of this endpoint's error envelope.
        error = initial.failure().model_copy(
            update={"details": None, "message": "The requested run could not start."}
        )
        return render_result(Failure(error), response)

    identity = sha256(f"{context.tenant_id}/{thread_id}/{message.id}".encode()).hexdigest()
    duplicate_lock = ThreadLock(deps.redis, f"agui:{identity}")

    async def run() -> bool:
        if not await duplicate_lock.acquire():
            error: AgentSaulError = AgentSaulRunAlreadyActiveError(
                message="A matching run is already active"
            )
            try:
                await deps.redis.ping()
            except RedisError:
                error = AgentSaulInfrastructureError(message="Run persistence is unavailable")
            await sink.emit(
                ErrorEvent(
                    node=None,
                    code=error.code.value,
                    message=error.message,
                    retryable=error.retryable,
                )
            )
            return False
        try:
            return await service.start_run(start)
        finally:
            await duplicate_lock.release()

    return RunEventSourceResponse(sink, initial.unwrap(), run)
