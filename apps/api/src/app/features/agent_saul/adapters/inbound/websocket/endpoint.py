"""Agent Saul WebSocket streaming endpoint (WS /agent-saul/ws/{thread_id}).

The WS transport scope of the agent-saul router. The handler owns only the
connection lifecycle, wire validation and the wait for a reply between runs.
AgentSaulService drives each start or resume phase. It registers
itself on the shared ``router`` object from the HTTP module so the feature
keeps one URL prefix and tag set.
"""

from __future__ import annotations

from contextlib import suppress

from fastapi import WebSocket, WebSocketDisconnect

from app.features.agent_saul.adapters.inbound.http.dependencies import (
    AgentSaulDepsWsAnnotated,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    AgentSaulWebSocketSecurityContextAnnotated,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    DocumentContentSourceWsDep,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    make_transcript_cancellation_uow_factory,
    make_transcript_repository_factory,
)
from app.features.agent_saul.adapters.inbound.http.dto import (
    WSResumeMessage,
    WSStartMessage,
    to_resume_command,
    to_start_command,
    ws_inbound_adapter,
)
from app.features.agent_saul.adapters.inbound.http.router import router
from app.features.agent_saul.adapters.inbound.websocket.session_transport import (
    WebSocketSessionTransport,
)
from app.features.agent_saul.adapters.outbound.auth.live_authorization import (
    AuthLiveAuthorizationReader,
)
from app.features.agent_saul.application.dto import ErrorEvent, ResumeCommand, StartSessionCommand
from app.features.agent_saul.application.ports.sink import RunCloseReason
from app.features.agent_saul.application.runtime import SaulThreadContext
from app.features.agent_saul.application.service import AgentSaulService
from app.features.auth.adapters.inbound.http.dependencies import (
    TenantMembershipServiceDep,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    WebSocketAuthorizationContext,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
)
from app.features.auth.adapters.outbound.security.websocket import (
    WebSocketSecurityViolation,
)
from app.features.documents.adapters.inbound.http.dependencies import (
    DocumentAuthorizationWsDep,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
)
from app.platform.observability.logging import logger
from app.utils import ErrorCode, ValidationException

_TRANSIENT_PROVIDER_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _is_transient_provider_error(error: BaseException) -> bool:
    """Recognise retryable model-service outages without naming one vendor.

    Provider SDKs do not share an exception type: some expose ``status_code``,
    others expose ``code``, and wrapped clients put the useful error in a cause
    chain. Walk that chain and use status metadata first, with a narrow message
    fallback for SDKs such as Gemini that only expose ``503 UNAVAILABLE`` in
    their string representation.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attribute in ("status_code", "http_status", "code"):
            value = getattr(current, attribute, None)
            if isinstance(value, int) and value in _TRANSIENT_PROVIDER_STATUS_CODES:
                return True
        message = str(current).lower()
        if any(
            marker in message
            for marker in (
                "503 unavailable",
                "service unavailable",
                "temporarily unavailable",
                "high demand",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


@router.websocket("/ws/{thread_id}")
async def saul_ws_endpoint(  # noqa: PLR0915, PLR0917 — connection lifecycle is intentionally explicit
    websocket: WebSocket,
    thread_id: str,
    deps: AgentSaulDepsWsAnnotated,
    security_context: AgentSaulWebSocketSecurityContextAnnotated,
    authorization: WebSocketAuthorizationContext,
    document_authorization: DocumentAuthorizationWsDep,
    document_source: DocumentContentSourceWsDep,
    tenant_membership_service: TenantMembershipServiceDep,
) -> None:
    """Drive multiple chat turns and resume phases on one authenticated socket."""
    # ONE thread-context construction: identity and correlation are built
    # here (runtime.SaulThreadContext) and consumed by logs and the service.
    context = SaulThreadContext(
        user_id=authorization.user_id,
        thread_id=thread_id,
        tenant_id=authorization.tenant_id,
        legal_roles=authorization.legal_roles,
        self_review_allowed=authorization.self_review_allowed,
        role_revision=authorization.role_revision,
        allowed_doc_ids=document_authorization.allowed_doc_ids,
        allowed_operations=authorization.allowed_operations,
        capabilities=authorization.capabilities,
    )
    # The security dependency intentionally only authenticates the token. Bind
    # the live tenant before registering presence/audit events.
    security_context = security_context.model_copy(update={"tenant_id": authorization.tenant_id})
    log = logger.bind(
        user_id=context.user_id,
        thread_id=context.thread_id,
        correlation_id=context.correlation_id,
    )

    security_service = websocket.app.state.websocket_security
    transport = WebSocketSessionTransport(websocket, security_service, security_context)

    async def _handle_ws_session() -> None:
        await websocket.accept()
        await transport.presence(True)
        raw = await security_service.receive_json(websocket, security_context)
        first_msg = ws_inbound_adapter.validate_python(raw)

        # First frame protocol: a ``start`` starts a turn (new or existing
        # thread); a ``resume`` is the reconnect-resume claim (§6) for a
        # thread paused in a HITL interrupt. Anything else is refused.
        if isinstance(first_msg, WSStartMessage):
            command = to_start_command(first_msg)
        elif isinstance(first_msg, WSResumeMessage):
            command = to_resume_command(first_msg)
        else:
            await transport.emit(
                ErrorEvent(
                    node=None,
                    code="INVALID_FIRST_FRAME",
                    message=f"Expected 'start' or 'resume' message, got '{first_msg.type}'",
                    retryable=False,
                )
            )
            await transport.close(RunCloseReason.INVALID_FIRST_COMMAND)
            return
        if (
            isinstance(command, ResumeCommand) or command.thread_id
        ) and command.thread_id != thread_id:
            await transport.emit(
                ErrorEvent(
                    node=None,
                    code="THREAD_ID_MISMATCH",
                    message="thread_id in URL and message body do not match",
                    retryable=False,
                )
            )
            await transport.close(RunCloseReason.THREAD_MISMATCH)
            return

        log.info(
            "saul_ws_session_started",
            doc_id=command.doc_id if isinstance(command, StartSessionCommand) else None,
            reconnect_resume=isinstance(command, ResumeCommand),
        )
        service = AgentSaulService(
            graph=deps.graph,
            redis=deps.redis,
            context=context,
            sink=transport,
            transcript_repository_factory=make_transcript_repository_factory(deps.session_factory),
            transcript_cancellation_uow_factory=make_transcript_cancellation_uow_factory(
                deps.session_factory
            ),
            document_source=document_source,
            live_authorization_reader=AuthLiveAuthorizationReader(tenant_membership_service),
        )
        async with service.run_scope() as active:
            if active is None:
                return
            if isinstance(command, StartSessionCommand):
                paused = await service.start_run(command, active=active)
            else:
                paused = await service.resume_run(command, active=active)
            while True:
                while paused:
                    reply = await transport.wait_for_resume(thread_id)
                    if reply is None:
                        return
                    paused = await service.resume_run(reply, active=active)

                next_turn = await transport.wait_for_next_turn(thread_id)
                if next_turn is None:
                    return
                log.info("saul_ws_turn_received")
                paused = await service.start_run(next_turn, active=active)

    try:
        await _handle_ws_session()
    except WebSocketSecurityViolation as exc:
        await security_service.close_with_violation(websocket, exc)

    except WebSocketDisconnect as exc:
        log.info("saul_ws_disconnected", code=exc.code)

    except ValidationException as exc:
        log.warning("saul_ws_validation_error", error=str(exc))
        with suppress(Exception):
            await transport.emit(
                ErrorEvent(
                    node=None,
                    code=ErrorCode.VALIDATION_ERROR,
                    message=str(exc),
                    retryable=False,
                ),
            )
        await transport.close(RunCloseReason.VALIDATION_ERROR)

    except Exception as exc:
        log.exception("saul_ws_unhandled_error", error=str(exc))
        with suppress(Exception):
            await transport.emit(
                ErrorEvent(
                    node=None,
                    code=(
                        "MODEL_PROVIDER_UNAVAILABLE"
                        if _is_transient_provider_error(exc)
                        else "INTERNAL_ERROR"
                    ),
                    message=(
                        "The model provider is temporarily unavailable; retry this run"
                        if _is_transient_provider_error(exc)
                        else "An unexpected error occurred"
                    ),
                    retryable=True,
                ),
            )
        await transport.close(RunCloseReason.INTERNAL_ERROR)
    finally:
        with suppress(Exception):
            await transport.presence(False)
