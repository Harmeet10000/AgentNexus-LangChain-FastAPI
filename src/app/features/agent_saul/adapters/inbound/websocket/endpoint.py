"""Agent Saul WebSocket streaming endpoint (WS /agent-saul/ws/{thread_id}).

The WS transport scope of the agent-saul router. The handler owns only the
connection lifecycle — accept, first-frame validation, and structured error
emission — and delegates the entire session to AgentSaulService. It registers
itself on the shared ``router`` object from the HTTP module so the feature
keeps one URL prefix and tag set.
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from fastapi import WebSocket, WebSocketDisconnect

from app.features.agent_saul.adapters.inbound.http.dependencies import (
    AgentSaulDepsWsAnnotated,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    AgentSaulWebSocketSecurityContextAnnotated,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    DocumentContentSourceWsDep,  # noqa: TC001 — FastAPI resolves endpoint annotations at runtime
    make_transcript_repository_factory,
)
from app.features.agent_saul.adapters.inbound.http.dto import (
    WSErrorFrame,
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
from app.features.agent_saul.application.ports.session_transport import (
    SessionTransportSecurityViolationError,
)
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

if TYPE_CHECKING:
    from app.features.agent_saul.application.dto import ResumeCommand, StartSessionCommand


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
    """
    WebSocket session lifecycle:

      1. Accept connection.
      2. Receive first frame — MUST be WSStartMessage.
      3. Delegate entirely to AgentSaulService.run_session().
      4. Service owns the inner loop: streaming → HITL → resume → streaming.
      5. On WSDoneFrame or exception: close with appropriate code.

    The router never calls graph methods directly.
    """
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

    async def _handle_ws_session() -> None:
        security_service = websocket.app.state.websocket_security
        await websocket.accept()
        await security_service.register_connection(security_context, websocket)
        raw = await security_service.receive_json(websocket, security_context)
        first_msg = ws_inbound_adapter.validate_python(raw)

        # First frame protocol: a ``start`` starts a turn (new or existing
        # thread); a ``resume`` is the reconnect-resume claim (§6) for a
        # thread paused in a HITL interrupt. Anything else is refused.
        start_command: StartSessionCommand | None = None
        first_resume: ResumeCommand | None = None
        if isinstance(first_msg, WSStartMessage):
            start_command = to_start_command(first_msg)
            if start_command.thread_id and start_command.thread_id != thread_id:
                await security_service.send_json(
                    websocket,
                    WSErrorFrame(
                        node=None,
                        code="THREAD_ID_MISMATCH",
                        message="thread_id in URL and message body do not match",
                        retryable=False,
                    ).model_dump(),
                    security_context,
                )
                await websocket.close(code=4001)
                return
        elif isinstance(first_msg, WSResumeMessage):
            first_resume = to_resume_command(first_msg)
            if first_resume.thread_id != thread_id:
                await security_service.send_json(
                    websocket,
                    WSErrorFrame(
                        node=None,
                        code="THREAD_ID_MISMATCH",
                        message="thread_id in URL and message body do not match",
                        retryable=False,
                    ).model_dump(),
                    security_context,
                )
                await websocket.close(code=4001)
                return
        else:
            await security_service.send_json(
                websocket,
                WSErrorFrame(
                    node=None,
                    code="INVALID_FIRST_FRAME",
                    message=f"Expected 'start' or 'resume' message, got '{first_msg.type}'",
                    retryable=False,
                ).model_dump(),
                security_context,
            )
            await websocket.close(code=4000)
            return

        log.info(
            "saul_ws_session_started",
            doc_id=start_command.doc_id if start_command is not None else None,
            reconnect_resume=first_resume is not None,
        )
        transport = WebSocketSessionTransport(websocket, security_service, security_context)
        service = AgentSaulService(
            graph=deps.graph,
            redis=deps.redis,
            context=context,
            transport=transport,
            transcript_repository_factory=make_transcript_repository_factory(deps.session_factory),
            document_source=document_source,
            live_authorization_reader=AuthLiveAuthorizationReader(tenant_membership_service),
        )
        await service.run_session(
            start=start_command,
            first_resume=first_resume,
            thread_id=thread_id,
            user_id=security_context.user_id,
        )

    try:
        await _handle_ws_session()
    except (WebSocketSecurityViolation, SessionTransportSecurityViolationError) as exc:
        security_service = websocket.app.state.websocket_security
        violation = (
            exc.__cause__ if isinstance(exc, SessionTransportSecurityViolationError) else exc
        )
        if isinstance(violation, WebSocketSecurityViolation):
            await security_service.close_with_violation(websocket, violation)

    except WebSocketDisconnect as exc:
        log.info("saul_ws_disconnected", code=exc.code)

    except ValidationException as exc:
        log.warning("saul_ws_validation_error", error=str(exc))
        with suppress(Exception):
            await websocket.app.state.websocket_security.send_json(
                websocket,
                WSErrorFrame(
                    node=None,
                    code=ErrorCode.VALIDATION_ERROR,
                    message=str(exc),
                    retryable=False,
                ).model_dump(),
                security_context,
            )
        await websocket.close(code=4002)

    except Exception as exc:
        log.exception("saul_ws_unhandled_error", error=str(exc))
        with suppress(Exception):
            await websocket.app.state.websocket_security.send_json(
                websocket,
                WSErrorFrame(
                    node=None,
                    code="INTERNAL_ERROR",
                    message="An unexpected error occurred",
                    retryable=True,
                ).model_dump(),
                security_context,
            )
        await websocket.close(code=1011)
    finally:
        with suppress(Exception):
            await websocket.app.state.websocket_security.unregister_connection(security_context)
