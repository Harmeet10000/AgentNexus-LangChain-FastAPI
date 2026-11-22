"""WebSocket adapter for the application ``SessionTransport`` port.

Owns the socket, the security envelope, wire parsing, and frame presentation.
The application service sees only ``SessionCommand`` / ``SessionEvent``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ValidationError

from app.features.agent_saul.adapters.inbound.http.dto import (
    frame_for_event,
    to_session_command,
    ws_inbound_adapter,
)
from app.features.agent_saul.application.ports.session_transport import (
    InvalidInboundFrameError,
    SessionTransportIdleTimeoutError,
    SessionTransportSecurityViolationError,
)
from app.features.auth.adapters.outbound.security.websocket import (
    WebSocketIdleTimeout,
    WebSocketSecurityViolation,
)

if TYPE_CHECKING:
    from fastapi import WebSocket

    from app.features.agent_saul.application.dto import SessionCommand, SessionEvent
    from app.features.auth.adapters.outbound.security.websocket import (
        WebSocketSecurityContext,
        WebSocketSecurityService,
    )


class WebSocketSessionTransport:
    """One session's WebSocket, behind the application transport port."""

    def __init__(
        self,
        websocket: WebSocket,
        security: WebSocketSecurityService,
        context: WebSocketSecurityContext,
    ) -> None:
        self._websocket = websocket
        self._security = security
        self._context = context

    async def send_event(self, event: SessionEvent) -> None:
        frame = frame_for_event(event)
        await self._security.send_json(self._websocket, frame.model_dump(), self._context)

    async def receive_command(self) -> SessionCommand:
        try:
            raw = await self._security.receive_json(self._websocket, self._context)
        except WebSocketIdleTimeout as exc:
            raise SessionTransportIdleTimeoutError from exc
        except WebSocketSecurityViolation as exc:
            raise SessionTransportSecurityViolationError from exc
        try:
            message = ws_inbound_adapter.validate_python(raw)
        except ValidationError as exc:
            raise InvalidInboundFrameError(error_count=exc.error_count()) from exc
        return to_session_command(message)
