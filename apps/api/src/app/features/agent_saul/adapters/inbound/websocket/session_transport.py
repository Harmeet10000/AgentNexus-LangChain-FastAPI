"""Adapt Agent Saul run events, replies and presence to the legacy socket."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ValidationError

from app.features.agent_saul.adapters.inbound.http.dto import (
    to_session_command,
    ws_inbound_adapter,
)
from app.features.agent_saul.adapters.inbound.websocket.encoder import frame_for_event
from app.features.agent_saul.application.dto import (
    ErrorEvent,
    PingCommand,
    PongEvent,
    ResumeCommand,
    StartSessionCommand,
)
from app.features.agent_saul.application.ports.sink import RunCloseReason
from app.features.auth.adapters.outbound.security.websocket import (
    WebSocketIdleTimeout,
)
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from fastapi import WebSocket

    from app.features.agent_saul.application.dto import SessionCommand, SessionEvent
    from app.features.auth.adapters.outbound.security.websocket import (
        WebSocketSecurityContext,
        WebSocketSecurityService,
    )


_CLOSE_CODES = {
    RunCloseReason.INVALID_FIRST_COMMAND: 4000,
    RunCloseReason.THREAD_MISMATCH: 4001,
    RunCloseReason.VALIDATION_ERROR: 4002,
    RunCloseReason.INTERNAL_ERROR: 1011,
}


class _PausedSocketIdleTimeoutError(Exception):
    """Preserve the legacy in-turn idle-timeout path through the 1011 handler."""


class _InvalidCommandError(Exception):
    def __init__(self, error_count: int) -> None:
        super().__init__(f"{error_count} validation error(s)")


class WebSocketSessionTransport:
    """One connection's wire encoding and security envelope."""

    def __init__(
        self,
        websocket: WebSocket,
        security: WebSocketSecurityService,
        context: WebSocketSecurityContext,
    ) -> None:
        self._websocket = websocket
        self._security = security
        self._context = context

    async def emit(self, event: SessionEvent) -> None:
        frame = frame_for_event(event)
        if frame is not None:
            await self._security.send_json(self._websocket, frame.model_dump(), self._context)

    async def close(self, reason: RunCloseReason) -> None:
        await self._websocket.close(code=_CLOSE_CODES[reason])

    async def presence(self, connected: bool) -> None:
        if connected:
            await self._security.register_connection(self._context, self._websocket)
        else:
            await self._security.unregister_connection(self._context)

    async def _receive_command(self) -> SessionCommand:
        try:
            raw = await self._security.receive_json(self._websocket, self._context)
        except WebSocketIdleTimeout as exc:
            raise _PausedSocketIdleTimeoutError from exc
        try:
            message = ws_inbound_adapter.validate_python(raw)
        except ValidationError as exc:
            raise _InvalidCommandError(exc.error_count()) from exc
        return to_session_command(message)

    async def wait_for_resume(self, thread_id: str) -> ResumeCommand | None:
        """Handle wire-level keepalives and parsing while the run remains paused."""
        while True:
            try:
                command = await self._receive_command()
            except _InvalidCommandError as exc:
                await self.emit(
                    ErrorEvent(
                        node=None,
                        code="INVALID_FRAME",
                        message=f"Frame parse error: {exc}",
                        retryable=True,
                    )
                )
                continue
            except (IndexError, ValueError, TypeError) as exc:
                logger.warning("saul_ws_receive_failed", error=str(exc), thread_id=thread_id)
                return None

            if isinstance(command, PingCommand):
                await self.emit(PongEvent())
                continue

            if not isinstance(command, ResumeCommand):
                await self.emit(
                    ErrorEvent(
                        node=None,
                        code="EXPECTED_RESUME",
                        message=f"Expected 'resume' message, got '{command.kind}'",
                        retryable=True,
                    )
                )
                continue

            if command.thread_id != thread_id:
                await self.emit(
                    ErrorEvent(
                        node=None,
                        code="THREAD_ID_MISMATCH",
                        message="Resume message thread_id does not match active session",
                        retryable=False,
                    )
                )
                return None

            return command

    async def wait_for_next_turn(self, thread_id: str) -> StartSessionCommand | None:
        """Wait for the next chat turn while preserving this socket session."""
        while True:
            try:
                command = await self._receive_command()
            except _InvalidCommandError as exc:
                await self.emit(
                    ErrorEvent(
                        node=None,
                        code="INVALID_FRAME",
                        message=f"Frame parse error: {exc}",
                        retryable=True,
                    )
                )
                continue
            except _PausedSocketIdleTimeoutError:
                logger.info("saul_ws_chat_idle_timeout", thread_id=thread_id)
                return None
            except (IndexError, ValueError, TypeError) as exc:
                logger.warning("saul_ws_receive_failed", error=str(exc), thread_id=thread_id)
                return None

            if isinstance(command, PingCommand):
                await self.emit(PongEvent())
                continue

            if not isinstance(command, StartSessionCommand):
                await self.emit(
                    ErrorEvent(
                        node=None,
                        code="EXPECTED_START",
                        message=f"Expected 'start' message, got '{command.kind}'",
                        retryable=True,
                    )
                )
                continue

            if command.thread_id is not None and command.thread_id != thread_id:
                await self.emit(
                    ErrorEvent(
                        node=None,
                        code="THREAD_ID_MISMATCH",
                        message="Start message thread_id does not match active session",
                        retryable=False,
                    )
                )
                return None

            return command
