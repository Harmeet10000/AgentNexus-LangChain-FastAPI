"""Session transport port: the application's only view of the live connection.

The service emits ``SessionEvent`` values and awaits ``SessionCommand`` values.
An adapter (the WebSocket transport) owns framing, security, and parsing; the
application never imports a transport module or touches a socket.
"""

from typing import Protocol

from app.features.agent_saul.application.dto import SessionCommand, SessionEvent


class SessionTransportSecurityViolationError(Exception):
    """Transport security rejected the session connection."""


class SessionTransportIdleTimeoutError(Exception):
    """No inbound frame arrived within the transport's idle window."""


class InvalidInboundFrameError(Exception):
    """The received payload did not parse into any known session command."""

    def __init__(self, *, error_count: int) -> None:
        super().__init__(f"{error_count} validation error(s)")
        self.error_count = error_count


class SessionTransport(Protocol):
    """Duplex command/event channel for one session."""

    async def send_event(self, event: SessionEvent) -> None:
        """Deliver one application event to the connected client."""
        ...

    async def receive_command(self) -> SessionCommand:
        """Await the next client command, raising ``InvalidInboundFrameError`` when
        the payload is unparseable."""
        ...
