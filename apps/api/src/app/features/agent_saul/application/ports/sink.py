"""Transport-neutral output for an Agent Saul run."""

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Protocol

from app.features.agent_saul.application.dto import SessionEvent


class RunConsumerOverflowError(RuntimeError):
    """The bounded SSE queue exceeded its delivery deadline."""


class RunCloseReason(StrEnum):
    INVALID_FIRST_COMMAND = "invalid_first_command"
    THREAD_MISMATCH = "thread_mismatch"
    VALIDATION_ERROR = "validation_error"
    INTERNAL_ERROR = "internal_error"


class RunSink(Protocol):
    """Deliver run events and optionally track the peer's connection presence."""

    @property
    def presence(self) -> Callable[[bool], Awaitable[None]] | None: ...

    async def emit(self, event: SessionEvent) -> None: ...

    async def close(self, reason: RunCloseReason, /) -> None: ...
