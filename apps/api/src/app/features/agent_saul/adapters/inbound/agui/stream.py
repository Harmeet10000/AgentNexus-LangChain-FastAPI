"""A bounded, request-owned SSE stream for one Agent Saul execution phase."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, override

import anyio
from ag_ui.core import BaseEvent, RunErrorEvent
from sse_starlette import EventSourceResponse, JSONServerSentEvent, ServerSentEvent

from app.features.agent_saul.adapters.inbound.agui.encoder import RunEncoder
from app.features.agent_saul.application.dto import ErrorEvent, PongEvent
from app.features.agent_saul.application.observability import record_stream_abort
from app.features.agent_saul.application.ports.sink import RunConsumerOverflowError
from app.features.agent_saul.domain.errors import AgentSaulCode
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from starlette.types import Receive, Scope, Send

    from app.features.agent_saul.application.dto import SessionEvent
    from app.features.agent_saul.application.ports.sink import RunCloseReason
    from app.features.agent_saul.application.projection.events import StatePatch


class SSERunSink:
    """Bound the queued frames and stop the producer if the client stops reading."""

    presence = None

    def __init__(
        self,
        thread_id: str,
        run_id: str,
        *,
        buffer_size: int = 24,
        stall_seconds: float = 5,
    ) -> None:
        self._encoder = RunEncoder(thread_id, run_id)
        self._send, self._receive = anyio.create_memory_object_stream[BaseEvent](buffer_size)
        self._stall_seconds = stall_seconds
        self._producer: asyncio.Task[None] | None = None
        self._terminal: tuple[BaseEvent, ...] = ()

    async def close(self, _reason: RunCloseReason, /) -> None:
        await self._send.aclose()

    async def _enqueue(self, event: BaseEvent) -> None:
        try:
            with anyio.fail_after(self._stall_seconds):
                await self._send.send(event)
        except TimeoutError as exc:
            record_stream_abort("consumer_overflow")
            raise RunConsumerOverflowError from exc

    async def emit(self, event: SessionEvent) -> None:
        if self._terminal:
            return
        if isinstance(event, PongEvent):
            return
        if isinstance(event, ErrorEvent):
            # The original legacy message may carry document or provider detail.
            encoded = self._encoder.failure(event.code, "The Agent Saul run could not continue.")
        else:
            encoded = self._encoder.encode(event)
        for frame in encoded:
            if frame.type.value in {"RUN_FINISHED", "RUN_ERROR"}:
                self._terminal = (frame,)
            else:
                await self._enqueue(frame)

    def _sse(self, event: BaseEvent) -> JSONServerSentEvent:
        return JSONServerSentEvent(
            event.model_dump(mode="json", by_alias=True)
            | {"runId": self._encoder.run_id, "threadId": self._encoder.thread_id},
            sep="\n",
        )

    async def _produce(self, run: Callable[[], Awaitable[bool]]) -> None:
        async with self._send:
            try:
                await run()
                terminal = self._terminal or self._encoder.failure(
                    AgentSaulCode.GRAPH_FAILED.value, "The Agent Saul run could not continue."
                )
                for event in terminal:
                    await self._enqueue(event)
            except RunConsumerOverflowError:
                # _enqueue already records the bounded overflow reason.
                logger.bind(thread_id=self._encoder.thread_id).warning("saul_sse_consumer_stalled")
            except asyncio.CancelledError:
                logger.bind(thread_id=self._encoder.thread_id).info("saul_sse_run_cancelled")
                raise
            except Exception as exc:  # noqa: BLE001 — convert post-start run failures to safe wire errors
                exc.add_note(f"thread_id={self._encoder.thread_id}, operation=saul_sse_run")
                logger.bind(
                    thread_id=self._encoder.thread_id, error_type=type(exc).__name__
                ).warning("saul_sse_run_failed")
                with suppress(RunConsumerOverflowError):
                    # A terminal completion may be pending when later cleanup fails.
                    # Replace that pending result with a single safe failure.
                    for event in self._encoder.failure(
                        AgentSaulCode.GRAPH_FAILED.value, "The Agent Saul run could not continue."
                    ) or (
                        RunErrorEvent(
                            code=AgentSaulCode.GRAPH_FAILED.value,
                            message="The Agent Saul run could not continue.",
                        ),
                    ):
                        await self._enqueue(event)

    async def events(
        self, initial: StatePatch, run: Callable[[], Awaitable[bool]]
    ) -> AsyncIterator[JSONServerSentEvent]:
        for event in self._encoder.start(initial):
            yield self._sse(event)
        # The ASGI sender has accepted RUN_STARTED before graph work or lease
        # acquisition can begin. The response owns this producer until exit.
        self._producer = asyncio.create_task(self._produce(run), name="saul-sse-run")
        async for frame in self._receive:
            yield self._sse(frame)

    async def stop(self) -> None:
        if self._producer is not None and not self._producer.done():
            record_stream_abort("client_cancelled")
            self._producer.cancel()
            with anyio.CancelScope(shield=True), suppress(asyncio.CancelledError):
                await self._producer
        await self._receive.aclose()


class RunEventSourceResponse(EventSourceResponse):
    def __init__(
        self,
        sink: SSERunSink,
        initial: StatePatch,
        run: Callable[[], Awaitable[bool]],
        *,
        ping_seconds: int = 15,
        send_seconds: float = 10,
    ) -> None:
        self._sink = sink
        super().__init__(
            sink.events(initial, run),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            ping=ping_seconds,
            # @ag-ui/client's SSE parser frames on literal ``\n\n`` and does
            # not normalize the spec-valid CRLF separator emitted by the
            # sse-starlette default. Keep these frames LF-delimited so each
            # JSON event reaches the client independently.
            sep="\n",
            ping_message_factory=lambda: ServerSentEvent(comment="ping", sep="\n"),
            send_timeout=send_seconds,
        )

    @override
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._sink.stop()
