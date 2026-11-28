"""Encode projected execution facts as the established WebSocket frames."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

from app.features.agent_saul.adapters.inbound.http.dto import (
    WSDoneFrame,
    WSErrorFrame,
    WSHITLInterruptFrame,
    WSNodeEndFrame,
    WSNodeStartFrame,
    WSPongFrame,
    WSStateUpdateFrame,
    WSTokenFrame,
)
from app.features.agent_saul.application.dto import ErrorEvent, PongEvent
from app.features.agent_saul.application.projection.events import (
    InterruptOpened,
    RunTerminal,
    StatePatch,
    StatusChanged,
    StepFinished,
    StepStarted,
    SubagentFinished,
    SubagentStarted,
    TokenDelta,
)

if TYPE_CHECKING:
    from app.features.agent_saul.adapters.inbound.http.dto import WSOutbound
    from app.features.agent_saul.application.dto import SessionEvent
    from app.features.agent_saul.application.projection.events import ProjectionEvent


def frame_for_projection(event: ProjectionEvent) -> WSOutbound | None:
    """Keep the legacy frame shapes and omit facts with no legacy frame."""
    if isinstance(event, TokenDelta):
        return WSTokenFrame(node=event.node, token=event.token)
    if isinstance(event, StepStarted):
        return WSNodeStartFrame(node=event.node, step=event.step, status=event.status)
    if isinstance(event, StepFinished):
        return WSNodeEndFrame(node=event.node, step=event.step, output_keys=event.output_keys)
    if isinstance(event, StatusChanged):
        return WSStateUpdateFrame(
            status=event.status,
            step=event.step,
            total_steps=event.total_steps,
        )
    if isinstance(event, InterruptOpened):
        return WSHITLInterruptFrame(
            thread_id=event.thread_id,
            interrupt_type=event.interrupt_type,
            payload=event.payload,
            message=event.message,
        )
    if isinstance(event, RunTerminal):
        return WSDoneFrame(
            thread_id=event.thread_id,
            summary=event.summary,
            self_reviewed=event.self_reviewed,
            reviewer_id=event.reviewer_id,
            reviewer_role=event.reviewer_role,
        )
    if isinstance(event, StatePatch | SubagentStarted | SubagentFinished):
        return None
    assert_never(event)


def frame_for_event(event: SessionEvent) -> WSOutbound | None:
    """Apply the connection-only messages before encoding execution facts."""
    if isinstance(event, ErrorEvent):
        return WSErrorFrame(
            node=event.node,
            code=event.code,
            message=event.message,
            retryable=event.retryable,
        )
    if isinstance(event, PongEvent):
        return WSPongFrame()
    return frame_for_projection(event)
