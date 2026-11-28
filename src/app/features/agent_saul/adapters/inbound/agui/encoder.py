"""Encode the shared run projection as typed AG-UI 1.0 events."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never
from uuid import uuid4

from ag_ui.core import (
    ActivityDeltaEvent,
    ActivitySnapshotEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    RunFinishedSuccessOutcome,
    RunStartedEvent,
    StateDeltaEvent,
    StateSnapshotEvent,
    StepFinishedEvent,
    StepStartedEvent,
    SubagentErrorEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)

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
from app.features.agent_saul.domain.state import WorkflowStatus

if TYPE_CHECKING:
    from ag_ui.core import BaseEvent

    from app.features.agent_saul.application.projection.events import ProjectionEvent


def _pointer(key: str) -> str:
    return "/" + key.replace("~", "~0").replace("/", "~1")


def _safe_state(patch: StatePatch) -> dict[str, object]:
    return patch.model_dump(mode="json", exclude={"kind"}, exclude_none=True)


class RunEncoder:
    """Keep message identity, open steps and synchronized state for one run."""

    def __init__(self, thread_id: str, run_id: str) -> None:
        self.thread_id = thread_id
        self.run_id = run_id
        self._state: dict[str, object] = {
            "status": WorkflowStatus.INITIALIZED.value,
            "plan": [],
            "step": 0,
            "document_readiness": [],
        }
        self._steps: dict[str, tuple[str, int]] = {}
        self._message: tuple[str, str | None, str | None] | None = None
        self._terminal = False

    def start(self, initial: StatePatch) -> tuple[BaseEvent, ...]:
        self._state.update(_safe_state(initial))
        return (
            RunStartedEvent(thread_id=self.thread_id, run_id=self.run_id),
            StateSnapshotEvent(snapshot=self._state.copy()),
            ActivitySnapshotEvent(
                message_id=self.run_id,
                activity_type="agent_saul",
                content={"active": {}, "completed": []},
            ),
        )

    def _delta(self, changes: dict[str, object]) -> tuple[BaseEvent, ...]:
        patch = [
            {
                "op": "replace" if key in self._state else "add",
                "path": _pointer(key),
                "value": value,
            }
            for key, value in changes.items()
            if key not in self._state or self._state[key] != value
        ]
        self._state.update(changes)
        return (StateDeltaEvent.model_validate({"delta": patch}),) if patch else ()

    @staticmethod
    def _step_key(source_run_id: str | None, node: str, position: int) -> str:
        return source_run_id or f"{node}:{position}"

    def _step_closed(self, key: str, node: str, position: int) -> tuple[BaseEvent, ...]:
        details = {"stepId": key, "node": node, "position": position}
        return (
            StepFinishedEvent(step_name=key).model_copy(update=details),
            ActivityDeltaEvent.model_validate(
                {
                    "messageId": self.run_id,
                    "activityType": "agent_saul",
                    "patch": [
                        {"op": "remove", "path": "/active" + _pointer(key)},
                        {"op": "add", "path": "/completed/-", "value": key},
                    ],
                }
            ),
        )

    def _close_message(self) -> tuple[BaseEvent, ...]:
        if self._message is None:
            return ()
        message_id, _, subagent = self._message
        self._message = None
        return (TextMessageEndEvent(message_id=message_id, subagent_run_id=subagent),)

    def _finish(self, terminal: BaseEvent) -> tuple[BaseEvent, ...]:
        if self._terminal:
            return ()
        self._terminal = True
        closed = tuple(
            frame
            for key, (node, position) in self._steps.items()
            for frame in self._step_closed(key, node, position)
        )
        self._steps.clear()
        return (*self._close_message(), *closed, terminal)

    def failure(self, code: str, message: str) -> tuple[BaseEvent, ...]:
        return self._finish(RunErrorEvent(code=code, message=message))

    def _token(self, event: TokenDelta) -> tuple[BaseEvent, ...]:
        source = event.source_message_id or event.source_run_id
        subagent = event.subagent_run_id
        if self._message is None or self._message[1:] != (source, subagent):
            closed = self._close_message()
            message_id = str(uuid4())
            self._message = (message_id, source, subagent)
            opened = (
                TextMessageStartEvent(
                    message_id=message_id, role="assistant", subagent_run_id=subagent
                ),
            )
        else:
            message_id = self._message[0]
            closed, opened = (), ()
        return (
            *closed,
            *opened,
            TextMessageContentEvent(
                message_id=message_id, delta=event.token, subagent_run_id=subagent
            ),
        )

    def encode(self, event: ProjectionEvent) -> tuple[BaseEvent, ...]:
        if self._terminal:
            return ()
        if isinstance(event, TokenDelta):
            return self._token(event)
        if isinstance(event, StepStarted):
            position = max(1, event.step)
            key = self._step_key(event.source_run_id, event.node, position)
            if key in self._steps:
                return ()
            self._steps[key] = (event.node, position)
            details = {"stepId": key, "node": event.node, "position": position}
            return (
                StepStartedEvent(step_name=key).model_copy(update=details),
                ActivityDeltaEvent.model_validate(
                    {
                        "messageId": self.run_id,
                        "activityType": "agent_saul",
                        "patch": [
                            {"op": "add", "path": "/active" + _pointer(key), "value": event.node}
                        ],
                    }
                ),
                *self._delta({"step": event.step, "status": event.status.value}),
            )
        if isinstance(event, StepFinished):
            key = self._step_key(event.source_run_id, event.node, max(1, event.step))
            opened = self._steps.pop(key, None)
            closed = self._step_closed(key, *opened) if opened is not None else ()
            return (*closed, *self._delta({"status": event.status.value} if event.status else {}))
        if isinstance(event, StatePatch):
            return self._delta(_safe_state(event))
        if isinstance(event, StatusChanged):
            return self._delta(
                {"status": event.status.value, "step": event.step, "total_steps": event.total_steps}
            )
        if isinstance(event, InterruptOpened):
            return self._finish(
                RunFinishedEvent(
                    thread_id=self.thread_id,
                    run_id=self.run_id,
                    outcome=RunFinishedInterruptOutcome.model_validate(
                        {
                            "interrupts": [
                                {
                                    "id": event.interrupt_id,
                                    "reason": event.interrupt_type.value,
                                    "message": event.message,
                                    "responseSchema": event.response_schema,
                                    "metadata": {
                                        **event.metadata,
                                        **(
                                            {
                                                "decisionContext": event.decision_context.model_dump(
                                                    mode="json", by_alias=True
                                                )
                                            }
                                            if event.decision_context is not None
                                            else {}
                                        ),
                                    },
                                }
                            ]
                        }
                    ),
                )
            )
        if isinstance(event, SubagentStarted):
            return (
                SubagentStartedEvent(subagent_run_id=event.run_id, name=event.name).model_copy(
                    update={"subagentId": event.run_id, "parentRunId": event.parent_run_id}
                ),
            )
        if isinstance(event, SubagentFinished):
            message_closed = (
                self._close_message()
                if self._message is not None and self._message[2] == event.run_id
                else ()
            )
            details = {"subagentId": event.run_id, "parentRunId": event.parent_run_id}
            completion = (
                SubagentErrorEvent(
                    subagent_run_id=event.run_id,
                    code="SPECIALIST_FAILED",
                    message="Specialist work could not complete.",
                )
                if event.failed
                else SubagentFinishedEvent(subagent_run_id=event.run_id)
            )
            return (*message_closed, completion.model_copy(update=details))
        if isinstance(event, RunTerminal):
            return self._finish(
                RunFinishedEvent(
                    thread_id=self.thread_id,
                    run_id=self.run_id,
                    outcome=RunFinishedSuccessOutcome(),
                )
            )
        assert_never(event)
