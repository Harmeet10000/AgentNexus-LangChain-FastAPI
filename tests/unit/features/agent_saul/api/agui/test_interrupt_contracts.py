"""Stable interrupt identities and schema-driven resume validation."""

from types import SimpleNamespace
from typing import TypedDict

import pytest
from jsonschema import validate
from jsonschema.exceptions import ValidationError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.features.agent_saul.adapters.inbound.http.dto import WSResumeMessage
from app.features.agent_saul.application.dto import InterruptResumeAnswer
from app.features.agent_saul.application.interrupts import (
    ClarificationResponse,
    HumanReviewResponse,
    OcrReuploadResponse,
    PlanApprovalResponse,
    public_interrupt_id,
    resolve_resume_answers,
    response_schema,
)
from app.features.agent_saul.domain.state import HITLInterruptType

_THREAD = "thread-a"


@pytest.mark.parametrize(
    ("kind", "model", "valid", "invalid"),
    [
        (
            HITLInterruptType.PLAN_APPROVAL,
            PlanApprovalResponse,
            {"action": "approve"},
            {"action": "modify"},
        ),
        (
            HITLInterruptType.HUMAN_REVIEW_REQUIRED,
            HumanReviewResponse,
            {"action": "approve", "overrides": []},
            {"action": "approve", "secret": "rejected"},
        ),
        (
            HITLInterruptType.CLARIFICATION_NEEDED,
            ClarificationResponse,
            {"feedback": "More context"},
            {"feedback": ""},
        ),
        (
            HITLInterruptType.OCR_REUPLOAD,
            OcrReuploadResponse,
            {"feedback": "I will re-upload"},
            {"feedback": "I will re-upload", "path": "/private"},
        ),
    ],
)
def test_published_schema_and_validator_share_typed_response(kind, model, valid, invalid):
    schema = response_schema(kind)
    assert schema["type"] == "object"
    validate(valid, schema)
    assert model.model_validate(valid)
    with pytest.raises(ValidationError):
        validate(invalid, schema)
    with pytest.raises(ValueError):
        model.model_validate(invalid)


def test_native_interrupt_identity_is_restart_stable_and_d3_fallback_is_deterministic():
    assert public_interrupt_id(
        _THREAD, checkpoint_step=9, interrupt_index=0, native_id="lg-23"
    ) == public_interrupt_id(_THREAD, checkpoint_step=9, interrupt_index=99, native_id="lg-23")
    assert public_interrupt_id(
        _THREAD, checkpoint_step=9, interrupt_index=1, native_id=None
    ) == public_interrupt_id(_THREAD, checkpoint_step=9, interrupt_index=1, native_id=None)
    assert public_interrupt_id(
        _THREAD, checkpoint_step=9, interrupt_index=1, native_id=None
    ) != public_interrupt_id(_THREAD, checkpoint_step=9, interrupt_index=2, native_id=None)


def test_resume_requires_the_complete_current_id_set_and_rejects_replay_or_foreign_ids():
    pending = [
        SimpleNamespace(id="native-1", value={"type": "plan_approval"}),
        SimpleNamespace(id="native-2", value={"type": "clarification_needed"}),
    ]
    ids = [
        public_interrupt_id(_THREAD, checkpoint_step=4, interrupt_index=i, native_id=item.id)
        for i, item in enumerate(pending)
    ]
    answers = (
        InterruptResumeAnswer(interrupt_id=ids[0], value={"action": "approve"}),
        InterruptResumeAnswer(interrupt_id=ids[1], value={"feedback": "More context"}),
    )
    resolved = resolve_resume_answers(_THREAD, 4, pending, answers)
    assert [item[1] for item in resolved] == ["native-1", "native-2"]
    assert resolved[0][2] == {"action": "approve"}
    assert resolved[1][2] == {"feedback": "More context"}

    for refused in (
        answers[:1],
        (InterruptResumeAnswer(interrupt_id="foreign", value={"feedback": "x"}),),
        (InterruptResumeAnswer(interrupt_id=ids[0], value={"action": "approve"}),) * 2,
    ):
        with pytest.raises(ValueError):
            resolve_resume_answers(_THREAD, 4, pending, refused)

    with pytest.raises(ValueError):
        resolve_resume_answers(
            _THREAD,
            4,
            pending,
            (
                answers[0],
                InterruptResumeAnswer(interrupt_id=ids[1], value={"feedback": ""}),
            ),
        )


def test_review_override_boundary_is_strict_but_domain_model_is_legacy_permissive():
    from app.features.agent_saul.domain.state import ReviewOverride

    legacy = {
        "clause_id": "clause-1",
        "original_label": "high",
        "override_label": "low",
        "reason_code": "reviewed",
        "legacy_note": "kept for compatibility",
    }
    assert ReviewOverride.model_validate(legacy).legacy_note == "kept for compatibility"
    ws_resume = WSResumeMessage(thread_id="thread-a", action="approve", overrides=[legacy])
    assert ws_resume.overrides is not None
    assert ws_resume.overrides[0].legacy_note == "kept for compatibility"
    typed_override = {
        key: legacy[key] for key in ("clause_id", "original_label", "override_label", "reason_code")
    }
    assert (
        HumanReviewResponse.model_validate({"action": "approve", "overrides": [typed_override]})
        .overrides[0]
        .clause_id
        == "clause-1"
    )
    with pytest.raises(ValueError):
        HumanReviewResponse.model_validate(
            {"action": "approve", "overrides": [{**legacy, "unexpected": True}]}
        )


class _CheckpointState(TypedDict, total=False):
    prompt: str
    answer: str


async def test_disconnect_pause_resumes_from_a_saved_checkpoint():
    def ask_human(state: _CheckpointState) -> _CheckpointState:
        answer = interrupt(
            {"type": "clarification_needed", "question": state["prompt"], "message": "Clarify"}
        )
        return {"answer": answer["feedback"]}

    builder = StateGraph(_CheckpointState)
    builder.add_node("ask_human", ask_human)
    builder.add_edge(START, "ask_human")
    builder.add_edge("ask_human", END)
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": _THREAD}}

    first_graph = builder.compile(checkpointer=checkpointer)
    await first_graph.ainvoke({"prompt": "What should be clarified?"}, config)
    saved = await first_graph.aget_state(config)
    assert saved.tasks
    pending = list(saved.tasks[0].interrupts)
    assert len(pending) == 1
    native_interrupt = pending[0]
    checkpoint_step = int(saved.metadata["step"])
    public_id = public_interrupt_id(
        _THREAD,
        checkpoint_step=checkpoint_step,
        interrupt_index=0,
        native_id=native_interrupt.id,
    )
    (resolved,) = resolve_resume_answers(
        _THREAD,
        checkpoint_step,
        pending,
        (InterruptResumeAnswer(interrupt_id=public_id, value={"feedback": "More context"}),),
    )

    # A fresh graph object represents a client reconnect after the first
    # response was dropped; it reads the pause from the persisted checkpointer.
    resumed_graph = builder.compile(checkpointer=checkpointer)
    resumed_snapshot = await resumed_graph.aget_state(config)
    assert resumed_snapshot.tasks
    assert resumed_snapshot.tasks[0].interrupts[0].id == native_interrupt.id
    kind, native_id, value = resolved
    assert kind == HITLInterruptType.CLARIFICATION_NEEDED
    assert native_id == native_interrupt.id
    result = await resumed_graph.ainvoke(Command(resume={native_id: value}), config)
    assert result["answer"] == "More context"
