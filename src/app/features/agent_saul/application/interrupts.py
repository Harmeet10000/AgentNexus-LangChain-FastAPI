"""Typed, allowlisted Agent Saul interrupt contracts shared by both transports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from app.features.agent_saul.domain.state import HITLInterruptType, PlanActionType, ReviewOverride

if TYPE_CHECKING:
    from app.features.agent_saul.application.dto import InterruptResumeAnswer


class PlanStepResponse(BaseModel, frozen=True, extra="forbid"):
    """The full plan step required by the graph, with only two editable fields."""

    step_id: str = Field(min_length=1, max_length=128)
    action: PlanActionType
    description: str = Field(min_length=1, max_length=4096)
    input_keys: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        default_factory=list, max_length=32
    )
    depends_on: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        default_factory=list, max_length=32
    )


class PlanApprovalResponse(BaseModel, frozen=True, extra="forbid"):
    model_config = {
        "json_schema_extra": {
            "allOf": [
                {
                    "if": {"properties": {"action": {"const": "modify"}}, "required": ["action"]},
                    "then": {"required": ["modified_plan"]},
                }
            ]
        }
    }

    action: Literal["approve", "reject", "modify"]
    feedback: str | None = Field(default=None, min_length=1, max_length=8192)
    modified_plan: list[PlanStepResponse] | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def require_modified_plan(self) -> PlanApprovalResponse:
        if self.action == "modify" and not self.modified_plan:
            message = "modified_plan is required for modify"
            raise ValueError(message)
        if self.action == "reject" and not self.feedback:
            message = "feedback is required for reject"
            raise ValueError(message)
        return self


class PlanContextStep(BaseModel, frozen=True, extra="forbid"):
    step_id: str = Field(alias="stepId", min_length=1, max_length=128)
    action: PlanActionType
    description: str = Field(min_length=1, max_length=4096)
    input_keys: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        alias="inputKeys", max_length=32
    )
    depends_on: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        alias="dependsOn", max_length=32
    )


class PlanDecisionContext(BaseModel, frozen=True, extra="forbid"):
    type: Literal["plan_approval"] = "plan_approval"
    plan_id: str = Field(alias="planId", min_length=1, max_length=64)
    version: Literal[1] = 1
    editable_fields: tuple[Literal["action", "description"], ...] = Field(
        alias="editableFields", default=("action", "description")
    )
    steps: tuple[PlanContextStep, ...] = Field(min_length=1, max_length=64)


class EvidenceHandleReference(BaseModel, frozen=True, extra="forbid"):
    evidence_id: str = Field(alias="evidenceId", min_length=1, max_length=128)


class FindingDecisionContext(BaseModel, frozen=True, extra="forbid"):
    finding_id: str = Field(alias="findingId", min_length=1, max_length=128)
    category: Literal["risk", "compliance", "claim_ledger"]
    clause_id: str | None = Field(alias="clauseId", default=None, max_length=128)
    original_label: str = Field(alias="originalLabel", min_length=1, max_length=64)
    support_status: str = Field(alias="supportStatus", min_length=1, max_length=32)
    evidence_handles: tuple[EvidenceHandleReference, ...] = Field(
        alias="evidenceHandles", max_length=8
    )
    allowed_override_outcomes: tuple[str, ...] = Field(
        alias="allowedOverrideOutcomes", min_length=1, max_length=8
    )
    reason_required: Literal[True] = Field(alias="reasonRequired", default=True)
    reason_min_length: Literal[1] = Field(alias="reasonMinLength", default=1)
    reason_max_length: Literal[128] = Field(alias="reasonMaxLength", default=128)


class HumanReviewDecisionContext(BaseModel, frozen=True, extra="forbid"):
    type: Literal["human_review_required"] = "human_review_required"
    findings: tuple[FindingDecisionContext, ...] = Field(max_length=64)
    allowed_actions: tuple[Literal["approve", "reject"], ...] = Field(
        alias="allowedActions", default=("approve", "reject")
    )
    comment_max_length: Literal[2048] = Field(alias="commentMaxLength", default=2048)


class ClarificationDecisionContext(BaseModel, frozen=True, extra="forbid"):
    type: Literal["clarification_needed"] = "clarification_needed"
    question: str = Field(max_length=4096)
    response_max_length: Literal[4096] = Field(alias="responseMaxLength", default=4096)


class OcrHandoffDecisionContext(BaseModel, frozen=True, extra="forbid"):
    type: Literal["ocr_reupload"] = "ocr_reupload"
    operation: Literal["replace_document_source"] = "replace_document_source"
    destination: None = None


type DecisionContext = (
    PlanDecisionContext
    | HumanReviewDecisionContext
    | ClarificationDecisionContext
    | OcrHandoffDecisionContext
)


class AgentReviewOverride(BaseModel, frozen=True, extra="forbid"):
    finding_id: str | None = Field(default=None, min_length=1, max_length=128)
    clause_id: str = Field(min_length=1, max_length=128)
    original_label: str = Field(min_length=1, max_length=64)
    override_label: Literal[
        "low",
        "medium",
        "high",
        "critical",
        "compliant",
        "non_compliant",
        "not_assessable",
        "supported",
        "partial",
        "contradicted",
        "unsupported",
    ]
    reason_code: str = Field(min_length=1, max_length=128)
    comment: str | None = Field(default=None, max_length=2048)


class HumanReviewResponse(BaseModel, frozen=True, extra="forbid"):
    action: Literal["approve", "reject"]
    feedback: str | None = Field(default=None, min_length=1, max_length=8192)
    overrides: list[AgentReviewOverride] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def require_rejection_feedback(self) -> HumanReviewResponse:
        if self.action == "reject" and not self.feedback:
            message = "feedback is required for reject"
            raise ValueError(message)
        return self


class ClarificationResponse(BaseModel, frozen=True, extra="forbid"):
    feedback: str = Field(min_length=1, max_length=4096)


class OcrReuploadResponse(BaseModel, frozen=True, extra="forbid"):
    feedback: str = Field(min_length=1, max_length=4096)


_RESPONSE_MODELS: dict[HITLInterruptType, type[BaseModel]] = {
    HITLInterruptType.PLAN_APPROVAL: PlanApprovalResponse,
    HITLInterruptType.HUMAN_REVIEW_REQUIRED: HumanReviewResponse,
    HITLInterruptType.CLARIFICATION_NEEDED: ClarificationResponse,
    HITLInterruptType.OCR_REUPLOAD: OcrReuploadResponse,
}

_METADATA: dict[HITLInterruptType, dict[str, str]] = {
    HITLInterruptType.PLAN_APPROVAL: {"ui": "plan_review"},
    HITLInterruptType.HUMAN_REVIEW_REQUIRED: {"ui": "finding_review"},
    HITLInterruptType.CLARIFICATION_NEEDED: {"ui": "clarification"},
    HITLInterruptType.OCR_REUPLOAD: {"ui": "ocr_reupload"},
}


def _field(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _bounded_id(value: object, limit: int = 128) -> str | None:
    if not isinstance(value, str) or not value or len(value) > limit:
        return None
    return value


def _text_list(value: object, *, limit: int = 32) -> list[str] | None:
    if not isinstance(value, list) or len(value) > limit:
        return None
    values: list[str] = []
    for item in value:
        bounded = _bounded_id(item)
        if bounded is None:
            return None
        values.append(bounded)
    return values


def _plan_context_step(raw_step: object) -> PlanContextStep | None:
    step_id = _bounded_id(_field(raw_step, "step_id"))
    action = _field(raw_step, "action")
    description = _field(raw_step, "description")
    input_keys = _text_list(_field(raw_step, "input_keys") or [])
    depends_on = _text_list(_field(raw_step, "depends_on") or [])
    allowed_actions = {member.value: member for member in PlanActionType}
    action_type = allowed_actions.get(action) if isinstance(action, str) else None
    if step_id is None or action_type is None:
        return None
    if not isinstance(description, str) or not 0 < len(description) <= 4096:
        return None
    if input_keys is None or depends_on is None:
        return None
    return PlanContextStep(
        stepId=step_id,
        action=action_type,
        description=description,
        inputKeys=input_keys,
        dependsOn=depends_on,
    )


def _plan_context(payload: dict[str, object]) -> PlanDecisionContext:
    raw_steps = payload.get("plan")
    steps: list[PlanContextStep] = []
    if isinstance(raw_steps, list) and 1 <= len(raw_steps) <= 64:
        for raw_step in raw_steps:
            step = _plan_context_step(raw_step)
            if step is None:
                steps = []
                break
            steps.append(step)
    canonical = [step.model_dump(mode="json", by_alias=True) for step in steps]
    identity = sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()[:32]
    return PlanDecisionContext(planId=f"plan_{identity}", steps=tuple(steps))


def _evidence_handles(value: object) -> tuple[EvidenceHandleReference, ...]:
    if not isinstance(value, list):
        return ()
    handles = []
    for raw in value[:8]:
        evidence_id = _bounded_id(_field(raw, "evidence_id"))
        if evidence_id is not None:
            handles.append(EvidenceHandleReference(evidenceId=evidence_id))
    return tuple(handles)


def _review_finding(
    raw: object,
    *,
    category: Literal["risk", "compliance", "claim_ledger"],
    id_field: str,
    label_field: str,
    outcomes: tuple[str, ...],
) -> FindingDecisionContext | None:
    source_finding_id = _bounded_id(_field(raw, id_field), limit=115)
    if source_finding_id is None:
        return None
    finding_id = f"{category}:{source_finding_id}"
    label = _field(raw, label_field)
    if isinstance(label, bool):
        original_label = "compliant" if label else "non_compliant"
    elif isinstance(label, str):
        original_label = label[:64]
    else:
        original_label = "not_assessable"
    status = _field(raw, "support_status") or "not_assessable"
    if not isinstance(status, str):
        status = "not_assessable"
    return FindingDecisionContext(
        findingId=finding_id,
        category=category,
        clauseId=_bounded_id(_field(raw, "clause_id")),
        originalLabel=original_label,
        supportStatus=status[:32],
        evidenceHandles=_evidence_handles(_field(raw, "evidence_refs")),
        allowedOverrideOutcomes=outcomes,
    )


def _human_review_context(state: Mapping[str, object]) -> HumanReviewDecisionContext:
    findings: list[FindingDecisionContext] = []
    sources = (
        ("risk_analysis", "risk", "risk_id", "label", ("low", "medium", "high", "critical")),
        (
            "compliance_result",
            "compliance",
            "finding_id",
            "is_compliant",
            ("compliant", "non_compliant", "not_assessable"),
        ),
    )
    for source_key, category, id_field, label_field, outcomes in sources:
        raw_findings = _field(state.get(source_key), "findings") or []
        if not isinstance(raw_findings, list):
            continue
        for raw_finding in raw_findings:
            finding = _review_finding(
                raw_finding,
                category=category,
                id_field=id_field,
                label_field=label_field,
                outcomes=outcomes,
            )
            if finding is not None:
                findings.append(finding)
            if len(findings) >= 64:
                break
        if len(findings) >= 64:
            break
    raw_ledger = state.get("claim_ledger", [])
    if isinstance(raw_ledger, list):
        for raw_entry in raw_ledger[: 64 - len(findings)]:
            evidence_ids = _field(raw_entry, "evidence_ids")
            finding = _review_finding(
                {
                    "claim_id": _field(raw_entry, "claim_id"),
                    "support_status": _field(raw_entry, "support_status"),
                    "clause_id": _field(raw_entry, "claim_id"),
                    "evidence_refs": (
                        [{"evidence_id": evidence_id} for evidence_id in evidence_ids[:8]]
                        if isinstance(evidence_ids, list)
                        else []
                    ),
                },
                category="claim_ledger",
                id_field="claim_id",
                label_field="support_status",
                outcomes=("supported", "partial", "contradicted", "unsupported", "not_assessable"),
            )
            if finding is not None:
                findings.append(finding)
    return HumanReviewDecisionContext(findings=tuple(findings))


def _validate_review_override_context(
    response: dict[str, object], state: Mapping[str, object] | None
) -> None:
    if state is None:
        return
    allowed = {
        finding.finding_id: set(finding.allowed_override_outcomes)
        for finding in _human_review_context(state).findings
    }
    seen: set[str] = set()
    overrides = response.get("overrides", [])
    if not isinstance(overrides, list):
        return
    for override in overrides:
        if not isinstance(override, dict):
            continue
        finding_id = override.get("finding_id")
        if finding_id is None:
            # Legacy AG-UI callers without a finding id retain the historical
            # typed payload behavior; the console always supplies this id.
            continue
        if not isinstance(finding_id, str) or finding_id not in allowed:
            message = "override finding id is not present in this review"
            raise ValueError(message)
        if finding_id in seen:
            message = "an override may appear only once per finding"
            raise ValueError(message)
        seen.add(finding_id)
        if override.get("override_label") not in allowed[finding_id]:
            message = "override outcome is not allowed for this finding"
            raise ValueError(message)


def decision_context(
    interrupt_type: HITLInterruptType,
    payload: dict[str, object],
    state: dict[str, object],
) -> DecisionContext:
    """Build a bounded allowlist; never copy arbitrary graph/checkpoint data."""
    if interrupt_type == HITLInterruptType.PLAN_APPROVAL:
        return _plan_context(payload)
    if interrupt_type == HITLInterruptType.HUMAN_REVIEW_REQUIRED:
        return _human_review_context(state)
    if interrupt_type == HITLInterruptType.CLARIFICATION_NEEDED:
        question = payload.get("message")
        return ClarificationDecisionContext(
            question=question[:4096] if isinstance(question, str) else "Clarification required"
        )
    return OcrHandoffDecisionContext()


def response_model(interrupt_type: HITLInterruptType) -> type[BaseModel]:
    """Return only a model explicitly supported by the console contract."""
    return _RESPONSE_MODELS[interrupt_type]


def response_schema(interrupt_type: HITLInterruptType) -> dict[str, object]:
    """Publish the exact JSON Schema used by resume validation."""
    return response_model(interrupt_type).model_json_schema(mode="validation")


def interrupt_metadata(interrupt_type: HITLInterruptType) -> dict[str, str]:
    """Return static, non-authoritative UI hints; never expose checkpoint data."""
    return dict(_METADATA[interrupt_type])


def public_interrupt_id(
    thread_id: str, *, checkpoint_step: int, interrupt_index: int, native_id: str | None
) -> str:
    """Use LangGraph's stable Interrupt.id; use D3's step/index fallback if absent."""
    identity = (
        f"{thread_id}\0langgraph-interrupt\0{native_id}"
        if native_id
        else f"{thread_id}\0{checkpoint_step}\0{interrupt_index}"
    )
    return "int_" + sha256(identity.encode()).hexdigest()[:40]


def validate_response(
    interrupt_type: HITLInterruptType,
    value: object,
    *,
    state: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate against the same model published in ``responseSchema``."""
    parsed = response_model(interrupt_type).model_validate(value)
    response = parsed.model_dump(mode="json", exclude_none=True)
    if interrupt_type == HITLInterruptType.HUMAN_REVIEW_REQUIRED:
        # Existing graph code accepts its permissive domain model. The public
        # boundary stays strict and omits server-derived contract identity.
        response["overrides"] = [
            ReviewOverride.model_validate(item).model_dump(mode="json", exclude_none=True)
            for item in response.get("overrides", [])
        ]
        _validate_review_override_context(response, state)
    return response


def resolve_resume_answers(
    thread_id: str,
    checkpoint_step: int,
    interrupts: list[object],
    answers: tuple[InterruptResumeAnswer, ...],
    *,
    state: Mapping[str, object] | None = None,
) -> list[tuple[HITLInterruptType, str | None, dict[str, object]]]:
    """Bind a complete answer set to the currently open native LangGraph interrupts."""
    expected: dict[str, tuple[HITLInterruptType, str | None]] = {}
    for index, interrupt in enumerate(interrupts):
        raw_value = (
            interrupt.get("value", interrupt)
            if isinstance(interrupt, dict)
            else getattr(interrupt, "value", None)
        )
        raw_id = (
            interrupt.get("id") if isinstance(interrupt, dict) else getattr(interrupt, "id", None)
        )
        if not isinstance(raw_value, dict):
            continue
        native_id = raw_id if isinstance(raw_id, str) and raw_id else None
        try:
            kind = HITLInterruptType(raw_value.get("type"))
        except ValueError:
            continue
        public_id = public_interrupt_id(
            thread_id,
            checkpoint_step=checkpoint_step,
            interrupt_index=index,
            native_id=native_id,
        )
        expected[public_id] = (kind, native_id)
    submitted_ids = [answer.interrupt_id for answer in answers]
    if not expected or set(submitted_ids) != set(expected) or len(submitted_ids) != len(expected):
        message = "resume answers do not match the current pause"
        raise ValueError(message)
    resolved: list[tuple[HITLInterruptType, str | None, dict[str, object]]] = []
    for answer in answers:
        kind, native_id = expected[answer.interrupt_id]
        resolved.append((kind, native_id, validate_response(kind, answer.value, state=state)))
    return resolved
