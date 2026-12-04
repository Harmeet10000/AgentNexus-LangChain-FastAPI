"""
LegalAgentState: the single source of truth for Agent Saul's LangGraph runtime.

Design rules:
- All nodes are pure functions over this state.
- No hidden memory. No implicit mutation.
- Reducers declared via Annotated — last-write-wins for scalars,
  operator.add for append-only accumulation lists.
- schema_version guards the AsyncPostgresSaver hydration node against
  breaking replays when the TypedDict evolves.
"""

import operator
from collections.abc import Callable
from typing import Annotated, Any, Final, TypedDict, get_args, get_origin, get_type_hints

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.capabilities.ai.validation.schema import ValidationOutcome
from app.features.agent_saul.domain.budget import BudgetLedger
from app.features.agent_saul.domain.state import (
    AgentError,
    CitedEntity,
    ClaimLedgerEntry,
    ClauseSegment,
    ComplianceOutput,
    EvidenceRef,
    FinalReport,
    GroundingVerificationOutput,
    HumanReviewOutput,
    IngestionDocumentState,
    LegalRelationship,
    NormalizedDocument,
    OrchestratorAction,
    PlanStep,
    RiskAnalysisOutput,
    WorkflowStatus,
    initial_ingestion_state,
)

# ---------------------------------------------------------------------------
# State schema versioning — one constant governs writing and reading (D-5).
# Bump STATE_SCHEMA_VERSION in the same commit that changes LegalAgentState;
# extend hydrate_state so older recognised shapes upgrade deterministically.
# ---------------------------------------------------------------------------

STATE_SCHEMA_VERSION: Final[int] = 8

# Every predecessor from the pre-versioned shape through v7 has a deterministic
# adapter here: additive defaults plus the legacy document-scope and ingestion
# normalisation below.  Keep this registry explicit rather than deriving it
# from the current version: a numeric predecessor is not automatically
# loadable merely because it is less than the current version.  In particular,
# v7 is the last schema emitted before the current v8 writer and must remain
# resumable after this deployment.
_MIGRATABLE_STATE_SCHEMA_VERSIONS: Final[frozenset[int]] = frozenset({0, 1, 2, 3, 4, 5, 6, 7})

# States persisted before the schema_version field existed carry no key at
# all. Versions in _MIGRATABLE_STATE_SCHEMA_VERSIONS are accepted as
# recognised legacy shapes and backfilled with fields introduced by the
# planner replay, canonical-ingestion, and analysis-safety fixes. These
# changes share one persisted-state migration boundary so the service's
# legacy-resume path can safely upgrade the old planner checkpoint.
# Existing values always win — defaults only fill what is missing.
_LEGACY_STATE_DEFAULTS: dict[str, Any] = {
    "user_id": "",
    "thread_id": "",
    "correlation_id": "",
    "run_id": "",
    # ``checkpoint_id`` belongs to LangGraph's runtime configurable namespace,
    # not to application state.  v8 checkpoints may still contain the old
    # channel; ``hydrate_state`` maps it to this evidence-only channel and
    # removes the reserved key before the graph sees it.
    "evidence_checkpoint_id": None,
    "doc_id": "",
    "primary_doc_id": None,
    "allowed_doc_ids": [],
    "tenant_id": "",
    "legal_roles": [],
    "allowed_operations": [],
    "capabilities": [],
    "document_versions": [],
    "document_contracts": [],
    # Legacy checkpoints have no trustworthy tenant policy; fail closed.
    "self_review_allowed": False,
    "self_reviewed": False,
    "document_text": None,
    "canonical_segments": [],
    "canonical_structure_ready": False,
    "legacy_structure_fallback": False,
    "ingestion_state": [],
    "messages": [],
    "user_query": "",
    "qna_confidence": 0.0,
    "plan": [],
    "current_step": 0,
    "plan_approved": False,
    "plan_rejection_feedback": None,
    "orchestrator_action": None,
    "normalized_document": None,
    "segments": [],
    "extracted_entities": [],
    "relationships": [],
    "risk_analysis": None,
    "compliance_result": None,
    "grounding": None,
    "evidence_registry": {},
    "claim_ledger": [],
    "coverage": {},
    "evidence_policy": "mechanically_verified",
    "human_review": None,
    # Additive HITL escalation channel: pre-adoption checkpoints carry none.
    "pending_escalations": [],
    "final_report": None,
    "long_term_refs": [],
    "working_memory": {},
    "deep_research_results": None,
    "status": WorkflowStatus.INITIALIZED,
    "errors": [],
    "retry_count": 0,
    "permissions": {},
    "budget_ledger": BudgetLedger(),
}


class StateSchemaVersionError(ValueError):
    """Persisted agent state carries a schema version this runtime refuses."""


def hydrate_state(state: dict[str, Any]) -> dict[str, Any]:
    """Version-check persisted state before any reasoning step reads it.

    Matching version passes through unchanged; the recognised legacy shape
    (version 0 / 1 / missing key) is upgraded deterministically; anything else
    is refused with a typed error naming both versions. Pure — never mutates
    the input dict.
    """
    recorded = state.get("schema_version")
    # Validate the wire value before comparing or hashing it.  ``bool`` is an
    # ``int`` subclass and unhashable values (for example lists/dicts) would
    # otherwise either alias a valid version or leak a raw TypeError from set
    # membership.  ``None`` is the deliberately supported pre-versioned shape.
    if recorded is not None and (
        type(recorded) is not int
        or (recorded != STATE_SCHEMA_VERSION and recorded not in _MIGRATABLE_STATE_SCHEMA_VERSIONS)
    ):
        msg = (
            f"refusing agent state: recorded schema_version={recorded!r} "
            f"cannot be loaded by this runtime "
            f"(expected {STATE_SCHEMA_VERSION!r})"
        )
        raise StateSchemaVersionError(msg)
    # ``checkpoint_id`` was accidentally emitted as a state channel by an
    # earlier v8 writer.  LangGraph reserves that name for its runtime
    # configurable checkpoint identity, so keep old checkpoints readable but
    # never return the reserved/unknown key to a graph update.
    has_legacy_checkpoint_channel = "checkpoint_id" in state
    if (
        recorded == STATE_SCHEMA_VERSION
        and not isinstance(state.get("budget_ledger"), dict)
        and not has_legacy_checkpoint_channel
    ):
        return state
    migrated = {**_LEGACY_STATE_DEFAULTS, **state}
    legacy_checkpoint_id = migrated.pop("checkpoint_id", None)
    if "evidence_checkpoint_id" not in state and (
        isinstance(legacy_checkpoint_id, str) or legacy_checkpoint_id is None
    ):
        migrated["evidence_checkpoint_id"] = legacy_checkpoint_id
    # v0-v2 only carried one document. Preserve that checkpoint's exact scope
    # rather than treating an absent allowlist as unrestricted retrieval.
    legacy_doc_id = migrated.get("doc_id")
    allowed = migrated.get("allowed_doc_ids")
    if not isinstance(allowed, list) or not allowed:
        migrated["allowed_doc_ids"] = [legacy_doc_id] if legacy_doc_id else []
    if not migrated.get("primary_doc_id"):
        migrated["primary_doc_id"] = legacy_doc_id or (
            migrated["allowed_doc_ids"][0] if migrated["allowed_doc_ids"] else None
        )
    raw_ingestion = migrated.get("ingestion_state")
    if not isinstance(raw_ingestion, list) or not raw_ingestion:
        migrated["ingestion_state"] = initial_ingestion_state(migrated["allowed_doc_ids"])
    raw_budget = migrated.get("budget_ledger")
    if isinstance(raw_budget, dict):
        try:
            migrated["budget_ledger"] = BudgetLedger.model_validate(raw_budget)
        except ValueError:
            # An unreadable ledger is not a reason to grant fresh budget.
            migrated["budget_ledger"] = BudgetLedger(exhausted=True)
    return {**migrated, "schema_version": STATE_SCHEMA_VERSION}


def legacy_resume_update(state: dict[str, Any]) -> dict[str, Any]:
    """Build the v2 update sent before directly resuming a v1 interrupt."""
    hydrated = hydrate_state(dict(state))
    declared = get_type_hints(LegalAgentState, include_extras=True)
    reducer_channels = {
        key
        for key, annotation in declared.items()
        if get_origin(annotation) is Annotated
        and any(
            metadata is operator.add or getattr(metadata, "__name__", None) == "add_messages"
            for metadata in get_args(annotation)[1:]
        )
    }
    return {
        key: value
        for key, value in hydrated.items()
        if key in declared and key not in reducer_channels
    }


# ---------------------------------------------------------------------------
# LegalAgentState
#
# Reducers:
#   messages           → add_messages   (deduplicates by ID, handles trim)
#   segments           → merge_segments           (keyed by clause_id)
#   extracted_entities → merge_entities           (keyed by entity_id)
#   relationships      → merge_relationships      (keyed by edge_id)
#   errors             → operator.add   (append-only audit log)
#
# The three keyed reducers exist because operator.add is not idempotent:
# a retried or replayed Send re-appends its whole batch, so duplicates
# accumulate with no way to converge. Keyed merge keeps insertion order,
# updates an existing entry in place on a true replay (last-write-wins),
# and appends only genuinely-new identities. ``errors`` stays append-only:
# it is an audit trail where a replayed entry is an honest record, not a
# duplicate to collapse.
#
# All other fields: last-write-wins (standard LangGraph default).
# ---------------------------------------------------------------------------


def _merge_by_key[ItemT](key: Any) -> Callable[[list[ItemT], list[ItemT]], list[ItemT]]:
    """Build a LangGraph channel reducer that merges items by an identity key.

    Insertion order is preserved; a replayed identity updates its entry in
    place (last-write-wins) instead of appending a duplicate.
    """

    def reducer(existing: list[ItemT], incoming: list[ItemT]) -> list[ItemT]:
        seen = {key(item): index for index, item in enumerate(existing)}
        result = list(existing)
        for item in incoming:
            identity = key(item)
            if identity in seen:
                result[seen[identity]] = item
            else:
                seen[identity] = len(result)
                result.append(item)
        return result

    return reducer


merge_segments = _merge_by_key(lambda segment: segment.clause_id)
merge_entities = _merge_by_key(lambda entity: entity.entity_id)
merge_relationships = _merge_by_key(lambda relationship: relationship.edge_id)


class LegalAgentState(TypedDict):
    # --- Identity ---
    user_id: str
    thread_id: str
    correlation_id: str
    run_id: str
    # Application evidence scope.  The LangGraph runtime checkpoint identity
    # is in ``RunnableConfig.configurable["checkpoint_id"]`` and must never be
    # modeled as a graph channel.
    evidence_checkpoint_id: str | None
    schema_version: int  # bump when TypedDict evolves; guards hydration node

    # --- Document reference ---
    doc_id: str
    primary_doc_id: str | None
    allowed_doc_ids: list[str]
    tenant_id: str
    legal_roles: list[str]
    allowed_operations: list[str]
    capabilities: list[str]
    document_versions: list[tuple[str, int, str | None]]
    document_contracts: list[tuple[str, int, tuple[int | None, ...], bool]]
    self_review_allowed: bool
    self_reviewed: bool
    document_text: str | None  # populated by ingestion node
    canonical_segments: list[ClauseSegment]
    canonical_structure_ready: bool
    legacy_structure_fallback: bool
    ingestion_state: list[IngestionDocumentState]

    # --- Conversation messages (LangGraph message reducer) ---
    messages: Annotated[list[BaseMessage], add_messages]

    # --- Intent ---
    user_query: str
    qna_confidence: float  # 0.0-1.0; < 0.7 triggers HITL clarification

    # --- Planning ---
    plan: list[PlanStep]
    current_step: int
    plan_approved: bool
    plan_rejection_feedback: str | None
    orchestrator_action: OrchestratorAction | None

    # --- Processing pipeline outputs ---
    normalized_document: NormalizedDocument | None
    segments: Annotated[list[ClauseSegment], merge_segments]
    extracted_entities: Annotated[list[CitedEntity], merge_entities]
    relationships: Annotated[list[LegalRelationship], merge_relationships]

    # --- Analysis ---
    risk_analysis: RiskAnalysisOutput | None
    compliance_result: ComplianceOutput | None
    grounding: GroundingVerificationOutput | None
    evidence_registry: dict[str, EvidenceRef]
    claim_ledger: list[ClaimLedgerEntry]
    coverage: dict[str, int]
    evidence_policy: str

    # --- Human review ---
    human_review: HumanReviewOutput | None
    # Checkpointed escalation carriage for the HITL review seam (D7 / ADR-2):
    # the ESCALATE outcomes a validating seam routes through the
    # HumanReviewSink. Per-thread by construction (graph state is scoped to
    # the checkpoint's thread), so one thread's escalations can never render
    # in another thread's interrupt payload. Last-write-wins: a validating
    # node returns the outcomes it collected; the review node drains the
    # channel into its interrupt payload and clears it on resume.
    pending_escalations: list[ValidationOutcome[Any]]

    # --- Final ---
    final_report: FinalReport | None

    # --- Memory ---
    long_term_refs: list[str]  # cognee store namespace keys
    working_memory: dict[str, Any]  # ephemeral cross-node scratch space

    # --- Deep research ---
    deep_research_results: str | None  # batch results from deep_research node

    # --- Control ---
    status: WorkflowStatus
    errors: Annotated[list[AgentError], operator.add]
    retry_count: int
    permissions: dict[str, bool]
    # Persisted per-run usage; never reset on a HITL resume.
    budget_ledger: BudgetLedger


# Exported node names — used by service to filter astream_events
GRAPH_NODE_NAMES: frozenset[str] = frozenset(
    {
        "gateway",
        "qna",
        "prefetch_memory",
        "orchestrator",
        "planner_generate",
        "planner",
        "ingestion",
        "normalization",
        "segmentation",
        "entity_extraction",
        "relationship_mapping",
        "risk_analysis",
        "compliance",
        "grounding_verification",
        "human_review",
        "finalization",
        "persist_memory",
        "deep_research",
    }
)
