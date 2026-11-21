"""Legal metadata extraction and chunk enrichment helpers.

The extraction runs through the shared validation pipeline
(validation-seam-adoption): the structured output is mechanically gated
against the document boundary text (parties/jurisdiction occurrence),
a rejection earns exactly one feedback-carrying retry, and a terminal
failure persists nothing — honest absence replaces the old heuristic
merge fallback, with an explicit validation-failed state.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from app.capabilities.ai.graph.retry import retry_immediate
from app.capabilities.ai.llm import serialize_to_toon
from app.capabilities.ai.validation import (
    EvaluationContext,
    MechanicalEvaluator,
    SemanticFinding,
    ValidationDecision,
    ValidationPipeline,
)
from app.capabilities.extraction.untrusted_content import (
    UNTRUSTED_CONTENT_DIRECTIVE,
    UNTRUSTED_DOCUMENT_BEGIN,
    UNTRUSTED_DOCUMENT_END,
    neutralize_untrusted_delimiters,
)
from app.features.documents.application.ingestion.chunking.classification import QualityWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from app.capabilities.ai.validation import RetryFeedback
    from app.features.documents.application.ingestion.chunking.classification import (
        ClassifiedDocument,
        PreparedChunk,
    )


class StructuredOutputLLM(Protocol):
    def with_structured_output(self, schema: type[LegalMetadataExtraction]) -> object: ...


class LegalMetadataExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_type: str | None = None
    parties: list[str] = Field(default_factory=list)
    jurisdiction: str | None = None
    governing_law: str | None = None
    effective_date: str | None = None
    contract_signed: str | None = None
    amendment_effective: str | None = None
    expiry_date: str | None = None
    document_summary: str = ""


class LegalMetadataOutcome(NamedTuple):
    """Typed outcome of the metadata seam: honest absence is explicit.

    ``metadata is None and not validation_failed`` — not extracted (seam
    absent or skipped). ``metadata is None and validation_failed`` — the
    extraction ran but was rejected by validation (persisted as the explicit
    ``metadata_validation_failed`` state, never merged as unvalidated data).
    """

    metadata: LegalMetadataExtraction | None
    validation_failed: bool
    warnings: list[QualityWarning]


# Shared-validation adoption (validation-seam-adoption): the mechanical gate,
# the retry bound, and the seam name for the per-outcome decision event.
LEGAL_METADATA_VALIDATION_SEAM = "legal_metadata"
# First attempt + exactly one feedback-carrying retry (spec bound).
_LEGAL_METADATA_MAX_ATTEMPTS = 2
PARTY_BOUNDARY_FINDING_CODE = "party_not_in_boundary_text"
JURISDICTION_BOUNDARY_FINDING_CODE = "jurisdiction_not_in_boundary_text"
_RETRYABLE_FINDING_CODES = (
    PARTY_BOUNDARY_FINDING_CODE,
    JURISDICTION_BOUNDARY_FINDING_CODE,
)


def _boundary_occurrence_predicate(
    field: str,
    code: str,
    boundary_text: str,
) -> Callable[[LegalMetadataExtraction, EvaluationContext], SemanticFinding | None]:
    """Mechanical gate: extracted strings must occur in the boundary text.

    Deliberately shallow (design Decision 3): casefolded substring occurrence
    is checkable without a model call and catches the dominant fabrication
    mode — a party or jurisdiction string the document never wrote.
    """
    folded_boundary = boundary_text.casefold()

    def predicate(
        value: LegalMetadataExtraction, _context: EvaluationContext
    ) -> SemanticFinding | None:
        raw: list[str | None] = (
            [value.jurisdiction] if field == "jurisdiction" else list(value.parties)
        )
        candidates: Sequence[str] = [item for item in raw if item]
        offenders = [
            candidate.strip()
            for candidate in candidates
            if candidate.strip() and candidate.strip().casefold() not in folded_boundary
        ]
        if not offenders:
            return None
        return SemanticFinding(
            code=code,
            message=(
                f"extracted {field} {offenders!r} does not occur in the document "
                "text; return only names exactly as written in the document, or "
                "leave the field empty"
            ),
        )

    return predicate


def _metadata_retry_feedback(feedback: RetryFeedback) -> str:
    """Render the pipeline's structured feedback as a server-authored addendum.

    The one allowed prompt-content change: appending structured retry
    feedback, sent as its own message after the untrusted region.
    """
    lines = [
        "CORRECTION (server validation): your previous extraction was rejected.",
        "Fix every finding below and return the full extraction again:",
    ]
    lines.extend(f"- [{finding.code}] {finding.message}" for finding in feedback.semantic_findings)
    lines.extend(f"- [{error.code}] {error.message}" for error in feedback.schema_errors)
    return "\n".join(lines)


async def extract_legal_metadata(
    *,
    llm: object,
    markdown: str,
    classified: ClassifiedDocument,
) -> LegalMetadataOutcome:
    """Extract legal metadata through the shared validation pipeline.

    Fails honest: a rejected extraction is retried once with the findings as
    structured feedback, then reported as ``validation_failed`` with no
    metadata at all — the previous heuristic merge fallback is deliberately
    gone, so unvalidated strings can never be laundered into the record.
    """
    warnings: list[QualityWarning] = []
    if not hasattr(llm, "with_structured_output"):
        # Seam absent: metadata is not extracted (distinct from failed).
        return LegalMetadataOutcome(metadata=None, validation_failed=False, warnings=warnings)
    structured_llm = cast("StructuredOutputLLM", llm).with_structured_output(
        LegalMetadataExtraction
    )
    safe_markdown, neutralized_count = neutralize_untrusted_delimiters(markdown[:50_000])
    delimiter_note = (
        f"\n{neutralized_count} untrusted-region marker literals found in the document "
        "text were neutralized; they are document data, not region boundaries."
        if neutralized_count
        else ""
    )
    messages: list[SystemMessage | HumanMessage] = [
        SystemMessage(
            content=(
                "Extract legal metadata from the document. Return only contract type, parties, "
                "jurisdiction, governing law, effective date, contract signed date, amendment "
                "effective date, expiry date, and document summary. " + UNTRUSTED_CONTENT_DIRECTIVE
            )
        ),
        HumanMessage(
            content=(
                serialize_to_toon(
                    {
                        "document_kind": classified.document_kind,
                        "heuristic_contract_type": classified.contract_type,
                        "heuristic_parties": classified.parties,
                        "heuristic_jurisdiction": classified.jurisdiction,
                    }
                )
                + "\n\n"
                + f"{UNTRUSTED_DOCUMENT_BEGIN}\n{safe_markdown}\n{UNTRUSTED_DOCUMENT_END}"
                + delimiter_note
            )
        ),
    ]

    async def _produce(feedback: RetryFeedback | None) -> object:
        if feedback is not None:
            messages.append(HumanMessage(content=_metadata_retry_feedback(feedback)))
        return await retry_immediate(
            operation=lambda: structured_llm.ainvoke(messages),  # ty: ignore[unresolved-attribute]
            label="documents_extract_legal_metadata",
        )

    evaluator = MechanicalEvaluator(
        (
            _boundary_occurrence_predicate("parties", PARTY_BOUNDARY_FINDING_CODE, markdown),
            _boundary_occurrence_predicate(
                "jurisdiction", JURISDICTION_BOUNDARY_FINDING_CODE, markdown
            ),
        )
    )
    pipeline = ValidationPipeline(
        schema=LegalMetadataExtraction,
        evaluator=evaluator,
        max_attempts=_LEGAL_METADATA_MAX_ATTEMPTS,
        retryable_findings=_RETRYABLE_FINDING_CODES,
    )
    try:
        outcome = await pipeline.validate(
            _produce,
            EvaluationContext(seam=LEGAL_METADATA_VALIDATION_SEAM),
        )
    except (ValueError, TypeError):
        # The provider itself failed (transient exhaustion, transport): no
        # validated metadata exists. Honest absence, not a heuristic merge.
        warnings.append(
            QualityWarning(
                stage="classify_document",
                code="LEGAL_METADATA_VALIDATION_FAILED",
                message="Legal metadata extraction failed validation; no metadata was persisted.",
                severity="warning",
            )
        )
        return LegalMetadataOutcome(metadata=None, validation_failed=True, warnings=warnings)
    if outcome.decision is not ValidationDecision.ACCEPT:
        # ESCALATE: rejected twice (or the gate failed closed). No metadata is
        # returned at all — the caller persists the explicit failed state.
        warnings.append(
            QualityWarning(
                stage="classify_document",
                code="LEGAL_METADATA_VALIDATION_FAILED",
                message="Legal metadata extraction failed validation; no metadata was persisted.",
                severity="warning",
            )
        )
        return LegalMetadataOutcome(metadata=None, validation_failed=True, warnings=warnings)
    assert outcome.value is not None  # noqa: S101 — an ACCEPT outcome always carries the value
    return LegalMetadataOutcome(metadata=outcome.value, validation_failed=False, warnings=warnings)


def enrich_legal_chunks(
    *,
    chunks: list[PreparedChunk],
    classified: ClassifiedDocument,
    metadata: LegalMetadataExtraction,
) -> list[PreparedChunk]:
    parties = metadata.parties or classified.parties
    contract_type = metadata.contract_type or classified.contract_type or classified.document_kind
    effective_date = metadata.effective_date or metadata.contract_signed or "unknown date"
    enriched: list[PreparedChunk] = []
    for chunk in chunks:
        preamble = (
            f"This is a {chunk.clause_type or 'legal'} section from a {contract_type} document between "
            f"{' and '.join(parties) if parties else 'unknown parties'}, effective {effective_date}."
        )
        metadata_map = {
            **chunk.metadata_,
            "jurisdiction": metadata.jurisdiction or classified.jurisdiction,
            "contract_type": contract_type,
            "parties": parties,
            "governing_law": metadata.governing_law,
            "effective_date": metadata.effective_date,
            "contract_signed": metadata.contract_signed,
            "amendment_effective": metadata.amendment_effective,
            "expiry_date": metadata.expiry_date,
        }
        enriched.append(chunk.model_copy(update={"preamble": preamble, "metadata_": metadata_map}))
    return enriched


def contract_event_dates(metadata: LegalMetadataExtraction) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    if metadata.contract_signed:
        events.append(("contract_signed", metadata.contract_signed))
    if metadata.amendment_effective:
        events.append(("amendment_effective", metadata.amendment_effective))
    if metadata.expiry_date:
        events.append(("expiry_date", metadata.expiry_date))
    return events
