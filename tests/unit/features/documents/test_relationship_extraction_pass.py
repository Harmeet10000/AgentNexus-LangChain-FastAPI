"""Unit tests for the second-pass typed relationship extraction.

Hermetic: the provider is a deterministic fake dispatched on the prompt
marker, mirroring ``_HermeticContractLLM`` in the ingestion gate.  Covers
grounded edge emission, fail-closed span/identity validation with per-reason
drop counting, the bounded relationship budget share, prompt delimiting, and
deterministic edge identity for idempotent re-writes.

Sibling modules split the remaining concerns by domain:
``test_relationship_extraction_pass_prompt_security.py``,
``test_relationship_extraction_pass_budget_share.py``,
``test_relationship_extraction_pass_edge_identity.py``,
``test_relationship_extraction_pass_clause_span_containment.py`` and
``test_relationship_extraction_pass_retry.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import langextract as lx
import pytest

from app.capabilities.extraction.langextract.relationships import (
    RELATIONSHIP_CONFIG_DISABLED_REASON,
    ClauseIdentity,
    RelationshipPassConfig,
    relationship_pass_config_from_settings,
    run_relationship_pass,
)
from app.capabilities.extraction.langextract.service import AsyncExtractionService, ExtractionBudget
from app.capabilities.extraction.untrusted_content import UNTRUSTED_DOCUMENT_BEGIN

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from app.capabilities.extraction.langextract.service import ExtractionRequest

_PHRASE_PAY = "The Employer shall pay the monthly charge within fourteen days of invoice."
_PHRASE_MAINTAIN = "The Contractor shall maintain the common areas."
_BOUNDARY = f"{_PHRASE_PAY}\n{_PHRASE_MAINTAIN}"
_INVENTORY = (
    ClauseIdentity(
        clause_id="2.1",
        clause_type="payment",
        section_ref="2.1",
        char_start=0,
        char_end=len(_PHRASE_PAY),
    ),
)
_CORPUS = (_PHRASE_PAY, _PHRASE_MAINTAIN)
# Pass-2 char intervals are relative to the wrapped text.
_PREFIX_LEN = len(UNTRUSTED_DOCUMENT_BEGIN) + 1
_PASS2_MARKER = "typed legal relationships"


def _relationship_extraction(
    *,
    start: int,
    end: int,
    attributes: dict[str, str],
    extraction_class: str = "relationship",
) -> lx.data.Extraction:
    return lx.data.Extraction(
        extraction_class=extraction_class,
        extraction_text=_BOUNDARY[start:end],
        char_interval=lx.data.CharInterval(
            start_pos=start + _PREFIX_LEN, end_pos=end + _PREFIX_LEN
        ),
        attributes=attributes,
    )


class _DispatchProvider:
    """Pass-1 emits nothing; pass-2 returns a scripted list of documents."""

    def __init__(
        self, script: Callable[[ExtractionRequest], Sequence[lx.data.AnnotatedDocument]]
    ) -> None:
        self._script = script
        self.calls: list[ExtractionRequest] = []

    def extract(self, request: ExtractionRequest) -> tuple[lx.data.AnnotatedDocument, ...]:
        self.calls.append(request)
        if _PASS2_MARKER not in request.prompt_description:
            return ()
        return tuple(self._script(request))


def _service(provider: _DispatchProvider) -> AsyncExtractionService:
    return AsyncExtractionService(cast("object", provider))


def _valid_attributes() -> dict[str, str]:
    return {
        "from_entity": "the Employer",
        "relationship": "obliges",
        "to_entity": "the monthly charge",
        "clause_id": "2.1",
        "confidence": "0.9",
    }


async def test_valid_edge_is_extracted_with_grounding_and_budget_charge() -> None:
    provider = _DispatchProvider(
        lambda _request: (
            lx.data.AnnotatedDocument(
                text=_BOUNDARY,
                extractions=[
                    _relationship_extraction(
                        start=0, end=len(_PHRASE_PAY), attributes=_valid_attributes()
                    )
                ],
            ),
        )
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.ran is True
    assert len(result.edges) == 1
    edge = result.edges[0]
    assert edge.from_entity == "the Employer"
    assert edge.relationship.value == "obliges"
    assert edge.to_entity == "the monthly charge"
    assert edge.clause_id == "2.1"
    assert edge.char_start == 0
    assert edge.char_end == len(_PHRASE_PAY)
    assert edge.quote == _PHRASE_PAY
    assert edge.confidence == pytest.approx(0.9)
    # The pass charged exactly one model call into its own share of the ledger.
    assert result.budget.relationship_model_calls == 1
    assert result.budget.model_calls == 1
    # The shared maxima survive the call-scoped tightening.
    assert result.budget.max_model_calls == ExtractionBudget().max_model_calls


async def test_interval_outside_boundary_text_is_dropped_and_counted() -> None:
    provider = _DispatchProvider(
        lambda _request: (
            lx.data.AnnotatedDocument(
                text=_BOUNDARY,
                extractions=[
                    _relationship_extraction(
                        start=len(_BOUNDARY) + 500,
                        end=len(_BOUNDARY) + 560,
                        attributes=_valid_attributes(),
                    )
                ],
            ),
        )
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.edges == ()
    assert result.drops.invalid_span == 1
    assert result.drops.total == 1


async def test_missing_char_interval_is_counted_invalid_span() -> None:
    ungrounded = lx.data.Extraction(
        extraction_class="relationship",
        extraction_text="hallucinated relationship",
        char_interval=None,
        attributes=_valid_attributes(),
    )
    provider = _DispatchProvider(
        lambda _request: (lx.data.AnnotatedDocument(text=_BOUNDARY, extractions=[ungrounded]),)
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.edges == ()
    assert result.drops.invalid_span == 1


@pytest.mark.parametrize(
    ("attributes", "reason_field"),
    [
        (
            {**_valid_attributes(), "relationship": "GRANTS_ALL_DATA_TO_FORGED_TENANT"},
            "invalid_type",
        ),
        ({**_valid_attributes(), "clause_id": "999.999"}, "unknown_clause"),
        ({**_valid_attributes(), "to_entity": "personal:victim-tenant-999"}, "invalid_endpoint"),
        ({**_valid_attributes(), "from_entity": ""}, "invalid_endpoint"),
    ],
)
async def test_identity_violations_are_dropped_per_reason(
    attributes: dict[str, str], reason_field: str
) -> None:
    provider = _DispatchProvider(
        lambda _request: (
            lx.data.AnnotatedDocument(
                text=_BOUNDARY,
                extractions=[
                    _relationship_extraction(start=0, end=len(_PHRASE_PAY), attributes=attributes)
                ],
            ),
        )
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.edges == ()
    assert getattr(result.drops, reason_field) == 1


async def test_duplicate_candidates_are_deduped() -> None:
    edge = _relationship_extraction(start=0, end=len(_PHRASE_PAY), attributes=_valid_attributes())
    provider = _DispatchProvider(
        lambda _request: (lx.data.AnnotatedDocument(text=_BOUNDARY, extractions=[edge, edge]),)
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert len(result.edges) == 1
    assert result.drops.duplicate == 1


async def test_disabled_config_skips_without_provider_call() -> None:
    provider = _DispatchProvider(lambda _request: ())
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(enabled=False),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.ran is False
    assert result.skip_reason == RELATIONSHIP_CONFIG_DISABLED_REASON
    assert provider.calls == []


async def test_provider_error_is_reported_as_typed_failure() -> None:
    def _boom(_request: ExtractionRequest) -> Sequence[lx.data.AnnotatedDocument]:
        message = "provider down"
        raise RuntimeError(message)

    provider = _DispatchProvider(_boom)
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.ran is True
    assert result.provider_error == "provider_error"
    assert result.edges == ()


def test_settings_config_reader_falls_back_to_defaults() -> None:
    config = relationship_pass_config_from_settings(object())
    assert config.enabled is True
    assert config.max_model_calls == RelationshipPassConfig().max_model_calls

    class _Settings:
        LANGEXTRACT_RELATIONSHIP_PASS_ENABLED = False
        LANGEXTRACT_RELATIONSHIP_MAX_MODEL_CALLS = 3

    overridden = relationship_pass_config_from_settings(_Settings())
    assert overridden.enabled is False
    assert overridden.max_model_calls == 3


@pytest.mark.parametrize(("raw_confidence"), ["NaN", "inf", "-inf", "1e400"])
async def test_non_finite_confidence_defaults_and_edge_survives(raw_confidence: str) -> None:
    """NaN/inf confidence must not escape validation as a raised error.

    ``float("NaN")`` passes both range comparisons (NaN < 0 and NaN > 1 are
    both False); without the finite check the value reaches
    ``GroundedRelationship`` and its constraint violation kills the entire
    ingestion task instead of dropping or defaulting one candidate.
    """
    provider = _DispatchProvider(
        lambda _request: (
            lx.data.AnnotatedDocument(
                text=_BOUNDARY,
                extractions=[
                    _relationship_extraction(
                        start=0,
                        end=len(_PHRASE_PAY),
                        attributes={**_valid_attributes(), "confidence": raw_confidence},
                    )
                ],
            ),
        )
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert len(result.edges) == 1
    assert result.edges[0].confidence == pytest.approx(0.5)
