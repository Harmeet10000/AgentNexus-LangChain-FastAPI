"""Relationship-pass budget share: bounded ceilings, degradation, and charge merging.

Covers share exhaustion without a provider call, the cumulative share pool
across boundaries, budget-ledger checkpoint round-trips, share ceilings that
never exceed the document's own limits, pass-1-exhausted degradation, and the
merge guard for failure outcomes without a budget.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import langextract as lx
import pytest

from app.capabilities.extraction.langextract.relationships import (
    RELATIONSHIP_BUDGET_EXHAUSTED_REASON,
    ClauseIdentity,
    RelationshipPassConfig,
    _merge_relationship_charge,
    _relationship_share_budget,
    run_relationship_pass,
)
from app.capabilities.extraction.langextract.service import (
    AsyncExtractionService,
    ExtractionBudget,
    ExtractionFailed,
    ExtractionFailureCode,
)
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


async def test_share_exhaustion_degrades_without_provider_call() -> None:
    provider = _DispatchProvider(lambda _request: ())
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(relationship_max_model_calls=0),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.ran is False
    assert result.budget_exhausted is True
    assert result.skip_reason == RELATIONSHIP_BUDGET_EXHAUSTED_REASON
    assert provider.calls == []


async def test_share_pool_is_cumulative_across_boundaries() -> None:
    """A one-call share is spent by the first boundary; the second degrades."""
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
    budget = ExtractionBudget(relationship_max_model_calls=1)
    first = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=budget,
        config=RelationshipPassConfig(max_model_calls=1),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )
    second = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=first.budget,
        config=RelationshipPassConfig(max_model_calls=1),
        document_id="doc-1",
        contract_index=1,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert first.ran is True
    assert second.ran is False
    assert second.budget_exhausted is True
    assert second.skip_reason == RELATIONSHIP_BUDGET_EXHAUSTED_REASON
    assert len(provider.calls) == 1


async def test_budget_ledger_round_trips_through_the_checkpoint() -> None:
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
    restored = ExtractionBudget.model_validate(result.budget.model_dump(mode="json"))
    assert restored == result.budget


# ---------------------------------------------------------------------------
# Shared-budget ceilings never exceed the document's own limits


def test_share_budget_clamps_to_document_limits_after_pass1_exhaustion() -> None:
    """Pass-1 at its cap must not let the share raise the document's maxima.

    Regression: the tightened ceilings were ``current_usage + remaining
    relationship share``, which for an exhausted document budget produced
    ``max_model_calls = usage + 8`` — above the configured document limit.
    """
    exhausted = ExtractionBudget(
        max_model_calls=24,
        model_calls=24,
        max_input_tokens=200_000,
        input_tokens=200_000,
        max_output_tokens=100_000,
        output_tokens=100_000,
        max_cost_usd=10.0,
        cost_estimate_usd=10.0,
    )
    share = _relationship_share_budget(exhausted)

    assert share.max_model_calls == 24
    assert share.max_input_tokens == 200_000
    assert share.max_output_tokens == 100_000
    assert share.max_cost_usd == pytest.approx(10.0)


def test_share_budget_tightens_within_remaining_document_headroom() -> None:
    headroom = ExtractionBudget(max_model_calls=24, model_calls=10, relationship_max_model_calls=4)
    assert _relationship_share_budget(headroom).max_model_calls == 14
    # When the document ceiling is the binding limit, tightening still clamps.
    capped = ExtractionBudget(max_model_calls=12, model_calls=10, relationship_max_model_calls=8)
    assert _relationship_share_budget(capped).max_model_calls == 12


async def test_pass1_exhausted_document_budget_degrades_relationship_pass() -> None:
    provider = _DispatchProvider(lambda _request: ())
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(max_model_calls=24, model_calls=24),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    # The clamped share ceiling keeps the pass inside the exhausted document
    # budget: it degrades explicitly instead of invoking the provider.
    assert result.ran is False
    assert result.budget_exhausted is True
    assert result.skip_reason == RELATIONSHIP_BUDGET_EXHAUSTED_REASON
    assert provider.calls == []


def test_merge_relationship_charge_guards_missing_failure_budget() -> None:
    """A failure outcome without a budget merges nothing and never raises.

    ``ExtractionFailed.budget`` is only optional-in-spirit today (its
    ``default_factory`` always fills one), but a validation-bypassing
    construction — exactly what a future optional field would produce —
    must not crash the pass with an AttributeError.
    """
    original = ExtractionBudget()
    no_budget_failure = ExtractionFailed.model_construct(
        code=ExtractionFailureCode.BOUNDARY_AMBIGUOUS,
        message="boundaries are ambiguous",
        budget=None,
    )
    assert no_budget_failure.budget is None

    assert _merge_relationship_charge(original=original, returned=no_budget_failure.budget) is (
        original
    )
