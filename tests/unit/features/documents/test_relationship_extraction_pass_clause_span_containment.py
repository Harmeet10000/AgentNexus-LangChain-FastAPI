"""Clause-span containment: an edge may only cite the clause whose range contains it."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import langextract as lx

from app.capabilities.extraction.langextract.relationships import (
    ClauseIdentity,
    RelationshipPassConfig,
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
_CORPUS = (_PHRASE_PAY, _PHRASE_MAINTAIN)
# Pass-2 char intervals are relative to the wrapped text.
_PREFIX_LEN = len(UNTRUSTED_DOCUMENT_BEGIN) + 1
_PASS2_MARKER = "typed legal relationships"

_TWO_CLAUSE_INVENTORY = (
    ClauseIdentity(
        clause_id="2.1",
        clause_type="payment",
        section_ref="2.1",
        char_start=0,
        char_end=len(_PHRASE_PAY),
    ),
    ClauseIdentity(
        clause_id="2.2",
        clause_type="maintenance",
        section_ref="2.2",
        char_start=len(_PHRASE_PAY) + 1,
        char_end=len(_BOUNDARY),
    ),
)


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


async def test_edge_span_outside_named_clause_range_is_dropped() -> None:
    """An edge extracted from clause 2.2 cannot be saved citing clause 2.1."""
    provider = _DispatchProvider(
        lambda _request: (
            lx.data.AnnotatedDocument(
                text=_BOUNDARY,
                extractions=[
                    _relationship_extraction(
                        start=len(_PHRASE_PAY) + 1,
                        end=len(_BOUNDARY),
                        attributes=_valid_attributes(),  # clause_id "2.1"
                    )
                ],
            ),
        )
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_TWO_CLAUSE_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert result.edges == ()
    assert result.drops.clause_span_mismatch == 1
    assert result.drops.total == 1


async def test_edge_span_inside_named_clause_range_is_kept() -> None:
    provider = _DispatchProvider(
        lambda _request: (
            lx.data.AnnotatedDocument(
                text=_BOUNDARY,
                extractions=[
                    _relationship_extraction(
                        start=len(_PHRASE_PAY) + 1,
                        end=len(_BOUNDARY),
                        attributes={**_valid_attributes(), "clause_id": "2.2"},
                    )
                ],
            ),
        )
    )
    result = await run_relationship_pass(
        extraction=_service(provider),
        boundary_text=_BOUNDARY,
        inventory=_TWO_CLAUSE_INVENTORY,
        entity_corpus=_CORPUS,
        budget=ExtractionBudget(),
        config=RelationshipPassConfig(),
        document_id="doc-1",
        contract_index=0,
        max_char_buffer=100_000,
        max_workers=2,
    )

    assert len(result.edges) == 1
    assert result.edges[0].clause_id == "2.2"
    assert result.drops.total == 0
