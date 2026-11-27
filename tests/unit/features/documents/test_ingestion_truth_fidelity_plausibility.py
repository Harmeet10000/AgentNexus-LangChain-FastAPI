"""Chunk-plausibility fidelity: zero-chunk detection, tokenizer bounds, per-boundary policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.features.documents.application.ingestion.chunking.classification import ParsedDocument
from app.features.documents.application.ingestion.chunking.fidelity import (
    measure_chunk_plausibility,
)
from app.features.documents.domain.fidelity import (
    ChunkPlausibilityVerdict,
    TokenCountBasis,
)

if TYPE_CHECKING:
    from typing import Any


class _FixedTokenizer:
    """Deterministic token counter so bounds tests never load the real model."""

    def __init__(self, token_count: int) -> None:
        self._token_count = token_count

    def encode(self, _text: str) -> list[int]:
        return [0] * self._token_count


class _WordCountTokenizer:
    """Deterministic ~1-token-per-whitespace-word counter (no model download).

    Mirrors the offline stub the evals ingestion gate uses, so this test is
    environment-independent and its bounds are exact.
    """

    def encode(self, text: str) -> list[int]:
        return list(range(1, len(str(text).split()) + 1))


def test_chunk_plausibility_zero_chunks_for_non_empty_document() -> None:
    state = measure_chunk_plausibility(
        source_markdown="Some real content.", chunk_count=0, document_kind="generic"
    )
    assert state.verdict is ChunkPlausibilityVerdict.IMPLAUSIBLE
    assert state.reason is not None
    assert "zero chunks" in state.reason


def test_chunk_plausibility_out_of_bounds_count(monkeypatch: Any) -> None:
    import app.features.documents.application.ingestion.chunking.fidelity as fidelity_module

    monkeypatch.setattr(fidelity_module, "get_tokenizer", lambda: _FixedTokenizer(10_000))
    state = fidelity_module.measure_chunk_plausibility(
        source_markdown="Word " * 10_000, chunk_count=2, document_kind="generic"
    )
    assert state.token_count_basis is TokenCountBasis.TOKENIZER
    assert state.expected_chunk_count_lower is not None
    assert state.expected_chunk_count_lower > 2
    assert state.verdict is ChunkPlausibilityVerdict.IMPLAUSIBLE


def test_chunk_plausibility_degrades_to_unavailable_without_tokenizer(
    monkeypatch: Any,
) -> None:
    def _boom() -> object:
        message = "offline"
        raise RuntimeError(message)

    import app.features.documents.application.ingestion.chunking.fidelity as fidelity_module

    monkeypatch.setattr(fidelity_module, "get_tokenizer", _boom)
    state = fidelity_module.measure_chunk_plausibility(
        source_markdown="Content.", chunk_count=1, document_kind="generic"
    )
    assert state.verdict is ChunkPlausibilityVerdict.UNAVAILABLE
    assert state.token_count_basis is TokenCountBasis.UNAVAILABLE
    # The failure identity survives into the persisted reason so operators can
    # tell a missing model from a corrupted one.
    assert state.reason is not None
    assert "RuntimeError" in state.reason
    assert "offline" in state.reason


def test_plausibility_upper_bound_counts_every_chunk_emitting_item(
    monkeypatch: Any,
) -> None:
    """Heading items can each emit a chunk; the old text-only bound false-flagged.

    Six headings + six short sections with eight chunks is structurally normal,
    but the previous upper bound (text sections only) called it implausible.
    Uses the deterministic word-count stub: items are 12, none exceeds the
    token bound, so the upper bound is exactly 12.
    """
    import app.features.documents.application.ingestion.chunking.fidelity as fidelity_module

    monkeypatch.setattr(fidelity_module, "get_tokenizer", _WordCountTokenizer)
    markdown = "\n\n".join(
        f"## Heading {index}\n\nBody paragraph {index} with text." for index in range(6)
    )
    state = fidelity_module.measure_chunk_plausibility(
        source_markdown=markdown, chunk_count=8, document_kind="generic"
    )
    assert state.verdict is ChunkPlausibilityVerdict.PLAUSIBLE
    assert state.expected_chunk_count_upper is not None
    assert state.expected_chunk_count_upper == 12
    assert state.expected_chunk_count_lower is not None
    assert state.expected_chunk_count_lower <= 8


def test_plausibility_upper_bound_accounts_for_split_sections(monkeypatch: Any) -> None:
    """A section exceeding max_tokens contributes ceil(tokens/max_tokens) chunks."""
    import app.features.documents.application.ingestion.chunking.fidelity as fidelity_module

    monkeypatch.setattr(fidelity_module, "get_tokenizer", lambda: _FixedTokenizer(2_000))
    markdown = "One long section body. " * 50
    # One text item of 2000 tokens splits into ceil(2000/512)=4 chunks.
    state = fidelity_module.measure_chunk_plausibility(
        source_markdown=markdown, chunk_count=4, document_kind="generic"
    )
    assert state.verdict is ChunkPlausibilityVerdict.PLAUSIBLE
    assert state.expected_chunk_count_upper == 4


def test_mixed_policy_boundaries_combine_their_own_plausibility_bounds(
    monkeypatch: Any,
) -> None:
    """A statute boundary chunked at 384 tokens inside a 512-token document.

    The document-wide policy (512) bounds the statute boundary's split output
    too narrowly and would flag fully-retained content as implausible.  Each
    boundary's bounds must use the policy that actually produced its chunks.
    """
    import app.features.documents.application.ingestion.chunking.fidelity as fidelity_module

    monkeypatch.setattr(fidelity_module, "get_tokenizer", _WordCountTokenizer)
    contract_markdown = "## Terms\n\n" + " ".join(f"word{index}" for index in range(100))
    statute_markdown = "One long statute body. " * 300  # 900 tokens, one item
    boundaries = (
        fidelity_module.BoundaryFidelityInputs(
            markdown=contract_markdown, chunks=(), document_kind="generic"
        ),
        fidelity_module.BoundaryFidelityInputs(
            markdown=statute_markdown, chunks=(), document_kind="statute"
        ),
    )
    parsed = ParsedDocument(
        title="Doc", markdown=f"{contract_markdown}\n\n{statute_markdown}", page_count=1
    )
    metrics = fidelity_module.build_fidelity_metrics(
        parsed=parsed,
        boundaries=boundaries,
        # generic upper (2) + statute upper (1 + ceil(1200/384)-1 = 4) = 6.
        chunk_count=6,
        document_kind="legal_contract",
    )
    assert metrics.chunk_plausibility.verdict is ChunkPlausibilityVerdict.PLAUSIBLE
    assert metrics.chunk_plausibility.expected_chunk_count_upper == 6
    # The regression: the document-wide 512 policy rejects this same count.
    document_wide = fidelity_module.measure_chunk_plausibility(
        source_markdown=f"{contract_markdown}\n\n{statute_markdown}",
        chunk_count=6,
        document_kind="legal_contract",
    )
    assert document_wide.verdict is ChunkPlausibilityVerdict.IMPLAUSIBLE
