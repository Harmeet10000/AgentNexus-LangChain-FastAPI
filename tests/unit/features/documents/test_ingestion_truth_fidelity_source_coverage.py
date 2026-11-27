"""Source-coverage fidelity: measured union, order violations, unlocated chunks."""

from __future__ import annotations

import pytest

from app.features.documents.application.ingestion.chunking.classification import PreparedChunk
from app.features.documents.application.ingestion.chunking.fidelity import (
    measure_source_coverage,
)


def _chunk(content: str, index: int = 0) -> PreparedChunk:
    return PreparedChunk(chunk_index=index, chunk_kind="generic", content=content)


def test_source_coverage_measures_union_and_order() -> None:
    markdown = "abcdef"
    chunks = [
        _chunk("ab").model_copy(update={"source_start_char": 0, "source_end_char": 2}),
        _chunk("cd").model_copy(update={"source_start_char": 2, "source_end_char": 4}),
    ]
    coverage = measure_source_coverage(source_markdown=markdown, chunks=chunks)
    assert coverage.coverage_ratio == pytest.approx(4 / 6)
    assert coverage.order_preserved is True
    assert coverage.chunks_out_of_order == 0


def test_source_order_violation_is_detected_not_vacuous() -> None:
    chunks = [
        _chunk("cd").model_copy(update={"source_start_char": 2, "source_end_char": 4}),
        _chunk("ab").model_copy(update={"source_start_char": 0, "source_end_char": 2}),
    ]
    coverage = measure_source_coverage(source_markdown="abcd", chunks=chunks)
    assert coverage.order_preserved is False
    assert coverage.chunks_out_of_order == 1


def test_unlocated_chunks_reduce_coverage() -> None:
    chunks = [_chunk("xx")]  # no source spans
    coverage = measure_source_coverage(source_markdown="abcdef", chunks=chunks)
    assert coverage.coverage_ratio <= 0.0
    assert coverage.order_preserved is None
