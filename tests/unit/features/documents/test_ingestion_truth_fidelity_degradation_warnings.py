"""Fidelity degradation and OCR warning semantics: threshold breaches vs healthy silence."""

from __future__ import annotations

from app.features.documents.application.ingestion.chunking.classification import (
    ParsedDocument,
    PreparedChunk,
)
from app.features.documents.application.ingestion.chunking.fidelity import (
    BoundaryFidelityInputs,
    build_fidelity_metrics,
    fidelity_degradation_warnings,
)
from app.features.documents.application.ingestion.chunking.fidelity import (
    build_fidelity_metrics,
    fidelity_degradation_warnings,
)
from app.features.documents.domain.fidelity import FidelityThresholds


def _chunk(content: str, index: int = 0) -> PreparedChunk:
    return PreparedChunk(chunk_index=index, chunk_kind="generic", content=content)


def test_degradation_warnings_fire_on_threshold_breaches() -> None:
    metrics = build_fidelity_metrics(
        parsed=ParsedDocument(
            title="Doc",
            markdown="# H\n\nAlpha body.\n\nBeta body.",
            page_count=1,
            tables=["| A | B |"],
        ),
        boundaries=(
            BoundaryFidelityInputs(
                markdown="# H\n\nAlpha body.\n\nBeta body.", chunks=(), document_kind="generic"
            ),
        ),
        chunk_count=0,
        document_kind="generic",
        thresholds=FidelityThresholds(source_coverage_min=0.8),
    )
    codes = {warning.code for warning in fidelity_degradation_warnings(metrics)}
    assert "FIDELITY_TABLE_LOSS" in codes
    assert "FIDELITY_SECTION_LOSS" in codes
    assert "FIDELITY_CHUNK_COUNT_IMPLAUSIBLE" in codes
    assert "FIDELITY_SOURCE_COVERAGE_LOW" in codes
    assert metrics.unavailable_metrics == (
        "source_order_preserved",
        "ocr_confidence",
        "ocr_source_coverage_ratio",
    )
    assert metrics.ocr_status == "unavailable"


def test_degradation_warnings_silent_when_healthy() -> None:
    markdown = "Alpha body."
    chunks = [
        _chunk("Alpha body.").model_copy(
            update={"source_start_char": 0, "source_end_char": len(markdown)}
        )
    ]
    metrics = build_fidelity_metrics(
        parsed=ParsedDocument(title="Doc", markdown=markdown, page_count=1),
        boundaries=(
            BoundaryFidelityInputs(
                markdown=markdown, chunks=tuple(chunks), document_kind="generic"
            ),
        ),
        chunk_count=1,
        document_kind="generic",
    )
    assert fidelity_degradation_warnings(metrics) == []
    assert metrics.table_loss_ratio <= 0.0


def test_ocr_warning_suppressed_for_coverage_without_confidence() -> None:
    metrics = build_fidelity_metrics(
        parsed=ParsedDocument(
            title="Doc",
            markdown="Alpha body.",
            page_count=2,
            ocr_source_coverage_ratio=0.5,
        ),
        boundaries=(
            BoundaryFidelityInputs(
                markdown="Alpha body.",
                chunks=(
                    _chunk("Alpha body.").model_copy(
                        update={"source_start_char": 0, "source_end_char": 11}
                    ),
                ),
                document_kind="generic",
            ),
        ),
        chunk_count=1,
        document_kind="generic",
        thresholds=FidelityThresholds(ocr_confidence_min=0.5),
    )
    codes = {warning.code for warning in fidelity_degradation_warnings(metrics)}
    assert "FIDELITY_OCR_CONFIDENCE_LOW" not in codes
    # Page coverage alone does not make OCR measured — the confidence signal is
    # unavailable and stays an explicit unavailable state.
    assert metrics.ocr_status == "unavailable"
    assert metrics.ocr_confidence is None
    assert "ocr_confidence" in metrics.unavailable_metrics


def test_ocr_warning_suppressed_when_threshold_disabled() -> None:
    metrics = build_fidelity_metrics(
        parsed=ParsedDocument(
            title="Doc",
            markdown="Alpha body.",
            page_count=1,
            ocr_confidence=0.2,
            ocr_source_coverage_ratio=1.0,
        ),
        boundaries=(
            BoundaryFidelityInputs(
                markdown="Alpha body.",
                chunks=(
                    _chunk("Alpha body.").model_copy(
                        update={"source_start_char": 0, "source_end_char": 11}
                    ),
                ),
                document_kind="generic",
            ),
        ),
        chunk_count=1,
        document_kind="generic",
        thresholds=FidelityThresholds(ocr_confidence_min=0.0),
    )
    codes = {warning.code for warning in fidelity_degradation_warnings(metrics)}
    assert "FIDELITY_OCR_CONFIDENCE_LOW" not in codes


def test_ocr_warning_fires_for_finite_confidence_below_enabled_threshold() -> None:
    metrics = build_fidelity_metrics(
        parsed=ParsedDocument(
            title="Doc",
            markdown="Alpha body.",
            page_count=1,
            ocr_confidence=0.2,
            ocr_source_coverage_ratio=1.0,
        ),
        boundaries=(
            BoundaryFidelityInputs(
                markdown="Alpha body.",
                chunks=(
                    _chunk("Alpha body.").model_copy(
                        update={"source_start_char": 0, "source_end_char": 11}
                    ),
                ),
                document_kind="generic",
            ),
        ),
        chunk_count=1,
        document_kind="generic",
        thresholds=FidelityThresholds(ocr_confidence_min=0.5),
    )
    codes = {warning.code for warning in fidelity_degradation_warnings(metrics)}
    assert "FIDELITY_OCR_CONFIDENCE_LOW" in codes
