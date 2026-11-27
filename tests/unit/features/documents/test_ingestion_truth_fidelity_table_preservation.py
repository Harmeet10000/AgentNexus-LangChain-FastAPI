"""Table-preservation fidelity: reserialization, row splits across chunks, real loss."""

from __future__ import annotations

from app.features.documents.application.ingestion.chunking.fidelity import (
    measure_table_preservation,
)


def test_table_preservation_counts_survivors() -> None:
    table = "| A | B |\n|---|---|\n| 1 | 2 |"
    total, preserved = measure_table_preservation(
        tables=[table, "| gone | |"],
        chunk_text=f"preamble {table} suffix",
    )
    assert total == 2
    assert preserved == 1


def test_table_preservation_survives_reserialization() -> None:
    """Different column alignment/width still counts as preserved."""
    table = "| Service level | Target |\n|---|---|\n| Repairs | 48 hours |"
    reserialized = (
        "Intro text.\n\n"
        "|  Service level   |        Target |\n"
        "|:-----------------|--------------:|\n"
        "| Repairs          |      48 hours |\n\n"
        "Trailing text."
    )
    total, preserved = measure_table_preservation(tables=[table], chunk_text=reserialized)
    assert total == 1
    assert preserved == 1


def test_table_preservation_survives_rows_split_across_chunks() -> None:
    """Rows distributed across adjacent chunks are preserved; not byte loss."""
    table = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    chunk_one = "Header context | A | B |"
    chunk_two = "Row body | 1 | 2 | then | 3 | 4 |"
    total, preserved = measure_table_preservation(
        tables=[table], chunk_text=f"{chunk_one}\n{chunk_two}"
    )
    assert total == 1
    assert preserved == 1


def test_table_preservation_dropped_row_is_loss() -> None:
    """A genuinely dropped row still counts as table loss."""
    table = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    chunk_with_missing_row = "| A | B |\n| 1 | 2 |"
    total, preserved = measure_table_preservation(tables=[table], chunk_text=chunk_with_missing_row)
    assert total == 1
    assert preserved == 0
