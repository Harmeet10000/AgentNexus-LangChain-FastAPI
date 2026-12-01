"""Pin per-file-ignore coverage (restructure-domain-boundaries task 2.3).

Every glob in `[tool.ruff.lint.per-file-ignores]` must match at least one
file, or be a documented intentionally-future pattern. A stale entry fails
silently in Ruff and hides the fact that the file it was written for is gone.
"""

from __future__ import annotations

import re
import tokenize
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

# Intentionally-future patterns: kept despite matching nothing today, each
# with the rationale recorded here rather than implied.
_DOCUMENTED_FUTURE_PATTERNS = {
    "**/generated/**.py": "generated code has no annotations by policy",
}


_RULE_CODES = r"([A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*)"
_FILE_NOQA = re.compile(rf"#\s*(?:ruff|flake8):\s*noqa\b(?:\s*:\s*{_RULE_CODES})?", re.IGNORECASE)
_FILE_IGNORE = re.compile(r"#\s*ruff:\s*file-ignore\s*\[([^\]]*)\]", re.IGNORECASE)
_INLINE_NOQA = re.compile(
    rf"#\s*noqa\b(?:\s*:\s*{_RULE_CODES})?(?:\s*—\s*(.*))?",
    re.IGNORECASE,
)


def _comments(path: Path) -> Iterator[tokenize.TokenInfo]:
    with tokenize.open(path) as source:
        for token in tokenize.generate_tokens(source.readline):
            if token.type == tokenize.COMMENT:
                yield token


def _includes_plc0415(codes: str | None) -> bool:
    return codes is None or "PLC0415" in re.split(r"[,\s]+", codes.upper())


def _has_file_wide_plc0415_ignore(path: Path) -> bool:
    return any(
        _includes_plc0415(match[1])
        for token in _comments(path)
        for pattern in (_FILE_NOQA, _FILE_IGNORE)
        for match in pattern.finditer(token.string)
    )


def _undocumented_inline_ignores(path: Path) -> Iterator[int]:
    for token in _comments(path):
        if (
            (match := _INLINE_NOQA.search(token.string))
            and _includes_plc0415(match[1])
            and (match[1] is None or not (match[2] or "").strip())
        ):
            yield token.start[0]


def test_every_per_file_ignore_matches_or_is_documented() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with pyproject.open("rb") as handle:
        config = tomllib.load(handle)
    ignores = config["tool"]["ruff"]["lint"]["per-file-ignores"]

    root = pyproject.parent
    undocumented = [
        pattern
        for pattern in ignores
        if pattern not in _DOCUMENTED_FUTURE_PATTERNS and not list(root.glob(pattern))
    ]
    assert not undocumented, f"per-file-ignores match no file: {undocumented}"


def test_no_blanket_plc0415_ignore_for_source_files() -> None:
    """Source import-location exceptions must be narrow inline noqa sites.

    A per-file ignore exempts every import in the matched file(s) from
    PLC0415 and hides import-cycle regressions, so source modules may only
    opt out on the specific line with a documented reason.
    """
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with pyproject.open("rb") as handle:
        config = tomllib.load(handle)
    lint = config["tool"]["ruff"]["lint"]
    ignores = (
        *lint.get("per-file-ignores", {}).items(),
        *lint.get("extend-per-file-ignores", {}).items(),
    )
    root = pyproject.parent
    source_root = root / "apps/api/src"
    source_files = sorted(source_root.rglob("*.py"))

    blanket = []
    for pattern, rules in ignores:
        if not any("PLC0415".startswith(rule) or rule == "ALL" for rule in rules):
            continue

        negated = pattern.startswith("!")
        glob = pattern.removeprefix("!")
        matches = set(root.glob(glob))
        # Ruff also lets wildcards span separators and checks basename globs.
        if any(
            (
                path in matches
                or fnmatchcase(str(path.relative_to(root)), glob)
                or fnmatchcase(path.name, glob)
            )
            != negated
            for path in source_files
        ):
            blanket.append(pattern)

    assert not blanket, f"source-wide PLC0415 per-file-ignores: {blanket}"

    blanket_directives = [
        str(path.relative_to(source_root))
        for path in source_files
        if _has_file_wide_plc0415_ignore(path)
    ]
    assert not blanket_directives, f"file-wide PLC0415 noqa directives: {blanket_directives}"


def test_inline_plc0415_ignores_document_the_reason() -> None:
    """Every local exception must name the constraint that requires it."""
    source_root = Path(__file__).resolve().parents[2] / "apps/api/src"
    undocumented = [
        f"{path.relative_to(source_root)}:{line}"
        for path in sorted(source_root.rglob("*.py"))
        for line in _undocumented_inline_ignores(path)
    ]

    assert not undocumented, (
        "Use '# noqa: PLC0415 — <specific import-cycle or initialization reason>' at "
        f"each deferred import: {undocumented}"
    )


@pytest.mark.parametrize(
    ("source", "blanket", "undocumented"),
    [
        ("# ruff: file-ignore [F401, PLC0415]\n", True, []),
        ("# ruff: file-ignore[F401]\n", False, []),
        ("# ruff: noqa\n", True, []),
        ("# flake8: noqa: F401, PLC0415\n", True, []),
        ("# ruff: noqa: F401 # PLC0415\n", False, []),
        ("def load():\n    import sys  # type: ignore # noqa: PLC0415\n", False, [2]),
        ("def load():\n    import sys  # type: ignore # noqa: PLC0415 — fallback\n", False, []),
        (
            '"""\n# ruff: noqa: PLC0415\n# ruff: file-ignore[PLC0415]\n# noqa: PLC0415\n"""\n',
            False,
            [],
        ),
    ],
)
def test_plc0415_comment_lookup(
    tmp_path: Path, source: str, blanket: bool, undocumented: list[int]
) -> None:
    path = tmp_path / "example.py"
    path.write_text(source)

    assert _has_file_wide_plc0415_ignore(path) is blanket
    assert list(_undocumented_inline_ignores(path)) == undocumented
