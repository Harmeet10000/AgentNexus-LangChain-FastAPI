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

# Intentionally-future patterns: kept despite matching nothing today, each
# with the rationale recorded here rather than implied.
_DOCUMENTED_FUTURE_PATTERNS = {
    "**/generated/**.py": "generated code has no annotations by policy",
}


_FILE_NOQA = re.compile(r"^\s*#\s*(?:ruff|flake8):\s*noqa\b(?:\s*:(.*))?", re.IGNORECASE)
_INLINE_NOQA = re.compile(
    r"^#\s*noqa\b(?:\s*:\s*([A-Z]+[0-9]+(?:[ ,]+[A-Z]+[0-9]+)*))?(?:\s*—\s*(.*))?",
    re.IGNORECASE,
)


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
        if any(
            match[1] is None or "PLC0415" in match[1].upper()
            for line in path.read_text().splitlines()
            if (match := _FILE_NOQA.match(line))
        )
    ]
    assert not blanket_directives, f"file-wide PLC0415 noqa directives: {blanket_directives}"


def test_inline_plc0415_ignores_document_the_reason() -> None:
    """Every local exception must name the constraint that requires it."""
    source_root = Path(__file__).resolve().parents[2] / "apps/api/src"
    undocumented = []
    for path in sorted(source_root.rglob("*.py")):
        with tokenize.open(path) as source:
            for token in tokenize.generate_tokens(source.readline):
                if token.type != tokenize.COMMENT or not (
                    match := _INLINE_NOQA.match(token.string)
                ):
                    continue
                codes = match[1]
                if codes is not None and "PLC0415" not in re.split(r"[,\s]+", codes.upper()):
                    continue
                if codes is None or not (match[2] or "").strip():
                    undocumented.append(f"{path.relative_to(source_root)}:{token.start[0]}")

    assert not undocumented, (
        "Use '# noqa: PLC0415 — <specific import-cycle or initialization reason>' at "
        f"each deferred import: {undocumented}"
    )
