"""Pin the coverage gate to its recorded measurement and its two entry points."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_fail_under_tracks_recorded_baseline() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        floor = tomllib.load(handle)["tool"]["coverage"]["report"]["fail_under"]
    doc = (ROOT / "docs/coverage-gate.md").read_text()
    match = re.search(r"Result: \*\*([0-9.]+)%\*\*", doc)
    assert match is not None, "docs/coverage-gate.md must record the measured baseline"
    baseline = float(match.group(1))
    assert 0 < baseline - floor <= 1, (baseline, floor)


def test_gate_is_wired_into_local_and_ci_paths() -> None:
    makefile = (ROOT / "Makefile").read_text()
    workflow = (ROOT / ".github/workflows/test.yml").read_text()
    assert "--cov=app --cov=database" in makefile
    assert "$(MAKE) coverage" in makefile
    assert "run: make coverage" in workflow
