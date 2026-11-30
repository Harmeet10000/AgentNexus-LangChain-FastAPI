"""Pin the coverage gate to its recorded measurement and its two entry points."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_FLOOR = 68
EXPECTED_BASELINE = 68.64


def _active_recipe(makefile: str, target: str) -> list[str]:
    recipe: list[str] = []
    in_target = False
    for line in makefile.splitlines():
        if line.startswith(f"{target}:"):
            in_target = True
            continue
        if not in_target:
            continue
        if line.startswith("\t"):
            command = line.strip()
            if command and not command.startswith("#"):
                recipe.append(command)
        elif line.strip() and not line.lstrip().startswith("#"):
            break
    return recipe


def _active_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if not line.lstrip().startswith("#")]


def test_fail_under_tracks_recorded_baseline() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        floor = tomllib.load(handle)["tool"]["coverage"]["report"]["fail_under"]
    doc = (ROOT / "docs/coverage-gate.md").read_text()
    match = re.search(r"Result: \*\*([0-9.]+)%\*\*", doc)
    assert match is not None, "docs/coverage-gate.md must record the measured baseline"
    baseline = float(match.group(1))
    assert floor == EXPECTED_FLOOR
    assert baseline == EXPECTED_BASELINE
    assert 0 < baseline - floor <= 1, (baseline, floor)


def test_gate_is_wired_into_local_and_ci_paths() -> None:
    makefile = (ROOT / "Makefile").read_text()
    workflow = (ROOT / ".github/workflows/test.yml").read_text()
    coverage_recipe = _active_recipe(makefile, "coverage")
    assert len(coverage_recipe) == 1
    assert coverage_recipe[0].startswith("uv run pytest")
    assert "--cov=app --cov=database" in coverage_recipe[0]
    assert "$(MAKE) coverage" in _active_recipe(makefile, "selfcheck")
    assert any(
        re.fullmatch(r"run:\s*make coverage", line.strip()) is not None
        for line in _active_lines(workflow)
    )
