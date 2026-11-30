"""Focused tests for the RRF fusion benchmark harness and its regression gate."""

from __future__ import annotations

import json
import os
import subprocess  # noqa: S404 — invokes the local interpreter only
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml
from tools.operations.performance import rrf_baseline as bench

ROOT = Path(__file__).resolve().parents[2]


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


def test_injected_clock_yields_deterministic_statistics() -> None:
    ticks = iter(range(0, 1_000_000, 1_000))

    def clock() -> int:
        return next(ticks)

    workload = bench.Workload(legs=2, rows_per_leg=8, k=60, limit=5, repeats=3, iterations=4)
    measurement = bench.measure(clock, workload=workload)

    assert measurement.fusion.min_ns == pytest.approx(250.0)
    assert measurement.fusion.median_ns == pytest.approx(250.0)
    assert measurement.fusion.p95_ns == pytest.approx(250.0)
    assert measurement.reference.min_ns == pytest.approx(250.0)
    assert measurement.ratio == pytest.approx(1.0)


def test_measurement_alternates_order_and_retains_raw_samples() -> None:
    ticks = iter([0, 10, 20, 40, 50, 80, 90, 130])
    calls: list[str] = []

    def fusion(*args: object, **kwargs: object) -> None:
        calls.append("fusion")

    def reference(*args: object, **kwargs: object) -> None:
        calls.append("reference")

    workload = bench.Workload(legs=2, rows_per_leg=8, k=60, limit=5, repeats=2, iterations=1)
    measurement = bench.measure(
        lambda: next(ticks), workload=workload, fusion=fusion, reference=reference
    )

    assert calls == ["fusion", "reference", "reference", "fusion"]
    assert measurement.samples == (
        bench.RepeatSample(first="fusion", fusion_ns=10.0, reference_ns=20.0),
        bench.RepeatSample(first="reference", fusion_ns=40.0, reference_ns=30.0),
    )


def test_budget_is_derived_from_the_recorded_ratio() -> None:
    baseline = bench.load_baseline()

    assert baseline.schema_version == bench.SCHEMA_VERSION
    assert baseline.operation == bench.OPERATION
    assert baseline.budget.multiplier == bench.BUDGET_MULTIPLIER
    assert baseline.measurement.fusion.min_ns > 0
    assert baseline.measurement.reference.min_ns > 0
    assert baseline.budget.ratio_limit == (baseline.measurement.ratio * bench.BUDGET_MULTIPLIER)
    assert baseline.workload == bench.DEFAULT_WORKLOAD


def test_gate_passes_for_a_measurement_equal_to_the_baseline() -> None:
    baseline = bench.load_baseline()
    result = bench.check_regression(baseline.measurement, baseline)

    assert result.passed is True
    assert result.measured_ratio == baseline.measurement.ratio
    assert result.ratio_limit == baseline.budget.ratio_limit


def test_gate_fails_for_a_deliberately_slowed_fusion(monkeypatch) -> None:
    baseline = bench.load_baseline()
    original = bench.reciprocal_rank_fusion

    def slowed(*args: object, **kwargs: object) -> object:
        for _ in range(2_000):
            original(*args, **kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(bench, "reciprocal_rank_fusion", slowed)
    workload = bench.Workload(legs=2, rows_per_leg=20, k=60, limit=5, repeats=3, iterations=5)
    measurement = bench.measure(time.perf_counter_ns, workload=workload)
    result = bench.check_regression(measurement, baseline)

    assert result.passed is False
    assert result.measured_ratio > result.ratio_limit


def test_cli_check_exits_nonzero_with_a_sabotaged_budget() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in (ROOT, ROOT / "apps/api/src"))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.operations.performance.rrf_baseline",
            "--check",
            "--budget-multiplier",
            "0.01",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 1
    assert "REGRESSION" in result.stdout


@pytest.mark.parametrize("mode", ["--record", "--check"])
@pytest.mark.parametrize("multiplier", ["nan", "inf", "-inf", "0"])
def test_cli_rejects_invalid_budgets_before_measurement(
    mode: str,
    multiplier: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def measure(*args: object, **kwargs: object) -> bench.Measurement:
        pytest.fail("invalid budget reached measurement")

    monkeypatch.setattr(bench, "measure", measure)
    output = tmp_path / "baseline.json"
    with pytest.raises(SystemExit) as error:
        bench.main([mode, "--output", str(output), f"--budget-multiplier={multiplier}"])

    assert error.value.code == 2
    assert "budget multiplier must be finite and positive" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("multiplier", [float("nan"), float("inf"), -1.0, 0.0])
def test_callable_gates_reject_invalid_budgets(multiplier: float) -> None:
    baseline = bench.load_baseline()

    with pytest.raises(ValueError, match="budget multiplier must be finite and positive"):
        bench.make_baseline(baseline.measurement, multiplier=multiplier)
    with pytest.raises(ValueError, match="budget multiplier must be finite and positive"):
        bench.check_regression(baseline.measurement, baseline, multiplier=multiplier)


def test_finite_multiplier_cannot_overflow_ratio_limit() -> None:
    baseline = bench.load_baseline()
    with pytest.raises(ValueError, match="budget ratio limit must be finite and positive"):
        bench.check_regression(baseline.measurement, baseline, multiplier=sys.float_info.max)


def test_check_uses_the_requested_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = bench.load_baseline()
    workload = replace(baseline.workload, iterations=7)
    custom = bench.make_baseline(baseline.measurement, workload=workload, multiplier=0.5)
    output = tmp_path / "custom.json"
    output.write_text(json.dumps(asdict(custom)), encoding="utf-8")

    def measure(_clock: object, *, workload: bench.Workload) -> bench.Measurement:
        assert workload == custom.workload
        return custom.measurement

    monkeypatch.setattr(bench, "measure", measure)

    assert bench.main(["--check", "--output", str(output)]) == 1
    assert "REGRESSION" in capsys.readouterr().out


def test_record_captures_commit_before_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = bench.load_baseline()
    head = "measured-commit"
    output = tmp_path / "baseline.json"

    def measure(_clock: object) -> bench.Measurement:
        nonlocal head
        head = "later-commit"
        return previous.measurement

    monkeypatch.setattr(bench, "_git_commit", lambda: head)
    monkeypatch.setattr(bench, "measure", measure)

    baseline = bench.record_baseline(output=output)
    assert baseline.environment.commit == "measured-commit"
    assert bench.load_baseline(output) == baseline


def test_failed_record_preserves_the_previous_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = bench.load_baseline()
    output = tmp_path / "baseline.json"
    output.write_text(json.dumps(asdict(previous)), encoding="utf-8")

    def fail_to_replace(source: Path, destination: Path) -> Path:
        assert destination == output
        assert bench.load_baseline(destination) == previous
        assert bench.load_baseline(source).budget.multiplier == pytest.approx(2.0)
        message = "simulated interruption before publication"
        raise OSError(message)

    monkeypatch.setattr(bench, "measure", lambda _clock: previous.measurement)
    monkeypatch.setattr(Path, "replace", fail_to_replace)

    with pytest.raises(OSError, match="simulated interruption"):
        bench.record_baseline(output=output, multiplier=2.0)

    assert bench.load_baseline(output) == previous
    assert set(tmp_path.iterdir()) <= {output, tmp_path / ".baseline.json.lock"}


def test_live_measurement_stays_within_the_recorded_budget() -> None:
    baseline = bench.load_baseline()
    measurement = bench.measure(time.perf_counter_ns, workload=baseline.workload)
    result = bench.check_regression(measurement, baseline)

    assert result.passed, (
        f"fusion/reference ratio {result.measured_ratio:.3f} exceeded {result.ratio_limit:.3f}"
    )


def test_gate_is_wired_into_local_and_ci_paths() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    workflow = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["test"]["steps"]

    assert _active_recipe(makefile, "perf-gate") == ["uv run pytest tests/performance/ -q"]
    assert "$(MAKE) perf-gate" in _active_recipe(makefile, "selfcheck")
    assert any(
        step.get("run") == "make perf-gate"
        and "if" not in step
        and step.get("continue-on-error", False) is False
        for step in steps
    )


def test_scratch_notes_are_retired_after_migration() -> None:
    assert not (ROOT / "tests/performance/todo.md").exists()
    assert not (ROOT / "tests/performance/hidden_info.md").exists()
    doc = (ROOT / "docs/code-maintainability/performance-baselines.md").read_text(encoding="utf-8")
    assert "trigram_search" in doc
    assert "reciprocal_rank_fusion" in doc
    assert "rrf_fusion.json" in doc
