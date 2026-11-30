"""Reproducible in-process benchmark and regression gate for hybrid-search fusion."""

# ruff: noqa: T201 — CLI records and reports measurements on stdout
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess  # noqa: S404 — invokes the local Git executable only
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from filelock import FileLock

from app.capabilities.retrieval.fusion import RankedResultRow, reciprocal_rank_fusion

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Literal

ROOT = Path(__file__).resolve().parents[3]
HARNESS_PATH = Path(__file__).resolve()
BASELINE_PATH = ROOT / "tests/performance/baseline/rrf_fusion.json"
DOC_PATH = ROOT / "docs/code-maintainability/performance-baselines.md"

SCHEMA_VERSION = 1
OPERATION = "app.capabilities.retrieval.fusion.reciprocal_rank_fusion"
K = 60
LIMIT = 50
LEG_COUNT = 3
ROWS_PER_LEG = 200
REPEATS = 9
ITERATIONS = 400
BUDGET_MULTIPLIER = 4.0


@dataclass(frozen=True)
class Workload:
    legs: int
    rows_per_leg: int
    k: int
    limit: int
    repeats: int
    iterations: int


DEFAULT_WORKLOAD = Workload(
    legs=LEG_COUNT,
    rows_per_leg=ROWS_PER_LEG,
    k=K,
    limit=LIMIT,
    repeats=REPEATS,
    iterations=ITERATIONS,
)


@dataclass(frozen=True)
class Stats:
    min_ns: float
    median_ns: float
    p95_ns: float


@dataclass(frozen=True)
class RepeatSample:
    first: Literal["fusion", "reference"]
    fusion_ns: float
    reference_ns: float


@dataclass(frozen=True)
class Measurement:
    fusion: Stats
    reference: Stats
    samples: tuple[RepeatSample, ...] = ()

    @property
    def ratio(self) -> float:
        return self.fusion.min_ns / self.reference.min_ns


@dataclass(frozen=True)
class Environment:
    python_version: str
    implementation: str
    system: str
    release: str
    machine: str
    processor: str
    commit: str
    recorded_at_utc: str


@dataclass(frozen=True)
class Budget:
    multiplier: float
    ratio_limit: float


@dataclass(frozen=True)
class Baseline:
    schema_version: int
    operation: str
    workload: Workload
    environment: Environment
    measurement: Measurement
    budget: Budget


@dataclass(frozen=True)
class RegressionResult:
    passed: bool
    measured_ratio: float
    ratio_limit: float


def build_legs(
    *, legs: int = LEG_COUNT, rows_per_leg: int = ROWS_PER_LEG
) -> tuple[list[RankedResultRow], ...]:
    return tuple(
        [
            RankedResultRow(
                chunk_id=f"chunk-{(row + leg) % rows_per_leg:04d}",
                score=0.0,
                rank=row + 1,
            )
            for row in range(rows_per_leg)
        ]
        for leg in range(legs)
    )


def reference_rank(legs: tuple[list[RankedResultRow], ...], *, k: int, limit: int) -> None:
    scores: dict[str, float] = {}
    for leg in legs:
        for row in leg:
            scores[row.chunk_id] = scores.get(row.chunk_id, 0.0) + 1.0 / (k + row.rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    _ = ordered[:limit]


def _fusion_op(legs: tuple[list[RankedResultRow], ...], *, k: int, limit: int) -> list[object]:
    return list(reciprocal_rank_fusion(*legs, k=k, limit=limit))


def _stats(samples: Sequence[float]) -> Stats:
    ordered = sorted(samples)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return Stats(
        min_ns=ordered[0],
        median_ns=statistics.median(ordered),
        p95_ns=ordered[index],
    )


def _sample(
    clock: Callable[[], int],
    *,
    operation: Callable[..., object],
    legs: tuple[list[RankedResultRow], ...],
    k: int,
    limit: int,
    iterations: int,
) -> float:
    start = clock()
    for _ in range(iterations):
        operation(legs, k=k, limit=limit)
    return (clock() - start) / iterations


def measure(
    clock: Callable[[], int],
    *,
    workload: Workload = DEFAULT_WORKLOAD,
    legs: tuple[list[RankedResultRow], ...] | None = None,
    fusion: Callable[..., object] | None = None,
    reference: Callable[..., object] | None = None,
) -> Measurement:
    ranked_legs = build_legs(legs=workload.legs, rows_per_leg=workload.rows_per_leg)
    if legs is not None:
        ranked_legs = legs
    fusion_op = fusion if fusion is not None else _fusion_op
    reference_op = reference if reference is not None else reference_rank
    samples: list[RepeatSample] = []
    for repeat in range(workload.repeats):
        fusion_first = repeat % 2 == 0
        first_op, second_op = (
            (fusion_op, reference_op) if fusion_first else (reference_op, fusion_op)
        )
        first_ns, second_ns = (
            _sample(
                clock,
                operation=operation,
                legs=ranked_legs,
                k=workload.k,
                limit=workload.limit,
                iterations=workload.iterations,
            )
            for operation in (first_op, second_op)
        )
        samples.append(
            RepeatSample(
                first="fusion" if fusion_first else "reference",
                fusion_ns=first_ns if fusion_first else second_ns,
                reference_ns=second_ns if fusion_first else first_ns,
            )
        )
    return Measurement(
        fusion=_stats([sample.fusion_ns for sample in samples]),
        reference=_stats([sample.reference_ns for sample in samples]),
        samples=tuple(samples),
    )


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607 — Git is intentionally resolved from PATH
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def capture_environment(
    *, commit: str | None = None, recorded_at_utc: str | None = None
) -> Environment:
    return Environment(
        python_version=platform.python_version(),
        implementation=platform.python_implementation(),
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        processor=platform.processor() or "unreported",
        commit=commit if commit is not None else _git_commit(),
        recorded_at_utc=recorded_at_utc
        if recorded_at_utc is not None
        else datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _require_positive_finite(value: float, label: str) -> None:
    if not math.isfinite(value) or value <= 0:
        message = f"{label} must be finite and positive"
        raise ValueError(message)


def _budget_ratio_limit(measurement: Measurement, multiplier: float) -> float:
    _require_positive_finite(multiplier, "budget multiplier")
    ratio_limit = measurement.ratio * multiplier
    _require_positive_finite(ratio_limit, "budget ratio limit")
    return ratio_limit


def make_baseline(
    measurement: Measurement,
    *,
    environment: Environment | None = None,
    workload: Workload = DEFAULT_WORKLOAD,
    multiplier: float = BUDGET_MULTIPLIER,
) -> Baseline:
    ratio_limit = _budget_ratio_limit(measurement, multiplier)
    return Baseline(
        schema_version=SCHEMA_VERSION,
        operation=OPERATION,
        workload=workload,
        environment=environment if environment is not None else capture_environment(),
        measurement=measurement,
        budget=Budget(
            multiplier=multiplier,
            ratio_limit=ratio_limit,
        ),
    )


def record_baseline(
    *,
    clock: Callable[[], int] = time.perf_counter_ns,
    output: Path = BASELINE_PATH,
    multiplier: float = BUDGET_MULTIPLIER,
) -> Baseline:
    _require_positive_finite(multiplier, "budget multiplier")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(output.with_name(f".{output.name}.lock")):
        environment = capture_environment()
        baseline = make_baseline(measure(clock), environment=environment, multiplier=multiplier)
        contents = json.dumps(asdict(baseline), indent=2, sort_keys=True, allow_nan=False)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, delete_on_close=False
        ) as temporary:
            temporary.write(contents + "\n")
            temporary.close()
            Path(temporary.name).replace(output)
    return baseline


def load_baseline(path: Path = BASELINE_PATH) -> Baseline:
    data = json.loads(path.read_text(encoding="utf-8"))
    measurement = data["measurement"]
    return Baseline(
        schema_version=data["schema_version"],
        operation=data["operation"],
        workload=Workload(**data["workload"]),
        environment=Environment(**data["environment"]),
        measurement=Measurement(
            fusion=Stats(**measurement["fusion"]),
            reference=Stats(**measurement["reference"]),
            samples=tuple(RepeatSample(**sample) for sample in measurement.get("samples", ())),
        ),
        budget=Budget(**data["budget"]),
    )


def check_regression(
    measurement: Measurement,
    baseline: Baseline,
    *,
    multiplier: float | None = None,
) -> RegressionResult:
    factor = baseline.budget.multiplier if multiplier is None else multiplier
    ratio_limit = _budget_ratio_limit(baseline.measurement, factor)
    measured_ratio = measurement.ratio
    _require_positive_finite(measured_ratio, "measured ratio")
    return RegressionResult(
        passed=measured_ratio <= ratio_limit,
        measured_ratio=measured_ratio,
        ratio_limit=ratio_limit,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="write a fresh baseline")
    mode.add_argument("--check", action="store_true", help="check against the baseline")
    parser.add_argument("--budget-multiplier", type=float, default=None)
    parser.add_argument("--output", type=Path, default=BASELINE_PATH, help="baseline JSON path")
    args = parser.parse_args(argv)

    multiplier = args.budget_multiplier
    try:
        if multiplier is not None:
            _require_positive_finite(multiplier, "budget multiplier")
        if args.record:
            baseline = record_baseline(
                output=args.output,
                multiplier=BUDGET_MULTIPLIER if multiplier is None else multiplier,
            )
            print(json.dumps(asdict(baseline), indent=2, sort_keys=True, allow_nan=False))
            return 0

        baseline = load_baseline(args.output)
        if multiplier is None:
            multiplier = baseline.budget.multiplier
        _budget_ratio_limit(baseline.measurement, multiplier)
        measurement = measure(time.perf_counter_ns, workload=baseline.workload)
        result = check_regression(measurement, baseline, multiplier=multiplier)
    except ValueError as error:
        parser.error(str(error))

    print(
        f"ratio={result.measured_ratio:.3f} "
        f"limit={result.ratio_limit:.3f} "
        f"status={'pass' if result.passed else 'REGRESSION'}"
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
