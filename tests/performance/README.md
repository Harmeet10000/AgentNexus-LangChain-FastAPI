# Performance tests

This directory holds reproducible, in-process performance checks, not scratch notes.

- `test_rrf_baseline.py` enforces the reciprocal-rank fusion regression budget.
- `baseline/rrf_fusion.json` is the measured baseline it compares against.

The method, environment, budget rationale and migrated findings from the retired `todo.md` and `hidden_info.md` files live in [docs/code-maintainability/performance-baselines.md](../../docs/code-maintainability/performance-baselines.md). Raw `EXPLAIN` captures moved to [docs/code-maintainability/performance-evidence/](../../docs/code-maintainability/performance-evidence/).

Run the gate with `make perf-gate`; record a new baseline with `uv run python -m tools.operations.performance.rrf_baseline --record`.
