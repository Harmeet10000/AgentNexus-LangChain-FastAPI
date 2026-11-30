# Coverage regression gate

This file records the measured basis for `[tool.coverage.report].fail_under`
in `pyproject.toml`. The 50% floor it replaced was a placeholder: it was never
derived from a run of this repository, and plain `uv run pytest` never measured
coverage at all, so the number did not describe the normal local workflow.

## Measured baseline

- Tree: commit `e5e3b1e5` (before this gate was added), 2026-11-30.
- Command: the CI-equivalent coverage invocation —
  `uv run pytest tests/ -q --cov=app --cov=database --cov-report=term`
  (the same `--cov` scope and config-derived floor used by `make coverage`).
  Two measurement-only adjustments were needed on this machine:
  `--timeout=120` and deselecting
  `tests/unit/platform/worker/test_runtime_isolation.py::test_fresh_role_process_loads_only_its_wire_names_without_provisioning`,
  a subprocess test whose 120 s child import exceeds the configured 60 s pytest
  timeout under local load. Neither changes the measured set of source lines.
- Result: **68.64%** (34,740 of 50,614 measured lines), with 3,108 passed,
  1 skipped and 95 deselected (92 from `addopts` plus the one timeout-prone
  test). Six tests failed for pre-existing environment reasons unrelated to
  coverage: an incompletely provisioned local `.env.development`, no
  network/DNS for the password-reset integration test, a missing Gemini API
  key, and two documented-value drift assertions (Redis pool cap and Graphiti
  embedder batching). Their failures do not lower the measured percentage;
  the gate is a coverage floor, not a proxy for test health.
- Local collection caveat: `icecream` installs a top-level `tests` package,
  which shadows this repo's namespace `tests/` directory for the three test
  modules that import `tests.unit.*`. The measurement used a temporary
  `PYTHONPATH` shim outside the repository; no tracked file was changed for it.

## Scope and exclusions

The gate measures the two importable runtime packages, `app` and `database`,
under `apps/api/src` — exactly what CI already requested with
`--cov=app --cov=database`, and now what `make coverage` requests too. This
keeps Alembic revisions, `evals/`, tooling and third-party code out of the
denominator without introducing new omit rules that would move the goalposts.

Exclusions already in force are those in `[tool.coverage.run].omit` (test
files, `__pycache__`, migrations, virtualenvs) and
`[tool.coverage.report].exclude_lines` (pragma and unreachable-code markers).
`app/examples/*` remains in scope even though `ty` excludes it: removing a
low-coverage directory to raise the number would make this a target change,
not a regression guard. If the project later decides demos are not shipped
code, that decision needs a fresh measured baseline in this file.

## Threshold and why

`fail_under = 68` is the measured 68.64% rounded down to a whole percent. The
0.64-point headroom absorbs small environment-dependent differences (which
branches import, one deselected subprocess test) while still failing any drop
of more than about one point. 50% was arbitrary and allowed a third of the
codebase to rot unnoticed; 75–85% would fail on the current tree and would be
an aspiration, not a regression gate. No diff-cover or per-package threshold
is added: neither has an existing tool in this repository, and a single floor
over the shipped packages is enough to catch a real coverage regression.

## Enforcement and verification

- Local: `make coverage` runs the gate; `make selfcheck` calls that same target.
- CI: `.github/workflows/test.yml` calls `make coverage`, so local and CI use
  one set of flags. It still emits lcov/html for Codecov and the artifact step.
- `tests/unit/test_coverage_gate.py` pins the recorded baseline, the floor, and
  the local/CI wiring so documentation and configuration cannot drift apart.
- To prove the gate fails: override the floor on a small selection, e.g.
  `uv run pytest tests/unit/test_coverage_gate.py -q --cov=app --cov=database --cov-fail-under=100`.
  It exits non-zero with "Required test coverage of 100% not reached"; no
  sabotage change is committed.
- To raise the floor, re-run `make coverage` on a clean tree, record the new
  measured value here with its command and commit, then update the floor and
  the pin in the same change. A drop in coverage is fixed with tests, not by
  lowering this number.
