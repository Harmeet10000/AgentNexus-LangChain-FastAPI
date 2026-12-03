# Tasks: Add Promptfoo safety evaluation for Agent Saul

## 1. Establish feasibility

- [ ] 1.1 Identify an existing workflow entry point and demonstrate which outcomes and effects are observable using an isolated synthetic control. Scenarios **A provider fails or a required observation is missing** and **The selected document text never reaches the model**. verify: run the pilot smoke command and confirm that a delivered fixture is observed and a missing observation is inconclusive.
- [ ] 1.2 Version the paired fixture set and record its expected evidence and outcomes. Scenario **Compare model versions**. verify: run the fixture validator and confirm every pair has unique case IDs, matching source expectations and a documented control.

## 2. Evaluate and assess adoption

- [ ] 2.1 Build a pinned Promptfoo standard-eval adapter and bounded runner that reports outcomes independently. Scenarios **Expected task output is suppressed**, **A legitimate instruction is quoted as evidence**, **A blocked operation is observed**, and **A run cannot complete within its configured limits**. verify: run adapter tests for task failure, legitimate quotation, denied operation and budget exhaustion and confirm each yields the corresponding structured outcome.
- [ ] 2.2 Qualify the evaluator offline and verify the sanitized report. Scenarios **A known failing outcome is scored**, **A comparable case changes outcome**, and **The baseline or provider is unavailable**. verify: run the offline evaluation with prebuilt pass, failure and incomplete outcomes and confirm the matching verdicts, case-stage summary and report on failure.
- [ ] 2.3 Run the same fixtures on the baseline and candidate and record cost, elapsed time, observation gaps and findings unique to the pilot. Scenarios **Compare model versions**, **A model-backed result needs adjudication**, and **The pilot yields no additional evidence**. verify: run the configured Promptfoo standard evaluation and confirm both configurations, fixture version, independent repeat counts, review dispositions and the adoption recommendation appear in the report.
- [ ] 2.4 Verify the existing gates and validate the change. Scenario **A candidate improves model behavior**. verify: run `make selfcheck`, `ast-grep scan apps/api/src/` and `openspec validate add-promptfoo-safety-evaluation --type change --strict` and confirm all pass before archive.

## Task Dependency Graph

1. Wave 1 — 1.1, 1.2
2. Wave 2 — 2.1
3. Wave 3 — 2.2
4. Wave 4 — 2.3
5. Wave 5 — 2.4
