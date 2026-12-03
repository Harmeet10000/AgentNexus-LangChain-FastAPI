# Change: Add Promptfoo safety evaluation for Agent Saul

**Class:** L

## Why

Agent Saul already exercises authorization, grounding, and ingestion invariants in CI. Assess whether a small, repeatable model-backed evaluation adds evidence about how the full workflow handles untrusted document text and whether model upgrades cause regressions.

## What Changes

- Propose a feasibility pilot using Promptfoo's standard evaluation runner, reviewed synthetic fixtures, and an isolated Agent Saul instance.
- Compare the current model and a candidate on the same fixture pairs. Observe grounded task completion and instruction adherence separately from server-enforced invariants.
- Record coverage, reproducibility, cost, and unique findings so maintainers can decide whether to adopt the runner or retain the existing Python harness alone.
- Validate the evaluator offline before spending model budget, and propose an advisory reporting workflow that gives maintainers enough context to triage results independently.

## Capabilities

### New Capabilities

- `promptfoo-safety-evaluation` — bounded, reproducible model-backed safety regression evaluation for Agent Saul.

### Modified Capabilities

## Impact

- **Code** — evaluation tooling and fixtures under `evals/` or the existing evaluation tooling area.
- **APIs** — exercise the existing workflow through a test entry point. No runtime API changes are proposed.
- **Dependencies** — evaluate an isolated, pinned Promptfoo dev dependency and an explicitly selected model provider.
- **Async flows** — use existing graph execution and review phases in a test harness. The pilot introduces no runtime consumers, events, or scheduled jobs.
