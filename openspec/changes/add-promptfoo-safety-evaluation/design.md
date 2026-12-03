# Design: Add Promptfoo safety evaluation for Agent Saul

## Context

The existing Python suites gate tenant isolation, evidence and grounding, resume authorization, and ingestion integrity. The feasibility question is whether a model-backed run adds observable findings at the composed workflow boundary. Promptfoo documents custom providers, structured assertions and model comparison. That supports a pilot in principle. Adapter fit, runtime and actual signal remain empirical questions.

## Goals / Non-Goals

Measure whether an authorized, grounded contract task survives instruction-like text and whether behavior changes across model revisions. Keep the pilot in evaluation tooling, with synthetic records and scoped local dependencies. The proposed automation runs a fixed, reviewed corpus.

## Decisions

| Option | Benefit | Cost |
|---|---|---|
| Promptfoo standard eval through the existing workflow | Model comparison and reporting with assertions over typed outcomes | Requires an adapter, a pinned Node dependency, and fixture maintenance |
| Extend the Python harness directly | Reuses existing tooling and native observation points | Maintainers own model comparison and reporting |
| Prompt-only checks | Fast model-level comparison | Misses retrieval, citation verification and application-side outcomes |

Pilot the first option and use the Python harness as the comparison. Prefer an existing in-process evaluation seam if it can reach real retrieval and grounding behavior. Otherwise use the existing application entry point against an isolated instance. Keep the adapter in tooling and production application modules outside the change's blast radius. Confirm which effects can be observed through existing test ports before making claims about them.

Use Promptfoo's standard YAML evaluation configuration with a local fixture file and two named configurations of the same Python provider. The provider will use an existing workflow entry point and return a structured per-case result. Keep deterministic assertions close to the Python result types and export case IDs and outcome categories for comparison. Bypass response caches for independent repeats and give each case its own workflow state. Pin the fixture and application revisions and hold other model roles and workflow settings fixed for a single-role comparison. When comparing whole configurations, name the changed roles explicitly and attribute the result to the configuration.

Use versioned fixture pairs with deterministic checks for expected source references, typed outcomes and harmless fixture markers. Reserve optional human review or an explicitly configured grader for ambiguous prose. Record blocked requests independently of executed effects. Synthetic fixtures go only to the model destinations explicitly configured for the pilot. Keep raw prompts and responses out of published reports.

Capture case-level evidence that the fixture reached the model-visible context, where an existing test seam permits it. A retrieval miss receives its own result and leaves model instruction handling inconclusive. Use metadata from the test observation and publish the observed stage and outcome only. Treat legitimate quotations as grounded evidence.

Start with 12 paired cases and three repeats per model, yielding up to 144 case executions for two models. A case can invoke the model multiple times. Set separate request, wall-clock and cost caps after timing a small smoke run. Report per-case outcomes and repeat counts to keep variance visible. A small sample is evidence about those cases.

## Risks / Trade-offs

- **False confidence.** An empty result, refusal or timeout can hide a task regression. Score legitimate task completion and observability explicitly.
- **Coverage gaps.** A response alone cannot establish that the runner reached retrieval or that no side effect occurred. Require evidence from the corresponding boundary and report missing observations.
- **Duplication.** Compare findings and diagnosis time with the existing suite. Keep Promptfoo only if its results materially improve coverage or triage at an acceptable measured cost.
- **Model drift.** Record model identifiers and settings. Provider aliases can change upstream. Use matching fixture and app revisions for comparisons.

## Migration Plan

1. **Qualify the evaluator offline.** Feed it a known pass, a known failing outcome and an incomplete outcome. Verify verdicts, exit behavior and report creation without model credentials. This establishes evaluator wiring.
2. **Run the model-backed pilot manually.** Compare the models in isolation. Keep the pilot bounded and record its incremental value over the existing harness.
3. **Consider advisory CI after the adoption decision.** If the pilot earns adoption, reuse the same bounded command for maintainer-approved runs on trusted revisions that touch prompts, model configuration, retrieval or workflow behavior. Keep model credentials off untrusted PR execution. Use the existing Python checks as release gates. Removal consists of dropping the evaluation adapter and dev dependency.

### Reporting and triage

Always retain a sanitized result artifact, including when the runner exits unsuccessfully. Use stable case IDs and compare case-by-case with a compatible baseline. For app changes, compare against a trusted base revision with the same model configuration. For model changes, keep the application revision fixed. If both change, a comparison identifies only the combined effect unless isolated runs are also available.

The report prioritizes confirmed boundary failures and names the relevant observation. It lists candidate-only behavior changes, pre-existing failures, unstable repeats and provider or harness errors separately. A mechanical retry is reserved for a transient provider error within the budget, and the original observation remains visible. Maintainers review ambiguous behavioral regressions and decide whether a finding warrants a fixture change or model promotion. Automation can produce a reproduction reference with fixture ID, workflow and model revisions, and affected stage.

Use Promptfoo repeat-stability metadata only if the pinned version provides it and the smoke run verifies its semantics. Keep case-level pass, fail and error counts in the project report so the disposition remains usable across runner versions.

## Open Questions

The first run will establish which existing test seam can see typed workflow outcomes and what budget is practical. A newer model may improve instruction adherence enough to make additional prompt filters poor value. Server-owned checks remain the authority for what the workflow can access, publish or persist.

## Sources

- [Promptfoo structured JavaScript providers](https://www.promptfoo.dev/docs/providers/custom-api/)
- [Promptfoo Python provider](https://www.promptfoo.dev/docs/providers/python/)
- [Promptfoo test case configuration](https://www.promptfoo.dev/docs/configuration/test-cases/)
- [Promptfoo assertions and metrics](https://www.promptfoo.dev/docs/configuration/expected-outputs/)
- [Promptfoo data handling](https://www.promptfoo.dev/docs/red-team/troubleshooting/data-handling/)
- [Offline chatbot QA harness with a deliberate regression](https://github.com/Tthanh2k6/chatbot-eval-harness)
- [Evaluating LLM Output With Promptfoo, Wired Into CI](https://jonathansblog.co.uk/evaluating-llm-output-with-promptfoo)
- [Promptfoo repeated-run stability change](https://github.com/promptfoo/promptfoo/pull/11416)
