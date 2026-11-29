# Change: Add a retrieval feedback reviewer console

**Class:** L

## Why

The backend already captures tenant-scoped retrieval signals and immutable reviewer decisions, but operators cannot discover pending signals or submit those decisions from a console. This change closes that operator gap with a bounded, same-origin workflow while keeping reviewed feedback out of production gates until a later evaluation refresh consumes it.

## What Changes

- Add a tenant-scoped pending-feedback queue with stable cursor pagination, bounded pages, minimum filters, and a response projection that exposes only fields permitted by the existing feedback capture contract.
- Add idempotent accept, reject, and citation-click capture controls to authorized search results, with clear success, retry, and failure states.
- Add a reviewer-only console flow to inspect pending signals and submit typed promote or reject decisions by `signal_id`, retaining immutable audit provenance and decision reasons with duplicate/race safety.
- Define a deterministic evaluation refresh/export projection that consumes only promoted cases and leaves automatic production gates unchanged; promoted cases retain `legal_sme_entailment="pending-sme"`.
- Reuse the production console shell and same-origin authentication where practical, while keeping feedback routes, application services, and queue projection separate from Agent Saul run/interrupt commands.
- Add feature-flagged, default-off rollout and rollback gates, tenant isolation, CSRF protection, redacted telemetry, accessibility, retry/reconnect behavior, and acceptance gates.
- Specify migration, indexing, and compatibility behavior for legacy captured audit records without changing contextual-preamble or section-hydration defaults.

## Scope / Non-Goals

In scope: the operator queue and decision workflow, same-origin console integration, feedback capture UX, and explicit evaluation input refresh.

Out of scope: legal SME adjudication, real-client data, automatic online learning, full-corpus repair or class-level quality measurement, changing contextual-preamble or section-hydration defaults, reopening completed hardening tasks 9.4/9.5, and unrelated Agent Saul run/interrupt/transcript console tasks.

## Capabilities

### New Capabilities

- `retrieval-feedback-console` — same-origin operator UI for capture feedback and reviewing pending retrieval signals.

### Modified Capabilities

- `retrieval-feedback-loop` — defines queue discovery, safe feedback capture UI, reviewer decisions, and evaluation refresh behavior over the existing capture-and-promote contract.

## Impact

- **Code**: documents feedback application service, HTTP DTO/router/dependency surface, audit read-model adapter, evaluation projection/export, production console shell, settings/serving, and focused acceptance coverage.
- **APIs**: additive tenant-scoped pending queue/read endpoint; `POST /search/feedback` now requires a signed, result-specific context from authorized search and no longer accepts browser-supplied query, served IDs, or evidence policy. `POST /search/feedback/review` remains the decision write.
- **Dependencies**: existing audit persistence, authorization context, evaluation golden-set schema, and console design system; no new external service is assumed.
- **Async flows**: no new event bus or AG-UI command channel; UI retries use idempotency and explicit decision conflict responses, with evaluation refresh consuming a frozen export/projection.
