# Review: add-retrieval-feedback-console

**Class:** L

## Completeness
- [x] Every requirement has at least one scenario (`####`, WHEN/THEN).
- [x] Capture retries, concurrent decisions, cursor scope, legacy reads, queue staleness, unauthorized access, CSRF, reconnect loss, and rollback are covered.
- [x] Capture provenance is bound to a signed, expiring search-result context and rechecked against live principal/document authorization; clients cannot submit their own served IDs or evidence policy.
- [x] Queue page capacity is quantified: no more than 100 items per page.
- [x] No multi-condition decision table is needed; terminal decision behavior is first-writer-wins and covered by concurrency scenarios.

## Correctness
- [x] Requirements are externally observable and use SHALL/MUST.
- [x] `retrieval-feedback-loop` copies both complete existing requirement blocks before extending them; `retrieval-feedback-console` is a new capability because no main spec for the console existed.
- [x] `openspec validate add-retrieval-feedback-console --type change --strict` passes for the current artifact set.

## Standards
- [x] The design keeps HTTP thin, application orchestration in the documents feature, and storage behavior in persistence adapters.
- [x] Same-origin authentication and CSRF are assigned to the existing console/API boundary; reviewer and tenant authority remain server-derived.
- [x] No new secrets or external dependency are introduced.
- [x] Static source acceptance describes the capture control path; the manual browser walkthrough remains pending in `static-acceptance.md`.
- [x] Changed-source gates include Ruff, Ty, and ast-grep; existing backend test evidence remains historical and is not rerun for this task.
- [x] Design and ADR preserve the existing immutable audit and evaluation candidate boundaries.

## Risk
- [x] Migration and rollback are additive and default-off.
- [x] The design calls out the main unresolved implementation hazard: audit-fact and queue-index consistency must be transactional or repaired before enabling the feature.
- [x] Idempotency and one-decision-wins use persistent constraints, not only client-side guards.
- [x] Promotion explicitly retains `legal_sme_entailment="pending-sme"`; no online learning or automatic production-gate change is specified.

## Contracts
- [x] Discovery facts appear in spec scenarios. They are explicitly dropped from AsyncAPI because they are synchronous audit facts/projections, not asynchronous channels.
- [x] `contracts/asyncapi.yaml` contains the schema-prescribed no-async note; there are no async payloads or subscribers to version.

## VERDICT

INFO — No planning blocker found. During implementation, prove the queue index and immutable audit append share transaction semantics (or complete idempotent repair) before enabling the flag.
