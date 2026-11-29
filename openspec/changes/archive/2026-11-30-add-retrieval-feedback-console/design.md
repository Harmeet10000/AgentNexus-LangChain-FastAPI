# Design: add-retrieval-feedback-console

The shared static console is built with Bun 1.4.4 and a text `bun.lock` v2.
Frontend verification uses `bun check --threads 4`, `bun run lint`,
`bun fmt --check`, a static build, dependency audit and lock hygiene checks.
Bun 1.4.4 provides the checker and formatter; ESLint remains because this
release's CLI does not ship the newer native lint command. Console behavior is
accepted through the documented manual walkthrough; no new frontend test code
is part of this change.

## Context

See `proposal.md` for the operator gap and `specs/` for observable contracts. The current feedback service appends tenant-tagged capture and decision facts through the audit recorder. Review currently reads the per-signal audit entries and then appends a decision; the check-then-append sequence does not itself make concurrent decisions atomic. The evaluation projection already consumes explicit promotions only, creates deterministic candidate IDs, and retains `legal_sme_entailment="pending-sme"`.

The existing production console plan serves a static SPA from the API origin, uses cookie authentication, and protects cookie-authenticated POSTs with a same-origin `Origin` check plus a required custom header (`ag-ui-copilotkit-console#D6`). This change reuses that shell/security posture while keeping its retrieval commands outside Agent Saul run state.

Capture controls live in a dedicated search-and-capture section of the
retrieval-feedback console because the Agent Saul transcript is not a source of
retrieval identity. The documents search response adds a result-specific signed
context only while the console flag is on. Its claims contain the bounded query,
one served chunk/document pair, evidence policy, authenticated tenant/user,
random response identity, and a 30-minute expiry. Capture accepts only this
context, signal kind, and idempotency key; it verifies signature and principal
binding, then passes identifiers through the existing current document
allowlist check. This token proves data provenance, not authorization. It
contains no answer or evidence body and is not stored in audit facts.

## Goals / Non-Goals

**Goals:**

- Make captures browsable and reviewable without expanding the audit content boundary.
- Make repeated capture requests effectively-once per user action and concurrent decisions first-writer-wins.
- Preserve the audit log as the immutable provenance source and use a bounded, tenant-indexed queue projection for reads.
- Make evaluation refresh explicit and reproducible, with no automatic gate or served-path change.

**Non-Goals:**

- Creating an event bus, websocket topic, AG-UI command, timer, or background reviewer workflow.
- Turning engineering review into legal SME adjudication or changing existing golden-set gate policy.
- Reopening deferred retrieval-roadmap tasks 9.4/9.5 or changing contextual-preamble and section-hydration defaults.

## Decisions

### D1 — Keep the audit facts authoritative and add a narrow queue index

**Choose:** append-only audit facts plus a tenant-keyed queue projection containing only `tenant_id`, `signal_id`, capture timestamp, kind, status, and idempotency identity. Hydrate the permitted query/served identifiers/evidence policy from the capture fact only after the queue query has selected an authorized page.

**Why:** the current audit service is the provenance boundary and already stores the feedback facts. A generic scan of audit history to assemble every page would have unbounded cost and weakly defined ordering. Copying the full capture payload into a second queue store increases sensitive-data duplication. A narrow index supports indexed tenant/action/status/date filtering while keeping the stored query and identifiers in the existing audit fact. The index and fact append must commit together; if the current audit adapter cannot provide that transaction, the implementation must use an idempotent projection repair path before enabling the flag.

**Alternatives:** query the complete audit log on every page (unbounded scan); duplicate the full signal payload in a new read table (extra content retention); make the UI page through all signals (no server-side tenant pagination guarantee).

### D2 — Make idempotency and review exclusivity persistence constraints

**Choose:** bind a random stable UI action key to one capture request and persist it under `(tenant_id, user_id, idempotency_key)` with a request fingerprint. Replays with the same fingerprint return the original `signal_id`; key reuse with different content conflicts. Enforce one terminal review fact per `signal_id` in the same transaction that updates the queue status. A transactionally enforced unique constraint/conditional insert is authoritative; service-level read-before-write remains a friendly precheck only.

**Why:** the current capture creates a fresh UUID each call, and the current review check can race between its read and append. UI single-flight alone cannot protect retries after a dropped response or two reviewers on separate clients. Storage-level uniqueness is the only reliable boundary across processes.

**Alternatives:** disable buttons only (does not survive retry or multiple clients); Redis-only idempotency (separate durability and expiry semantics from permanent audit facts); keep review read-then-append (permits two terminal decisions).

### D3 — Use keyset ordering and filter-bound opaque cursors

**Choose:** order by `(captured_at, signal_id)` and encode the last tuple, tenant identity, normalized filters, and cursor format version in an authenticated opaque cursor. Clamp page size to a documented server maximum. Apply all filters before the keyset predicate. Reject malformed or mismatched cursors.

**Why:** timestamp alone is not unique; adding signal ID yields a total order. Offset pagination shifts under concurrent writes. Binding tenant and filters avoids accidentally carrying a cursor into a broader or different query. Cursors contain no query/evidence text.

**Alternatives:** offset pages (rows move between pages); timestamp-only cursor (ties can duplicate or disappear); client-controlled tenant/filter values in cursor (cursor becomes an authority input).

### D4 — Extend the feedback API within the documents feature boundary

**Choose:** keep capture/review endpoints and their application service in the documents feature; add a reviewer queue query and, if required to resolve uncertain decisions, a tenant-scoped item status read there. Keep persistence adapters under the audit/documents adapter seam and keep the console under the existing production shell. The queue and result capture context are feature-flagged. The capture route requires a server-issued result context so clients cannot invent served identifiers or evidence policy; reviewer decision behavior remains compatible.

**Why:** retrieval feedback is already owned by `documents`, while audit is generic infrastructure. A separate console capability and route can reuse shell components without moving domain rules into Agent Saul. `DocumentAuthorizationDep` provides the live membership tenant, document allowlist, user identity, and role check; the handler ignores any client tenant as authority. A signed context carries data provenance while current authorization remains the authority check.

**Alternatives:** create a new standalone feedback feature (splits a small existing vertical slice and duplicates dependencies); place feedback commands inside `agent_saul` (couples unrelated lifecycle/identity); put tenant query semantics in generic audit (violates the audit slice's generic boundary).

### D5 — Refresh evaluations as an explicit frozen projection

**Choose:** the evaluation refresh reads one consistent audit snapshot, applies only valid promote facts, returns a new immutable `GoldenSet`, and writes/exports a versioned candidate input for the next evaluation run. It never edits checked-in goldens or flips production flags/gates. Preserve deterministic case/provenance IDs and the current `engineer_reviewed` plus `legal_sme_entailment="pending-sme"` distinction.

**Why:** the existing projection already returns a new set and filters for promoted facts; the operator loop should feed that existing seam without turning a reviewer click into an online learning update. Explicit export creates a reviewable artifact and makes evaluation input reproducible.

**Alternatives:** mutate canonical source JSONL during review (unreviewable request-time writes); automatically change production gates (promotion is not corpus-quality validation); mark legal entailment complete (misrepresents reviewer authority).

### D6 — Reuse same-origin shell and CSRF posture; keep feedback routes independent

**Choose:** render a distinct retrieval-feedback route within the existing production console shell. Use the API origin and existing access-token cookie; require an exact `Origin` match plus the established custom CSRF marker header on state-changing requests. Apply live reviewer authorization server-side on every queue and decision request. No AG-UI interrupt ID is accepted or emitted.

**Why:** one origin avoids a second cookie/CORS trust surface, while the custom header prevents a simple cross-site form POST. Live role checks avoid stale token claims. Separate URLs, services, and DTOs keep feedback decisions independent from Agent Saul run/interrupt semantics.

**Alternatives:** separate frontend origin (CORS and `SameSite=None` burden); client-side route hiding as authorization (not an enforcement boundary); reusing Agent Saul interrupt IDs (wrong identity and lifecycle).

### D7 — Make default-off rollback reversible

**Choose:** add a `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED` flag defaulting false. With it off, do not serve the new UI route, queue/status reads, or result capture contexts; reject context-based captures. Roll back by turning the flag off. Keep any queue/index migration additive and retain audit facts; do not require a destructive downgrade to disable the feature.

**Why:** this isolates operator exposure while preserving the already shipped backend contract and makes rollback independent of data restoration.

**Alternatives:** gate the existing reviewer-decision API with the console flag (would break current reviewer consumers); deploy UI before queue consistency gates (operators see incomplete state); drop the read index on rollback (unnecessary data operation and more risk).

## Risks / Trade-offs

- [Audit fact and queue projection can diverge on partial failure] → write both in one transaction; if the existing adapter boundary cannot, use an idempotent repair/reconciliation path and keep the flag off until consistency is proven.
- [Legacy audit rows may lack new idempotency metadata] → migration backfill from capture facts using their existing `signal_id`, tenant metadata, and audit timestamp; leave legacy idempotency key null and preserve them as readable; derive pending/reviewed from terminal decision facts in deterministic audit order.
- [Cursor pagination can drift when filters or timezone boundaries vary] → normalize dates to UTC, bind normalized filter hash to cursor, and pin `(captured_at, signal_id)` ordering.
- [Sensitive query data may leak through telemetry or browser persistence] → allowlist telemetry fields; never include query/evidence/answer values; keep query state in memory and clear it on logout or tenant switch.
- [Promotion may be mistaken for legal acceptance] → candidate quality tier and `pending-sme` remain explicit in the exported projection and UI copy.
- [Existing console implementation is moving independently] → use shell/layout exports only; new feedback API routes/services/read model must not depend on Agent Saul run, transcript, interrupt, or resume modules.

## Migration Plan

1. Add an additive queue/read-index migration and database constraints for idempotency and one terminal decision. Backfill from existing `retrieval_feedback.captured`, `.promoted`, and `.rejected` audit facts; derive status using the immutable terminal fact, preserve legacy rows without idempotency keys, and verify deterministic counts/IDs against audit facts.
2. Deploy API and migration with the console flag off. Reviewer decisions remain available; result capture contexts and context-based capture are refused, while new queue/status reads and UI remain hidden.
3. Run compatibility, tenant-isolation, duplicate/race, backfill, cursor, and projection checks against the migrated data. Reconcile any projection drift from audit facts before proceeding.
4. Deploy the console static bundle, still disabled. Enable for internal reviewers only after same-origin CSRF, redaction, accessibility, and rollback acceptance gates pass.
5. Refresh evaluation input explicitly and review the versioned candidate export; do not update a production gate as part of this rollout.

**Rollback:** set `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=false` and unmount the new route. Keep appended audit facts and the additive read index for later diagnosis/re-enable. Reviewer decisions and Agent Saul console behavior stay available; result-context capture is refused. No change to contextual-preamble or section-hydration defaults.

## Open Questions

- None that change the contract or approach. The exact database index DDL and frontend component names are implementation details; implementation must retain the uniqueness, ordering, content-boundary, and flag-off guarantees above.

## Blast Radius

| Symbol/module                                                                                       | Callers                                         | Dependents                                                                                                                       |
| --------------------------------------------------------------------------------------------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `RetrievalFeedbackService.capture/review` in `features/documents/application/retrieval/feedback.py` | Feedback HTTP router and dependency composition | Capture/review callers and unit/contract coverage; additive idempotency/reason/atomicity behavior must preserve existing callers |
| Feedback routes and DTOs in `features/documents/adapters/inbound/http/router.py` and `dto.py`       | Versioned documents API router                  | Existing API consumers; queue/status routes add a reader surface                                                                 |
| Feedback service dependencies in `features/documents/adapters/inbound/http/dependencies.py`         | Documents router                                | FastAPI app composition and tests                                                                                                |
| Audit read/record ports and persistence adapter under `features/audit/`                             | Feedback service and audit module composition   | Audit feature callers; keep queue semantics out of the generic audit API                                                         |
| `promote_reviewed_feedback` in `capabilities/ai/evaluation/retrieval_feedback.py`                   | Evaluation input/export builder                 | Golden-set consumers; preserve immutable set and candidate provenance                                                            |
| Production console shell/static route and feedback client route                                     | Authenticated browser console                   | Static serving and frontend build/acceptance gates; do not import Agent Saul command state                                       |

## Async Semantics

This change adds no asynchronous message transport. Capture, queue reads, review, and evaluation refresh are synchronous request/command operations; persisted audit entries are facts, not broker messages.

| Question                  | Decision                                                                                                                                                                                                              |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Delivery semantics        | Effectively-once capture per `(tenant, user, idempotency_key)`; exactly one terminal review fact per `signal_id`; evaluation refresh deduplicates by deterministic case ID.                                           |
| Ordering guarantees       | Queue total order `(captured_at UTC, signal_id)`; decision is one terminal state; export uses stable audit ordering and deterministic case IDs.                                                                       |
| Expiry / retry policy     | Audit facts and idempotency identities do not expire. The signed served-result context expires after 30 minutes; within that window the UI retries a capture with the same key after network failure. Review retries first reconcile current item status, then return the immutable receipt or conflict. |
| Payload schema versioning | HTTP DTO and opaque cursor format carry explicit versions; unknown cursor versions fail closed. Audit facts retain their existing schema and new metadata is additive.                                                |
| Read models while stale   | Queue projection is transactionally updated with audit facts. During migration/backfill or detected drift, keep the feature flag off; reconcile from audit before enabling.                                           |
