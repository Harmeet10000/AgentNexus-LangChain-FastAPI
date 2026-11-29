# ADRs: add-retrieval-feedback-console

## ADR-001: Audit facts remain authoritative; queue index is a projection

- **Status:** proposed
- **Date:** 2026-11-28
- **Supersedes:** none

### Context

Feedback capture and review already append immutable facts through the audit feature. A reviewer queue needs tenant, status, kind, date filtering, and deterministic pagination without scanning the entire audit history or duplicating the full captured query/evidence-adjacent payload.

### Decision

Keep the append-only audit facts as the provenance source and maintain a narrow tenant-keyed queue index for page selection. The index must update transactionally with facts or remain disabled until an idempotent reconciliation path proves it consistent. Hydrate only the selected page's allowed capture fields from audit records.

### Alternatives

- Scan all audit entries per request: rejected because cost grows with unrelated audit history and pagination order is not a stable query contract.
- Duplicate full capture payload in the queue store: rejected because it expands sensitive-data copies and retention obligations.
- Move feedback into a new feature-owned source of truth: rejected because it splits existing audit ownership and complicates immutable provenance.

### Consequences

The queue index is rebuildable and additive; migration/backfill must reconcile against audit facts. Read performance and isolation improve, while transactional integration and drift detection become release gates.

## ADR-002: Persist idempotency and first-writer-wins decision constraints

- **Status:** proposed
- **Date:** 2026-11-28
- **Supersedes:** none

### Context

The existing capture path allocates a fresh signal UUID per call. The existing review path checks for a prior decision and appends afterward, which permits duplicate capture on uncertain retries and a race between reviewers.

### Decision

Persist a scoped idempotency identity for capture requests and enforce one terminal review decision for each signal at the storage transaction boundary. Same-key/same-request capture retries return the original signal; same-key/different-request reuse conflicts. A duplicate decision returns a conflict and never rewrites the immutable winner.

### Alternatives

- UI single-flight only: rejected because it cannot coordinate tabs, reviewers, processes, or retry after a lost response.
- Time-limited cache for idempotency: rejected because capture facts and reviewer decisions are permanent audit records.
- Service-level read-before-write only: rejected because concurrent requests can pass the read simultaneously.

### Consequences

Database uniqueness/conditional-write semantics and their migration need acceptance coverage. Reviewer decision clients remain compatible; capture clients must obtain a signed context from the enabled authorized search response, and the new console sends a stable idempotency key.

## ADR-003: Keep feedback operations outside Agent Saul run and interrupt state

- **Status:** proposed
- **Date:** 2026-11-28
- **Supersedes:** none

### Context

The active Agent Saul console owns run, transcript, and human-gate flows. Retrieval feedback has separate capture facts, tenant reviewer authority, and evaluation projection semantics.

### Decision

Mount retrieval feedback as a distinct same-origin console route and documents-feature API/read model. Identify decisions by `signal_id`; do not use AG-UI interrupt IDs, run IDs, or Agent Saul command state.

### Alternatives

- Add feedback as an Agent Saul interrupt: rejected because retrieval decisions are not graph pauses and need not belong to a run lifecycle.
- Build a separate origin: rejected because it duplicates the existing production console's authentication and CSRF surface.

### Consequences

The UI may reuse shell and design-system components, but feedback application services and reviewer state remain independently deployable behind their own default-off flag.

## ADR Review Verdict

- [x] Every durable decision in design.md is captured here, or no durable decision exists.
- [x] Every superseded decision names its prior change and ADR id.
- [x] No repository-level ADR file was created.

## ADR-004: Bind feedback capture to a server-issued served-result context

- **Status:** proposed
- **Date:** 2026-11-28
- **Supersedes:** the browser-supplied served-result fields in the initial capture DTO design

### Context

The reviewer console was separate from Agent Saul, whose transcript does not
provide the exact query, served chunk/document IDs, or evidence policy. The
existing capture request accepted those fields directly from the browser, so
the UI could accidentally or intentionally attribute feedback to a result the
server had not served.

### Decision

Issue a result-specific HMAC-signed context from an authorized document search
response. Bind the context to the live tenant and user, query, one exact served
chunk/document pair, evidence policy, random response identity, and a 30-minute
expiry. The capture endpoint accepts that context plus signal kind and an
idempotency key, validates it, and rechecks the current document allowlist. The
token is not authorization and does not grant reviewer or queue access. Keep
answer/evidence bodies out of its claims and the feedback fact.

### Alternatives

- Take query, served IDs, and evidence policy from the browser: rejected because
  the client could fabricate the retrieval provenance.
- Add controls to Agent Saul transcript rows: rejected because those rows do
  not carry the retrieval identities or evidence policy needed by feedback.
- Persist a server-side context table: rejected for this bounded use because a
  short-lived signed context reuses the deployment signing secret and does not
  add another persistence lifecycle.

### Consequences

The capture API request contract is intentionally tightened and clients must
search through an enabled authorized result surface first. Expiry limits replay
time; scoped idempotency handles uncertain retries within that window. Every
capture still consults live authorization, so a valid signature cannot preserve
revoked document access.
