# Design for the expanded console

## Context

The console currently owns an AG-UI client, tenant bootstrap, document preflight, transcript reads, and a separately gated feedback surface. FastAPI serves the built application under `/console`. See the proposal for the product scope.

## Goals and boundaries

Provide coherent task-driven navigation and one authoritative owner for each kind of state. Browser routes follow the same-origin cookie and backend authorization model. The console routes integrate service protocols through their existing caller contracts.

Include restricted operator workflows for explicitly selected service-only operations. Record each selected endpoint, permitted operator action, and server-enforced authorization rule before wiring its console workflow. The user selected restricted invoice credit application under live platform-admin authority; the Razorpay webhook remains a provider callback without a browser workflow.

## Decisions

| Decision                                                                  | Benefits                                                                                                    | Trade-offs                                                                                               |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Bootstrap from `Projects/Production-grade-react-template/src`             | Adopt its route, layout, component, and feature ownership while keeping the existing entry point deployable | Align imported shadcn primitives with the console's Tailwind and Bun versions                            |
| Shared shadcn primitives with feature-owned views                         | Consistent keyboard and focus behavior. Each page can present the right controls for its workflow           | Requires shared component conventions and acceptance tests                                               |
| One Outcome at the UI boundary plus Effect TS for lifecycle orchestration | Typed, composable failures and cancellation for streams, polling, refresh, and reconciliation               | Maintain a single runtime boundary and keep pure reducers and simple rendering free of runtime machinery |
| Canonical v2 integrations owned by feature adapters                       | Coverage can be audited without exposing transport details to users                                         | Compatibility and service operations still need explicit inventory ownership                             |
| Retain the existing AG-UI client as stream owner                          | Preserves the stream and resume contract                                                                    | Transition existing RunProvider state into one discriminated reducer and scope callbacks to an attempt   |
| Use shadcn's Radix AI Elements patterns as presentational Agent Saul chat components and Sonner for transient feedback | Reuses keyboard-aware message, scroller, composer, and toast patterns while preserving feature state ownership | Copy/adapt the Radix registry examples to the installed console stack; avoid AI SDK helpers and duplicate theme or run state |

### Development and production serving

Use two explicit local origins: FastAPI on `127.0.0.1:5000` and Vite on
`127.0.0.1:5173`. Start FastAPI with `AGENT_CONSOLE_ENABLED=true` for the
console API and production-mount acceptance. The development document itself
still comes from Vite. Start Vite with `--host 127.0.0.1 --port 5173
--strictPort`; the fixed loopback bind avoids accidental LAN exposure and a
silent port shift that would change the browser origin. Open
`http://127.0.0.1:5173/console/`. Keep the existing `/console/` Vite base and
relative `/api` proxy to FastAPI with `changeOrigin: false`; the proxy preserves
the incoming `Host`, path, cookie headers, and `X-Agent-Console` marker, so
FastAPI evaluates its normal same-origin checks against the browser-facing Vite
origin. Do not add CORS or broaden forwarded-header trust for this workflow.
The proxy also carries the AG-UI `text/event-stream` response through, including
heartbeats, without introducing a second run owner or buffering layer.

Production remains a separate delivery path: FastAPI serves the compiled
`apps/console/dist` bundle at `/console/` behind the existing feature flag and
only when `index.html` exists. Its current CSP, HTML revalidation, and
content-hashed immutable asset policy remain authoritative. Vite and its HMR
client are development-only; a build-under-CSP acceptance verifies the emitted
bundle and does not run Vite in production.

### Effect v4.1.7 package decision

See [Effect v4.1.7 package audit](effect-v4-package-audit.md) for the pinned
package and module inventory and source links. Keep `effect@4.1.7` as the only
Effect runtime dependency. The zero-byte declaration files were local install
corruption: the official npm tarball matched the Bun lock SRI and contained
healthy declarations, while a frozen install left the corrupted files intact.
The verified tarball was overlaid into ignored `node_modules`, with no
dependency or lockfile change. Use native Effect Schema/Result at migrated
boundaries that receive `unknown`, preserve the existing `Outcome` envelope,
and translate decode failures to `protocol` (or `ambiguous` for a mutation).
Keep native TypeScript
discriminated unions for UI state and use exhaustive `never` checks at reducers.
`Data`, `Match`, `Option`, and `Result` are available when their semantics fit,
but do not wrap the established `Outcome` a second time or add branded IDs that
only restate unchecked strings. Use `Effect` and scoped fibers only where a
workflow coordinates cancellation, bounded polling, or multiple dependent
effects; inject `Clock`/`Schedule` when deterministic timing or bounded retry
policy is required. Keep simple request adapters and pure transitions direct.

Do not move browser HTTP to Effect `HttpClient`/`HttpApi` or replace the AG-UI
client in this change. Those abstractions do not themselves preserve this
console's same-origin credentials, tenant header rules, identity epoch, or
server authority. Keep `fetchConsole` as the one HTTP security boundary and
keep `RunProvider`/`@ag-ui/client` as the only AG-UI phase owner. Static types
constrain code; runtime schema decoding checks received bytes. Neither makes a
network request deterministic or proves authorization.

Migrate contracts incrementally by feature seam: account session identity,
Search/ingestion, document lifecycle reads, bounded crawler reads, and Agent Saul
preflight/session/interrupt reads. A migrated response has one decoder at its
feature API boundary; components consume the decoded result rather than
re-parsing it. Preserve `Outcome` failure meaning: malformed successful reads
are protocol failures, while malformed successful mutation responses are
ambiguous because the server may already have committed the command. A canceled
or superseded attempt cannot publish its decoded value. This inventory maps the
larger rollout to existing feature tasks 2.2, 2.3, and 2.6; it does not add
test-only work or authorize expansion to restricted operator endpoints.

Use TanStack Router shell patterns with a `/console` basename and explicit route guards. React Hook Form and Zod can provide form ergonomics and boundary validation. Keep feature state and server data in memory. If the template's query utilities are adopted, scope keys to identity epoch and tenant, clear prior data synchronously, and disable automatic mutation retry. Keep server-derived state in one cache, if used.

### Console source layout

The template groups screen entry points in `routes/`, shared framing in `layouts/`, reusable view components in `components/`, and domain screens, controls, and contracts in `features/`. Adopt that structure for the console in place. `main.tsx` mounts the route composition. `routes/` owns matching, history, and protected route admission. `layouts/workspace/` owns the workspace frame and presentation styles. `features/` groups Account, Agent Saul, Billing, Crawler, Documents, Retrieval Feedback, Search, and the home screen. Tenant identity belongs to the account feature and uses a shared tenant request context. Cross-feature HTTP infrastructure belongs to `lib/http/` and reusable request lifecycle behavior to `hooks/`. Shared shadcn primitives belong to `components/ui/`, with result and accessibility presenters in `components/common/`.

Production imports follow the new owners directly. Existing fixture imports retain narrow re-exports at their source paths so the move can preserve those files byte for byte. The console keeps its existing cookie-only session, Outcome and Effect transport, AG-UI transport, browser history implementation, build pipeline, and deployment paths.

Primary navigation groups Documents, Agent Saul, Search, and Crawler as work, and Account and Billing as settings. Administration appears only where server-granted information supports it. Default landing prioritizes recent work and primary actions. Lists offer filters, stable cursor pagination, and status text. Details keep the actionable status beside the primary control. Use labeled shadcn forms, tables, tabs, dialogs, alerts, and skeletons, with explicit focus restoration and live region announcements. Destructive actions identify the target and consequence before confirmation.

Map HTTP errors, backend codes, decode failures, cancellation, and ambiguous command outcomes to a closed `Outcome<A, E>` (success or typed failure) at the feature UI boundary. Effect's typed failure channel stays internal to workflows. Cancellation is explicit in the UI lifecycle and may require reconciliation after dispatch. Use discriminated unions with payloads on the variants that own them, exhaustive reducers and renderers, and pure transition tests. Independent state regions are allowed when their invariants are independent.

Request identity includes the current authenticated context epoch, resource key, and attempt. Scope AbortControllers, stream callbacks, and Effect fibers to that tuple. Discard events from superseded attempts even if abort arrived late. Data can become stale while still visible to the same principal. On an authority transition, old content clears immediately. Reconcile ambiguous writes using a scoped read and any endpoint-declared idempotency key. Keep at most one local in-flight command per resource/action. Preserve user draft input in memory where safe.

SSE order is per phase connection. A phase can end in success, error, cancellation, or interrupt, and a resume initiates a fresh phase for the same thread. Reconnect through transcript and server state. Polling uses bounded backoff, respects Retry-After where available, and stops on terminal state, navigation, authority change, or expiry. A provider callback is a signal to read current billing state. Observations may repeat and are idempotent to apply per attempt. No new durable delivery guarantee applies. Validate existing wire schemas at the boundary and handle incompatible shapes as typed protocol failures.

### Restricted invoice credit application

Expose invoice lookup and credit application to an operator through dedicated
`GET /api/v2/admin/billing/credits/invoices/{invoice_id}` and
`POST /api/v2/admin/billing/credits/apply-to-invoice` operations guarded by the
same live `UserRole.ADMIN` authority used for administrative credit grants.
That role is platform-wide in the current auth contract. Billing invoices have
an owner but no tenant key, so the workflow is limited to this existing
platform-admin scope; it must not infer tenant membership from request data or
add a new tenant-level permission. The customer-facing
`POST /api/v2/credits/apply-to-invoice` remains verified-user and owner-scoped.

The operator request contains only the invoice identifier and is admitted only
from the marked same-origin cookie transport (`Origin`, `X-Agent-Console`, no
bearer header). The handler passes
the authenticated operator identity to a dedicated application operation;
that operation locks the invoice, derives its owner from the locked row, and
reuses the existing owner-checked credit transaction. It accepts no owner,
amount, balance, or provider receipt from the browser. Owner identity remains
an independent invariant inside the transaction. The append-only billing audit
entry identifies the invoice and owner as the subject and the operator as the
actor; credit consumption and audit append share the existing transaction. A
confirmed no-credit operator attempt is also recorded as `credit.no_available`
in that transaction, while ordinary owner no-op behavior remains unchanged.

The billing admin panel accepts an invoice identifier and obtains a narrow
server summary containing only the invoice id/number, status, total and existing
credit applied as integer paisa, and currency. This lets an administrator select a target
invoice without widening the ordinary owner-scoped invoice list or leaking
buyer tax details, line items, or PDF URLs. The panel exposes an explicit
operator action only when the signed-in server session has `canAdminister`.
The action warns that all available owner credits may be consumed up to the
authoritative invoice total. Confirmation is required.
The client uses the typed `Outcome` lifecycle and one attempt per selected
invoice. Pending blocks duplicate submission; a confirmed response reports the
server-returned amount and cash due. No available credits and definite
validation/authorization failures are distinct outcomes. An ambiguous response
does not retry: the client performs an owner-authorized invoice read and
reconciles its persisted `creditAppliedPaisa` projection, leaving the action blocked
and explicitly unresolved if that read cannot establish the result. Identity
or selected-invoice changes clear transient mutation state.

This operation performs no provider call. Razorpay remains a provider callback;
the browser cannot trigger webhook settlement, supply a receipt, or choose an
amount. The original internal route and its owner-scoped service contract remain
compatible.

### Agent Saul chat presentation and toast policy

Use the Radix variants of the official [AI Elements Chat](https://ui.shadcn.com/docs/ai-elements/radix/chat), [Message](https://ui.shadcn.com/docs/ai-elements/radix/message), [Prompt Input](https://ui.shadcn.com/docs/ai-elements/radix/prompt-input), and the supporting [Message Scroller](https://ui.shadcn.com/docs/components/radix/message-scroller) as copy-in presentation patterns, adapting them under the existing `features/agent-saul/{pages,components,state,api}/` ownership. The scroller follows output only while the user is at the live edge. Its live-edge decision must use the reader position before transcript or evidence-drawer layout changes; readers above the edge retain their position and get a keyboard-accessible Jump to latest action, with reduced-motion behavior. Prompt Input is a labeled controlled textarea with explicit pending/running/interrupt states; preserve IME-safe submission and the current Ctrl/Meta+Enter convention (do not adopt the example's Enter-to-send behavior without handling composition). Suggested starters are only enabled after server-confirmed document scope; selecting one writes editable draft text and focuses the composer without submitting or changing scope.

Use the Radix [Questionnaire](https://ui.shadcn.com/docs/components/radix/questionnaire) only where it expresses already-supported bounded interrupt answers, and [Confirmation](https://ui.shadcn.com/docs/ai-elements/radix/confirmation) only where the current interrupt schema expresses a yes/no decision. Keep `DecisionGate`'s existing payload validation and resume constraints. A persistent Action required affordance points to and focuses the current authorized prompt; its valid-answer count is recomputed against the current server-authorized interrupt set, with blockers explained inline beside Resume. A submitted choice remains pending until its correlated phase or authorized current-state read confirms it. Do not add the upstream AI SDK helper, `useChat`, a new stream client, or controls for file attachments/model selection/tools the current backend does not provide. Do not render Chain of Thought or Reasoning; use only the existing user-visible assistant output, authorized transcript, and explicitly projected progress. Progress labels are an allowlist over active-thread/phase-correlated AG-UI run, step, activity, and status observations; a closed step is not run success, completed activity history is collapsible, unknown event types render a generic safe fallback, and no ETA or percentage is inferred. Preserve the safe Markdown renderer rather than enabling raw HTML.

Install/adapt the shadcn Radix [Sonner](https://ui.shadcn.com/docs/components/radix/sonner) primitive at `components/ui/sonner.tsx` and mount a single `Toaster` at the console composition root. Route only typed, confirmed successes and useful retryable transient errors to Sonner; keep accepted, pending, interrupted, unconfirmed, validation, authorization, and reconciliation state inline. Deduplicate by operation attempt and outcome; progress chunks and poll reads never emit individual notifications. Retry actions are allowed only for operations whose existing outcome contract says they are safe to repeat. The toast presentation reads the theme and reduced-motion attributes already written by Agent Saul preferences; it creates no parallel theme preference store. Keep copy and toast actions free of secrets and raw backend payloads. Verify its Radix implementation and generated styles under the production CSP.

### Agent Saul review workspace and product interactions

The review workspace is one owner-authorized session flow with distinct
presentation surfaces: **Needs attention / Recent history** select a session;
the review canvas identifies its authorized document and safe current stage;
the evidence panel/drawer shows grounded findings and citations; plan,
clarification, and report review each use the current interrupt type; document
intake and OCR remediation hand off to the existing authorized upload flow; and
the finalized report sits beside the separately paginated transcript and its
NDJSON export. These surfaces do not own separate run state. `RunProvider`
continues to own each `@ag-ui/client` run/resume phase, and `fetchConsole`
continues to own same-origin HTTP.

The present session list projects `sessionId`, `documentScope`, status,
`updatedAt`, `attentionRequired`, and `interruptReason`. Preflight returns a
primary document and authorized document scope. The active run projection
exposes safe typed lifecycle events, plan/step/readiness patches, and current
interrupts; the event projector filters graph events against the bounded
`GRAPH_NODE_NAMES` set. The names in that set are backend dispatch details,
not a user-facing graph. Render a small stable stage vocabulary from projected
status, plan, step, and readiness; include no raw node names, inferred ETA, or
fake percentage. Keep phase/run correlation so a late event cannot move the
selected session's stage. A step-finished observation closes that step only;
successful completion comes from the authoritative terminal run outcome. A
quiet waiting indicator can communicate an active silent phase without a
fabricated clock or progress estimate. The application service consumes LangGraph
`astream_events` v2 and emits only mapped events through its sink; the AG-UI
SSE adapter and legacy WebSocket adapter encode that shared projection into
different wire payloads. The current console uses AG-UI `HttpAgent` directly,
so its browser contract is the AG-UI encoder, not the legacy WebSocket shape.

The finding context on a human-review interrupt carries finding ID, category,
label, support status, evidence handles, and permitted override outcomes. It
does not include evidence text. `EvidenceRef` deliberately excludes source
content while retaining version/page/contract metadata. Use an existing
owner-authorized evidence read for the verified quote; if the frontend's
decision contract does not expose required finding detail, add only a bounded,
thread-authorized finding/evidence projection. Likewise, `FinalReport` has a
typed domain model, but the current console reads session summary, transcript,
current interrupts, and terminal stream events rather than a stable report
resource. A stable approved-report surface therefore depends on a bounded
owner-authorized final-report read if no existing route provides it. Neither
transcript prose, `run_terminal.summary`, nor `StepFinished.output_keys` are
substitutes for report/evidence facts.

The additive evidence route is
`GET /api/v2/agent-saul/sessions/{session_id}/evidence/{evidence_id}`. It first
resolves the owner/tenant session metadata, intersects its persisted document
scope with the current server-derived document capability, and lets the
evidence service take run/checkpoint identity only from the stored opaque
handle. That service rechecks the current chunk, version, pipeline, and
contract identity. The transport returns one clipped excerpt (1,200
characters), short preamble (300 characters), and safe citation provenance;
run/checkpoint identifiers stay internal. The console still validates each
returned shape at its API boundary.

The review workspace shows two independently verified facts: **Findings
reviewed** comes from the durable `HUMAN_REVIEW_REQUIRED` decision recorded by
`_apply_resume` before `human_review_node` permits finalization, while
**Report finalized** comes from the exact durable graph checkpoint containing
the `FinalReport` produced by `finalization_node`. The former is not approval
of the latter, and this product flow adds no report-approval interrupt or
second approval action.

The transcript row's `source_checkpoint_id` identifies the analysis-review
checkpoint, not the later report. The terminal transcript projection stores
only a report summary (and optional memory reference), so neither is a report
body or finalization proof. The report read must obtain the authoritative
`FinalReport` from its persisted graph checkpoint and establish that the
report belongs to a finalized generation. Use a bounded, backward-compatible
finalization provenance marker on newly generated reports if the existing
durable checkpoint/state shape does not itself distinguish a finalization
result. The marker and server-generated report-generation ID are written only
after report validation in `finalization_node`; the ID is scoped to the
authorized thread and the persisted checkpoint still supplies the durable
read boundary. Do not retrofit either value onto legacy reports.

Add an owner/tenant/thread-authorized bounded report read that resolves the
persisted session, intersects its document scope with current document
authority, and reads only an exact durable report checkpoint. Return report
content with `findingsReviewed` and `reportFinalized` as separate facts, each
with only its own verified provenance. A legacy analysis-review fact can
establish `findingsReviewed` only when its persisted record identifies the
`human_review_required` interrupt and the record is still available. New audit
rows carry this type in their existing metadata; older untyped rows remain
unavailable because plan approvals use the same audit kind. Such review never
establishes `reportFinalized`; a valid finalization marker/checkpoint never
establishes that findings were reviewed. Missing, mismatched, erased,
unauthorized, or unreadable data stays unavailable, and absence of a report
stays absent. Never infer either fact from terminal status, summary prose,
reviewer identity/role, `FinalReport` contents alone, or content equality.

Session summaries also cannot currently identify a primary document: the
transcript persistence row/read model stores `document_scope`, but has no
`primary_doc_id` field, and the existing session creation path does not write
that value into transcript metadata. The active graph state has a
`primary_doc_id`, but the session list does not read or project that
checkpoint. Scope order is not a substitute. Keep `primaryDocumentId` absent
until a bounded owner-authorized checkpoint projection is wired and confirms
that the primary document is still in the persisted session scope and current
document authorization; this can avoid a migration if that checkpoint read is
reliable. The OCR handoff likewise stays unavailable when its interrupt lacks
a server-projected affected document or safe return destination.

Do not imply team/peer reviewer roles, reviewer preferences, or capabilities
that are not present in the current authorization and response contracts.
History and transcript remain owner-scoped. Re-upload navigation is a handoff;
upload requires a separate explicit action, ingestion remains pending until its
authoritative status read is terminal, and return to review rechecks current
session ownership and document authorization. Distinguish a missing or
incomplete coverage fact from a negative finding. Keep transcript export
separately paginated/downloadable and identity-scoped.

Implementation sequence: build the review surfaces and any required narrow
authorized projections; verify the five journeys in the browser at wide and
narrow sizes, including reload, stale interrupt, and incomplete-evidence
states; then make a dedicated visual/focus/motion polish pass. The verification
pass confirms interaction truth and authorization first; visual refinements
must not change server authority or introduce a second state owner.

The current UI has no Zustand dependency/store. A future UI change will add Zustand for shared, client-only preferences or view state that cross route boundaries (for example, density, pane layout, or sidebar preferences). Keep such state feature-scoped where possible. This follow-up does not replace Effect for explicit workflow scopes and typed failures, server ownership of session/tenant state, or `RunProvider` as the sole AG-UI owner; do not add or install Zustand as part of this change.

## Risks and trade-offs

- The template's dependency and auth choices need an adoption audit. Port reviewed components and conventions into the current build, and verify the deployed CSP, direct links, and asset paths.
- Backend status may be stale or unavailable after ambiguous writes. Present reconciliation or unknown state and keep incompatible actions disabled.
- Some API operations can require an existing external operator gate. Record those release checks with their owners and retain hermetic coverage.

## Migration plan

Build the shell behind the existing console flag, integrate features in slices, and deploy the static bundle through the existing mount. Verify the current Agent Saul and feedback experience after each slice. Roll back by restoring the prior static bundle or disabling the existing console flag if the mount itself needs to be withdrawn.

## Blast radius

| Module                                                       | Callers                                     | Dependents                                                                 |
| ------------------------------------------------------------ | ------------------------------------------- | -------------------------------------------------------------------------- |
| `apps/console/src/main.tsx`, `routes/`, `layouts/workspace/` | Console HTML entry point                    | Workspace navigation and feature pages                                     |
| `features/agent-saul/`                                       | Workspace route and interrupt controls      | AG-UI client, run and progress components                                  |
| `lib/http/`, `hooks/`, and account tenant controls           | Workspace feature pages and shared controls | Backend sessions, tenant context, typed outcomes, and request cancellation |
| FastAPI console mount                                        | App factory                                 | Asset routing, feature flags, same-origin CSP, and bookmarks               |

## Existing contract gaps

Session creation currently returns a thread ID and WebSocket URL. Add the server-authorized document scope to the response before the expanded console uses it for AG-UI submission. The transcript and session summary currently lack enough information to rebuild interrupt controls. Add a narrow authorized read or additive session read fields, with current interrupt IDs, allowlisted context, and response schema bound to the current thread and phase. Verify both paths use the existing application authorization. Restore controls only from these live data.

Keep the independent retrieval-feedback-only mode. Port the template's shadcn New York primitives, Lucide icon conventions, and layout patterns. Use a coherent Tailwind toolchain and validate runtime positioning, focus management, and dependency-generated styles under the actual CSP. The template's token store, Axios refresh adapter, example integrations, and telemetry are outside the bootstrap scope.

## Coverage baseline

See [Registered API coverage baseline](api-inventory.md) for the current route and caller mapping. The composed route check includes first-match dispatch order for collisions. Preserve the existing Documents RAG contract and assign the distinct Search RAG action a unique additive v2 path. Use an actual dispatch test for both request and response shapes because OpenAPI can describe the later registration at a duplicate method and path.

A terminal stream projection carries the phase run ID. Reconciliation after EOF reads current session authority and transcript state separately. If that read cannot confirm the outcome of the active attempt, keep an explicit unknown state. Resume construction assigns a validated response to each current interrupt ID and has one submission owner for the phase.

On transport loss without a terminal event, expose Checking run status while
the existing authorized reconciliation reads run/session and current
interrupt state. Only those authoritative observations can enable retry,
resume, or remove Action required. Keep inconclusive outcomes inline and
unconfirmed; Sonner remains limited to brief confirmed outcomes and useful
typed transient errors. OCR intake can promise a document-specific handoff and
return to the same review only if the authorized document and return target are
actually projected by the intake/session contract. Until that contract exists,
show the remediation as explicitly unavailable rather than guessing a target;
after any supported upload, reauthorize the same session and document scope
before restoring controls.

The change's AsyncAPI `agent/observeAgent` observation currently documents the
correlated terminal phase outcome, not the full progress-event vocabulary. The
live UI can scope received events to the active `RunProvider` subscription,
thread, and generation, but completed-activity history requires an
authoritative activity-close signal in the stream. If the current event
projection does not expose that signal, keep the activity active/recent or
unavailable; do not promote it to completed based on a step close or stream
silence. Any contract expansion for missing correlation or activity closure is
a backend dependency to resolve before claiming that state.

Ordinary account sessions use the existing cookie contract. The administrative impersonation operation issues a short-lived credential in an explicit authorized handoff for the intended operator. Hold it only in memory while the handoff is open. Clear it on close, expiry, identity change, or navigation. Keep it out of URLs, storage, telemetry, and the ordinary session transport. A browser user-context switch would require a separately designed credential lifecycle.

Handle null envelope data, bodyless responses, accepted jobs, NDJSON export, SSE, and navigation separately at their adapter boundaries. A 202 acceptance enters pending state. For billing, navigate at the top level to a validated backend-returned `paymentUrl` when present. Missing URLs and early returns render a pending or unavailable state based on the authoritative read. Use ID-based lookups where the backend has no collection contract.

## Browser session and navigation

Public account handoffs can collect an email verification, reset, or link-confirmation code. The shell scrubs credential parameters from protected URLs before probing the account. The identity probe requires a revocable server session, and tenant-dependent pages wait for tenant selection. Internal navigation keeps the tenant provider mounted and keys each detail view to its route and identity.

For the console, sign-in and refresh set HttpOnly cookies and return an empty success payload. Refresh and logout require a same-origin browser request. A browser lock serializes cookie mutations across tabs so the console does not reuse a rotated refresh credential. On browsers without that lock, an expired session returns to sign-in. A protected 401 rechecks the session without replaying the failed command. Sign-out broadcasts an invalidation event without transmitting identity data.

Configure `FRONTEND_URL` with the same public origin and `/console` suffix for email routes and deployments where a console OAuth request has no explicit return destination. The OAuth flow preserves only recognized internal destination paths. The access cookie and server-authoritative route check are still required after return.

### Agent Saul transport recovery and availability

Keep `RunProvider`/`@ag-ui/client` as the single phase owner. On an unconfirmed
transport close, preserve the currently rendered partial response and reader
position, fence the closed phase, then reconcile from the selected owner's
persisted transcript and current-interrupt endpoints. A read failure leaves the
view explicitly unconfirmed with a user-triggered **Check again** action. A
resume whose reply is lost keeps its answer only in bounded memory keyed by
identity epoch, session, and interrupt id. Do not replay the write unless the
existing resume contract gains a documented idempotency key and the original
key/body are available; a closed interrupt alone proves resolution, not that a
particular answer was saved.

The existing authenticated `GET /api/v2/agent-saul/agui/bootstrap` remains the
capability seam. Its data shape is exactly an opaque `identity_epoch` string
plus `new_reviews_available: boolean`. The boolean is a coarse projection of
whether `build_agent_saul_runtime(app.state)` can construct the same graph,
checkpointer, Redis, and database session-factory bundle used by run admission.
It is not a liveness probe and does not reveal which dependency is absent.
History, transcript, evidence, report, and export keep their own authorization
and failure states. This does not add a route, public health endpoint, or flag
behavior.

Model API reachability and new-review admission as distinct observations. A
failed bootstrap does not prove history/export are unavailable; each existing
read keeps its own outcome. Safe reads stay bounded and cancellable, use
`Retry-After`, and stop on selection or identity change. `navigator.onLine` is
only a hint. Retain the last confirmed run stage during silent work, announce
meaningful stage transitions once, and keep polling observations and stream
chunks out of Sonner.

For long review views, preserve the existing transcript cursor contract and
use the Agent Saul scroller as the scroll owner. Restore a stable row id and
within-row offset after page insertion, resize, or evidence-panel focus changes.
Use report section links only when the authorized projection supplies stable
identifiers; the current report endpoint has no cursor, so do not manufacture a
report paging contract. Consider virtualization only after profiling and
accessibility verification show it is needed. Implement the UI slices only
before final browser acceptance (3.4) and visual polish (3.5). Retain
evidence from existing browser passes and recheck the interactions changed
by this implementation before closing acceptance.
