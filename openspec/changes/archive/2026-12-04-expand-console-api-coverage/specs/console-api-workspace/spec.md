## Purpose

Provide a browser workspace for backend capabilities with auditable API coverage, authority-scoped data, and recoverable workflow states.

## ADDED Requirements

### Requirement: Agent Saul evidence reads are thread and version authorized

The API SHALL expose a bounded read for one opaque evidence handle at
`GET /api/v2/agent-saul/sessions/{session_id}/evidence/{evidence_id}`. The
handler SHALL resolve the session under the authenticated user and tenant,
derive its document scope from persisted session metadata intersected with the
current server-derived document authorization, and pass no client-provided
run, checkpoint, tenant, or document scope to the evidence service. The
evidence service SHALL verify that the stored handle matches the current
principal, tenant, thread, and exact scope, then re-read the canonical chunk
and reject stale document, contract, or pipeline versions. The response SHALL
contain at most one excerpt of 1,200 characters, at most 300 preamble
characters, and only safe provenance fields; unavailable, stale, or
unauthorized evidence SHALL remain explicitly distinct from verified evidence.

#### Scenario: An owner reads evidence from the active session

- **WHEN** the opaque handle belongs to the authenticated owner, tenant,
  session, current document scope, and current canonical document version
- **THEN** the API returns one exact source excerpt with document/version/page
  and available contract/pipeline provenance
- **AND** the excerpt is bounded and the response omits internal run and
  checkpoint identifiers

#### Scenario: Session scope or document version has changed

- **WHEN** the handle belongs to another thread or its document was removed
  from current authorization, or its persisted version no longer matches
- **THEN** the API returns an unavailable/unauthorized/stale status without
  returning excerpt text

### Requirement: Console bootstrap reports new-review availability without changing read authority

The authenticated AG-UI console bootstrap SHALL retain its existing opaque
`identity_epoch` and add the read-only boolean `new_reviews_available`. The
boolean SHALL be derived from the same runtime bundle required by Agent Saul
run admission, including its graph, persistence, cache, and database session
factory prerequisites. It SHALL not report which prerequisite is missing or
expose startup, policy, or internal health detail. A false value SHALL describe
only new-review admission and SHALL NOT alter the independently authorized
history, transcript, report, evidence, or export routes. The bootstrap remains
authenticated, no-store, and subject to the existing console flag and same-
origin admission rules.

#### Scenario: Run prerequisites are wired

- **WHEN** an authenticated caller reads console bootstrap and the run-admission runtime bundle can be built
- **THEN** the response data contains the existing `identity_epoch` and `new_reviews_available: true`

#### Scenario: A run prerequisite is unavailable

- **WHEN** an authenticated caller reads console bootstrap and the run-admission runtime bundle cannot be built
- **THEN** the response data contains the existing `identity_epoch` and `new_reviews_available: false`
- **AND** no component name, startup error, or policy decision is returned
- **AND** the result does not change authorization for history or export reads

### Requirement: Final report reads expose independently verified review facts

The API SHALL provide `GET /api/v2/agent-saul/sessions/{session_id}/report`
as a bounded owner/tenant/thread-authorized read of the exact durable graph
checkpoint containing `FinalReport`. It SHALL intersect persisted session
document scope with current server-derived document authorization. Its
projection SHALL expose `findingsReviewed` and `reportFinalized` separately,
each backed only by its own persisted evidence: `HUMAN_REVIEW_REQUIRED` may
establish findings review only when the durable audit fact identifies that
interrupt type, while the exact finalized report checkpoint (with
a backward-compatible explicit finalization marker and server-generated
generation ID for new reports if needed) may establish finalization. Neither
fact establishes the other. This feature
adds no report approval interrupt/action. The response SHALL distinguish
`absent`, `available`, and `unavailable`; report content, terminal status,
summary text, reviewer identity/role, or content equality SHALL NOT establish
either fact. The projection SHALL be bounded and preserve findings, unresolved
claims, coverage, evidence provenance, review outcome, and reviewer
provenance where present.

#### Scenario: Findings review and report finalization are independently proven

- **WHEN** the authorized persisted review decision and exact finalized report
  checkpoint are both available
- **THEN** the API returns the bounded report with separate
  `findingsReviewed: true` and `reportFinalized: true` facts
- **AND** each fact is supported by its own provenance

#### Scenario: Legacy findings review does not prove report finalization

- **WHEN** a legacy session contains a persisted `HUMAN_REVIEW_REQUIRED`
  decision but no independently verifiable finalized report checkpoint
- **THEN** the API may return `findingsReviewed: true` but does not set
  `reportFinalized: true`
- **AND** any report whose finalization cannot be proven is unavailable
- **AND** a legacy review audit row without interrupt-type provenance does not
  establish findings review because plan approvals share the same audit kind

#### Scenario: Either provenance source is unavailable

- **WHEN** the review decision or exact report checkpoint is missing,
  mismatched, erased, unauthorized, or unreadable
- **THEN** the API omits or marks only that fact unavailable and never infers
  it from the other fact, a summary, a terminal status, or reviewer identity

### Requirement: Split local development and production delivery

The console SHALL support a Vite development surface at
`http://127.0.0.1:5173/console/` and the existing FastAPI API at
`http://127.0.0.1:5000`, with `AGENT_CONSOLE_ENABLED=true` for the Agent Saul
API surface and production-mount acceptance. Vite SHALL bind only to the
loopback interface and use a strict fixed port. Its `/api` proxy SHALL forward
relative same-origin browser requests to FastAPI without rewriting the path or
`Host` header, preserving the existing cookie credentials and
`X-Agent-Console` request marker. It SHALL transparently forward Agent Saul
Server-Sent Events. The Vite `/console/` base SHALL support direct SPA deep
links and development HMR.

Production SHALL continue to serve only the built console from FastAPI under
`/console/` when the existing feature flag is enabled and a built index exists.
Production responses SHALL retain the same-origin CSP, HTML revalidation, and
immutable caching for content-hashed assets. The production runtime SHALL NOT
include or depend on the Vite development server or its HMR client.

#### Scenario: Developer opens the Vite console

- **WHEN** the developer starts Vite with loopback host `127.0.0.1`, port
  `5173`, and strict-port behavior
- **THEN** `/console/` loads from Vite and direct `/console/` SPA paths resolve
  to the application entry point
- **AND** the HMR client is served beneath the `/console/` base
- **AND** no listener is exposed on a non-loopback interface

#### Scenario: Browser API request crosses the Vite proxy

- **WHEN** the console issues a relative `/api/...` request in development
- **THEN** Vite forwards the unchanged path, original `Host`, cookies, and
  `X-Agent-Console` marker to `127.0.0.1:5000`
- **AND** the backend applies its existing same-origin and authorization rules
- **AND** no CORS or forwarded-header trust policy is widened

#### Scenario: Agent Saul stream crosses the Vite proxy

- **WHEN** a browser opens an authorized Agent Saul run through the relative
  `/api` path
- **THEN** Vite forwards the event-stream response, ordered events, and
  heartbeats without converting it into a buffered JSON response

#### Scenario: Production serves the built console

- **WHEN** the production feature flag is enabled and FastAPI has a valid
  `apps/console/dist/index.html`
- **THEN** FastAPI serves `/console/` and deep links with same-origin CSP,
  revalidated HTML, and immutable content-hashed assets
- **AND** the production document and assets contain no Vite HMR runtime
- **AND** a missing production build leaves startup healthy and the console
  unavailable

### Requirement: Auditable API coverage

The console delivery SHALL maintain a manifest keyed by protocol, method where applicable, route template, and registration identity for every registered application operation, including schema-hidden routes and mounted protocols. Each entry MUST identify its browser interaction, external/browser handoff, canonical alias target, shadowed registration and disposition, or service caller and rationale. A coverage check SHALL identify newly registered and stale entries. Browser-actionable operations SHALL have a discoverable authorized workflow linked to the applicable request contract. Compatibility aliases SHALL map to the supported canonical operation.

#### Scenario: Registered operation has no owner

- **WHEN** an operation is registered without a manifest entry
- **THEN** the coverage check fails with the method and route template

#### Scenario: Two registrations share a path and method

- **WHEN** two handlers are registered for the same method and route
- **THEN** coverage identifies dispatch order and the effective handler, requires a disposition for the shadowed registration, and verifies that canonical browser contracts agree with actual dispatch and OpenAPI

#### Scenario: Service caller operation is classified

- **WHEN** a provider webhook, internal billing command, monitoring endpoint, or machine protocol is inventoried
- **THEN** the manifest records its intended caller and the UI provides any associated user workflow only through its authorized application-facing contract

### Requirement: Account and administration workflows

The console SHALL support registration, session establishment and refresh, logout, tenant selection, verification and password recovery, OAuth sign-in and linked-account handoffs, session management, and profile updates including avatar upload and password change. Administrative user and tenant actions SHALL use backend grants and expose consequences before destructive or privileged changes. External auth redirects SHALL follow the backend's approved redirect contract. Authority derives from the server for every action.

Protected console views SHALL wait for a verified, revocable cookie session before rendering protected content. A bearer header or credential embedded in a console URL SHALL NOT establish console access. Tenant-scoped content SHALL wait for an authorized tenant selection.

#### Scenario: Sign in on a protected detail link

- **WHEN** a signed-out user opens a supported detail URL and completes password or provider sign-in
- **THEN** the console confirms the server session and returns to that allowed detail, requesting tenant selection first if required

#### Scenario: Sign out from a protected workspace

- **WHEN** the user signs out or revokes the current session
- **THEN** protected content clears, open tabs recheck authority, and the console does not attempt automatic session refresh as part of that sign-out transition

#### Scenario: Identity changes with an in-flight request

- **WHEN** the authenticated user or tenant changes while a response is pending, including a rapid switch away and back
- **THEN** previous protected content clears before the new workspace appears and the late response cannot repopulate it

#### Scenario: An administrator opens a protected action

- **WHEN** an authorized administrator opens a role, activation, deactivation, deletion, impersonation, or membership action
- **THEN** the console identifies the target and relevant consequence, submits the documented operation, and renders the server-confirmed result or a typed failure

#### Scenario: Administrator issues an impersonation credential

- **WHEN** the authorized impersonation operation issues a short-lived credential
- **THEN** the console presents it through a deliberate operator handoff scoped to the current authority
- **AND** closing, expiry, navigation, or changing identity clears it from memory without adding it to storage, URLs, or logs

### Requirement: Documents, retrieval, and search workflows

The console SHALL support the document operations the API makes available to the authenticated user, including intake, status, recovery and deletion, and expose ask, retrieval, and search capabilities with their supported inputs and evidence. Authorized feedback reviewers SHALL retain the separately gated feedback workflow. Lists and results SHALL surface pagination and current filters when supported. Existing protocol constraints for evidence visibility apply.

#### Scenario: Upload is accepted for processing

- **WHEN** a document upload is accepted but ingest has not completed
- **THEN** the document detail displays processing and enables dependent actions only after an authorized status confirms readiness

#### Scenario: Older results arrive after selection changes

- **WHEN** a response for a prior transcript, query, or filter arrives after the next selection
- **THEN** the active view keeps data keyed to the current selection and preserves its cursor or explicit empty state

### Requirement: Crawl job workflows

The console SHALL support crawl creation, status, pages, chunks, chunk search, cancellation, and crawler search/quota capabilities. The UI SHALL distinguish accepted, active, cancellation requested, cancelled, partial, complete, and failed where confirmed by the server, and stop background work when its owner leaves or a terminal result arrives.

#### Scenario: Crawl status observed

- **WHEN** Crawl status observed reports a terminal state
- **THEN** background polling stops and the view shows the terminal state and any authorized results

#### Scenario: Cancellation races with completion

- **WHEN** a cancel request is followed by a server-observed completion
- **THEN** the UI displays the authoritative completion and available results

### Requirement: Billing and provider handoff

The console SHALL support customer plans, subscriptions, plan-change preview, available lifecycle actions, payments and invoices, plus authorized admin plan, refund, invoice, dunning, credit and provider maintenance actions. Actions SHALL reflect available server transitions. Checkout SHALL use the approved hosted flow and require backend reconciliation on return.

Invoice credit application SHALL be exposed only through the dedicated
`GET /api/v2/admin/billing/credits/invoices/{invoice_id}` and
`POST /api/v2/admin/billing/credits/apply-to-invoice` operations, authorized by
the live platform `UserRole.ADMIN` policy already used for credit grants. The
lookup and mutation SHALL require the marked same-origin cookie transport with
no bearer header. The mutation SHALL identify only an invoice; the server
SHALL lock that invoice,
derive its owner from the row, and execute the existing atomic owner-scoped
credit operation. The lookup SHALL return only invoice id/number, status,
`totalPaisa`, `creditAppliedPaisa`, and currency. Both monetary fields SHALL be
integer paisa. The server SHALL audit the operator identity separately from
the invoice owner. The existing `POST /api/v2/credits/apply-to-invoice` SHALL
remain verified-user and owner-scoped. Neither operation SHALL accept a
client-supplied owner, amount, credit balance, or provider receipt. The browser
workflow SHALL show a selected invoice summary and require explicit
confirmation before submission.

#### Scenario: Billing status reconciled

- **WHEN** Billing status reconciled reports a pending payment after a hosted return
- **THEN** the console shows pending with a refresh path and only displays payment success after the backend confirms it

#### Scenario: Billing mutation response is lost

- **WHEN** the browser cannot determine whether an invoice or subscription mutation was accepted
- **THEN** it shows reconciliation or an explicitly unknown result and blocks conflicting commands until an authoritative read or a defined resolution path

#### Scenario: Platform administrator applies available invoice credits

- **WHEN** a live platform administrator selects an eligible invoice and
  confirms the credit application
- **THEN** the console submits only the invoice identifier to the dedicated
  administrative operation
- **AND** the server derives the owner and invoice amount from the locked
  invoice, consumes available credits atomically, and records the operator in
  the audit entry
- **AND** the result reports the server-confirmed credit applied and cash due
- **AND** the customer owner-only operation continues to reject an invoice
  owned by another user

#### Scenario: Invoice credit application has no available credits

- **WHEN** the operator confirms an eligible invoice but its owner has no
  available credits
- **THEN** the workflow reports a definite no-credit outcome and does not show
  success or retry the command
- **AND** the server records the operator attempt against the invoice and its
  owner without recording a credit consumption

#### Scenario: Invoice credit application response is ambiguous

- **WHEN** the browser cannot determine whether the operator command committed
- **THEN** it does not replay the mutation
- **AND** it reads the selected invoice through the authorized invoice read
  path and reconciles the persisted `creditAppliedPaisa` projection
- **AND** it remains explicitly unresolved and blocks another attempt when the
  authoritative read cannot establish the outcome

#### Scenario: Operator authority or identity changes

- **WHEN** the administrator role is absent or revoked, or the browser identity
  changes during the request
- **THEN** the server rejects the operation without consuming credits and the
  console clears identity-bound command and selection state

### Requirement: Valid workflow states and outcomes

Each workflow SHALL render a legal state for its active resource, with distinct unavailable, signed-out, forbidden, loading, empty, ready, pending, stale, and failure presentations where applicable. Submission and terminal outcomes SHALL be exclusive within a single attempt. User-facing failure handling SHALL preserve a safe in-memory draft where applicable, identify whether the user can retry, and handle malformed responses safely. Sensitive data, credentials, and identifiers SHALL stay out of persistent browser storage. Recovery commands SHALL respect endpoint idempotency or reconcile state before replay.

#### Scenario: Agent phase ended

- **WHEN** Agent phase ended reports an interrupt
- **THEN** the console presents the non-empty authorized interrupt set and supports one validated resume submission containing a separately validated answer for each current interrupt ID

#### Scenario: An interrupted phase requires different answers

- **WHEN** multiple current interrupts have different response requirements
- **THEN** the console binds each draft answer to its own interrupt ID and allows one resume only when all required answers validate
- **AND** an unsupported required interrupt leaves the phase pending with an explanation

#### Scenario: Stream closes without a terminal event

- **WHEN** the Agent Saul stream closes before a terminal event
- **THEN** the console reconciles against the authorized session and transcript and displays success only if the backend confirms it

#### Scenario: Double activation

- **WHEN** the same destructive or resume action is activated twice in one pending attempt
- **THEN** it submits one command and presents the current pending result

### Requirement: Navigable and accessible workspace

The console SHALL organize capabilities into task-oriented work and settings routes, support direct links and browser history, and retain the independently gated retrieval feedback route. Interactive controls SHALL have accessible names, keyboard operation and visible focus. Progress and results SHALL be announced without moving focus unexpectedly. Critical state SHALL be conveyed in text. The expanded shell SHALL work under the production same-origin CSP and support narrow-viewport navigation.

#### Scenario: Authorized deep link in the production build

- **WHEN** a user opens a protected detail link directly under the production mount
- **THEN** the shell loads its assets, resolves authority, and renders that detail or the applicable sign-in, forbidden, or unavailable state

#### Scenario: Feedback-only deployment

- **WHEN** retrieval feedback is enabled and Agent Saul console access is disabled
- **THEN** the feedback link remains functional and Agent Saul controls stay unavailable
