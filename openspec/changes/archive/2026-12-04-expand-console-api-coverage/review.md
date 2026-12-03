# Specification review

| Axis                       | Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Completeness               | Every requirement has a scenario. The inventory includes hidden routes, aliases, protocol handoffs, conditional mounts, and the duplicate RAG route.                                                                                                                                                                                                                                                                                                |
| Correctness                | Identity and attempt correlation, separate answers per interrupt, ambiguous command reconciliation, and server-authorized preflight and paused reads have acceptance scenarios.                                                                                                                                                                                                                                                                     |
| Standards                  | The backend additions extend feature transport and application contracts. Same-origin session handling remains in the console. The implementation tasks include frontend and repository gates.                                                                                                                                                                                                                                                      |
| Risk                       | Live email, checkout OTP, and legal acceptance depend on their existing gates. Test the production mount and CSP including feedback-only mode. Verify dispatch as well as schema for RAG.                                                                                                                                                                                                                                                           |
| Contracts                  | Each discovered observation has a channel and a spec scenario. The agent terminal projection is tied to a stream phase. EOF reconciliation is a separate read.                                                                                                                                                                                                                                                                                      |
| Effect package feasibility | The official 4.1.7 tarball SRI matches the lockfile and contains non-empty `Schema`/`Result` declarations; only the local install tree was corrupt. The pinned dependency was repaired without changing package metadata, and native Schema/Result now decode identity, Agent Saul interrupts, crawler, document, and Search responses before translating to the established `Outcome`. No Effect integration package is justified for the browser. |

Luna independently reviewed the artifacts. The author addressed the findings on duplicate route identity and dispatch testing, terminal observation correlation, per-interrupt answers, and the impersonation credential handoff. HY4 Flash's route inventory was independently checked against composed registration.

VERDICT: APPROVED

## Scoped implementation acceptance — 2026-12-02

This continuation closes only tasks 1.2, 1.5, 1.6, 1.8, 3.1, and 3.3. It does
not claim the full Agent Saul browser acceptance in task 3.4.

### Evidence carried forward from the prior browser handoff

- Vite back/forward navigation between Agent Saul and Documents; direct protected
  production deep link led a guest to Account only.
- Independent retrieval-feedback navigation; narrow 375×812 layout without
  horizontal overflow and Escape focus restoration.
- Cookie-authenticated browser flow and deterministic synthetic Agent Saul SSE
  plan/findings/stream through Vite.
- Production bundle rendered from FastAPI with content-hashed assets and no HMR.

### New HTTP and browser evidence

- Started the guarded browser acceptance API at `127.0.0.1:5000` with
  `AGENT_CONSOLE_ENABLED=true` and retrieval feedback enabled, and Vite at
  `127.0.0.1:5173` using the checked-in fixed port, loopback host, `/console/`
  base, and `strictPort`. `/health` returned 200; `ss` showed both listeners on
  `127.0.0.1` only.
- In the browser at `http://localhost:5173/console/`, the Vite client logged
  `[vite] connected`. A direct load of
  `/console/agent-saul/synthetic-deep-link` resolved to the SPA. The browser's
  relative `GET /api/v2/auth/me`, sent with credentials and
  `X-Agent-Console`, returned 200 after the existing cookie refresh returned
  200. The browser network trace showed the unchanged `/api/v2/auth/me` path on
  the Vite origin. The Vite proxy config keeps `changeOrigin: false`.
- With both console flags enabled, FastAPI returned 200 for `/console/`, a
  feedback deep link, and an Agent Saul deep link. The document response used
  `Cache-Control: no-cache, no-store, must-revalidate` and the configured
  same-origin CSP. A content-hashed JavaScript asset returned
  `Cache-Control: public, max-age=31536000, immutable` with that CSP.
  The rendered production HTML declared `workspace,feedback`; searching the
  response for Vite/HMR markers found none.
- For the disabled and feedback-only capability cases, started the same FastAPI
  app factory with lifespan disabled so route composition could be observed
  without booting external services. With both flags false, `/console/` and
  the feedback route returned 404; the AG-UI run and session routes returned
  404. With only retrieval feedback enabled, `/console/` and Agent Saul deep
  links returned 404, the feedback entry and extensionless feedback deep link
  returned 200 with `console-capabilities=feedback`, and the AG-UI run and
  session routes returned 404. The lifespan-disabled instances are evidence
  for static mount and route gating only; they are not health or dependency
  startup acceptance.
- The full enabled FastAPI production mount and prior Vite SSE browser handoff
  together cover the split delivery boundary. No tests were authored or run
  during this continuation.

### Closure limits at that point

- Tasks 1.9 and 2.7 remain open. The handoff reported that history stayed on
  Loading after two requests and that a decision was briefly pending; this
  continuation did not reproduce or diagnose those observations, so it does
  not claim the Agent Saul history/decision presentation is fully accepted.
- Task 3.4's five end-to-end Agent Saul review journeys and task 3.5's visual
  polish remain open and were not repeated here.

## Agent Saul continuation acceptance — 2026-12-02

### Tasks closed independently

- **1.9:** Agent Saul page, history/transcript, decisions, and interrupts are
  owned under `apps/console/src/features/agent-saul/`. `WorkspaceContent`
  mounts that feature under its existing `RunProvider`; `RunProvider` still
  owns `@ag-ui/client` run/resume state and `api/runClient.ts` owns the AG-UI
  transport. No generic chat provider or second run client was introduced.
- **2.7:** `main.tsx` mounts the single console `Toaster`. Agent Saul uses its
  feature-owned prompt, safe Markdown, and message scroller components.
  `notifications.ts` emits only confirmed completion or typed retryable run
  failure notifications, deduplicates by attempt/source/outcome, and leaves
  ambiguous outcomes in the inline state. No new retry action is offered for
  ambiguous outcomes.
- `cd apps/console && bun run check && bun run build` passed. Bun reported no
  type errors in 73 files and Vite completed the production build. Rollup
  removed two misplaced third-party `@__PURE__` annotations from Zod; no
  application build error resulted.

### Browser observations supporting 1.9 and 2.7

- Used the guarded local browser API and Vite, both bound to `127.0.0.1`, with
  the registered test session and this run's synthetic team tenant/document.
  The fixture used its deterministic in-memory graph; no model provider or
  live records were involved.
- The browser loaded `/api/v2/auth/me` and tenant reads successfully, selected
  the synthetic tenant, verified its ready synthetic document through the
  authenticated status API, and created a session. The owner-authorized
  attention sessions read and AG-UI POST both returned HTTP 200 through the
  same-origin Vite `/api` proxy. The preflight-confirmed document scope stayed
  selected for the run.
- The guarded stream first showed the start as pending, then surfaced the plan
  approval prompt with `Action required · 1 prompt · 0/1 valid answers`. After
  approval it streamed the synthetic response and surfaced the distinct
  findings-review decision. Submitting that decision ended with the confirmed
  completed-phase message. The pending interval lasted long enough to warrant
  waiting for the stream; it did not reproduce a stale generation or stranded
  pending state.
- The supported finding displayed `support: supported` while stating that
  verified excerpt, provenance, and coverage were unavailable in the current
  authorized read. The UI did not invent those facts. Suggested questions
  appeared only after the server confirmed the document scope; selecting a
  suggestion populated the still-editable composer. The reduced-motion
  preference could be enabled and was reflected in the root data attribute and
  local presentation preference.

### Task 3.4 evidence boundary

**Positive acceptance recorded:** authorized synthetic document selection and
preflight; plan approval, streamed response, findings-review prompt and
confirmed decision; Action required count; unsupported citation/coverage shown
as unavailable; confirmed-scope starter selection; cookie-authenticated API
and AG-UI requests over Vite; reduced-motion preference.

**Source/negative evidence only:** code ownership, typed notification outcome
filtering and per-attempt deduplication were confirmed from the owning source.
The success and retryable failure notification branches were not captured as
visible toast pixels during this browser pass, and a transient run failure was
not induced. There was no basis to accept a visible toast's dismissal timing.

**Not exercised by this fixture/browser pass:** selecting a history row and
restoring it after reload; stale/unknown-event fallback; resolved-elsewhere
reconciliation; live-edge scroll preservation during streaming and evidence
drawer changes (the fixture response was too short to overflow the scroller);
identity/session change during a run; connection-loss recovery; clarification
answer waiting/confirmation; OCR intake, terminal replacement ingestion, and
same-session reauthorization; and a separately verified finalized report
alongside transcript and export. The fixture produces plan and findings-review
interrupts, but does not produce clarification or OCR handoffs. Its synthetic
report was not independently read and paired with finalization evidence in this
pass. These remain task 3.4 requirements for a supported fixture or authorized
read scenario.

The session-history control could not be activated reliably: two preview click
attempts timed out while the locator remained visible and enabled. The required
CUA fallback could not initialize (`CUA_REPL_ENABLED_SURFACES is required`).
The session-list API read itself returned HTTP 200, but no history-row
selection or reload-restoration claim is made. The first earlier browser open
also hit `ERR_CONNECTION_REFUSED` before the local API/Vite processes were
started; after startup, the browser loaded the app normally.

No tests or test files were added or run. Task 3.4 remains open for the
unexercised scenarios above; task 3.5 remains open and was not started.

## Session decisions audit

### Resumed manual browser pass (2026-12-02)

- Followed the guarded local setup with a fresh exact fixture manifest and
  extended synthetic history to 100 sessions. The registry-backed testing
  identity authenticated through the same-origin bridge; the synthetic team
  workspace was selected. `/api/v2/auth/me`, tenant reads, and the synthetic
  document status verification returned successfully through the Vite proxy.
  The ready synthetic document appeared in authorized scope.
- Follow-up to the history observation above: using the visible `Session
  history` and `Recent history` controls, the history list loaded and exposed
  its `Load more sessions` control. A grounded row locator opened a synthetic
  history session URL. The page showed `Current session state could not be
  fully verified. Recovery remains unavailable.` and `Transcript loaded.
  Current review decisions could not be verified.` A direct reload of that
  authorized URL returned to the SPA shell; because the workspace selector
  reset on full navigation, the tenant had to be selected again. This did not
  establish decision restoration after reload.
- On the history-session route, React emitted invalid paragraph nesting
  warnings (`<p>` containing `<p>` and `<div>`). The associated historical
  session had no available checkpoint, so the unavailable recovery state is
  not evidence of a product recovery defect. The API log included a 422 and a
  500 during this synthetic history read; source attribution was not isolated
  during the pass and these statuses are recorded without assigning a cause.
- A fresh ready-document review was initiated through the visible form. It
  remained at `Confirming scope with the server…`; browser resource timing
  showed no AG-UI POST for that attempt. The API process logged a PostgreSQL
  `ConnectionDoesNotExistError` during commit (`connection was closed in the
  middle of operation`). This made the configured local persistence path
  unstable before the stream could be exercised. No claim is made for plan
  recovery, long-stream scrolling/cancel, retry, identity change, disconnect,
  clarification, OCR, or visible notification behavior in this pass.
- The guarded fixture still cannot prove a positive persisted finalized
  report: its synthetic `FinalReport` uses the document ID as an evidence ID
  and does not populate `finalization_id` or `finalization_provenance`. No
  equivalent synthetic-only service fixture was available to issue and verify
  those persisted finalization fields safely. Report/export acceptance remains
  open; no real client record was used.
- The supported document verification and history-list calls succeeded, but
  the mid-commit database disconnect prevented reliable service-backed stream
  acceptance. Task 3.4 remains open. Task 3.5 was not started. No coded tests
  were added or run.

The session transcript is the source for user approvals, corrections, and
sequencing. Audit each decision against the relevant artifact and the actual
production entry point. Treat prior browser observations as evidence only for
the conditions they exercised. Complete this audit before resuming task 3.4.

## Task 3.4 resumed guarded browser acceptance — 2026-12-02

This section adds evidence to the earlier handoff and narrows its unresolved
history observations. The checked-in fixture manifest and session were created
for this run only; no credentials or live client records were recorded here.

- The guarded launcher loaded `.env.development` before importing the app
  factory. Started FastAPI and Vite on loopback. Two fresh `/health` reads
  returned 200 with all seven dependencies healthy.
  The process-local accessibility harness could not serve this console because
  it has no `/api/v2/auth/me` route (404), so acceptance continued against the
  guarded API and its exact synthetic fixture.
- Authenticated through the existing browser session bridge, selected this
  run's synthetic team workspace, and verified the synthetic root-team
  document through the visible status flow. A hard reload reset the workspace
  selector; explicitly reselecting that workspace restored access.
- A fresh guarded review created a UUID session. The stream returned a plan
  approval prompt with `Action required · 1 prompt · 0/1 valid answers`, then a
  findings-review prompt. The synthetic finding showed supported analysis
  while explicitly leaving verified excerpt, provenance, and coverage
  unavailable. Selecting a suggested question kept the prompt editable. The
  plan and findings-review decisions were submitted; their streams each took
  tens of seconds to return. The completed session showed `Current stage: Run
  completed` and the final synthetic answer. No toast, ETA, percentage, or
  step-closure completion inference was used as evidence.
- Owner-authorized reads for the new session returned HTTP 200: session list,
  six-row transcript, report facts, and export. The report independently
  showed `findingsReviewed: reviewed` and `reportFinalized: unavailable`, with
  no report payload/version. The UI showed the saved findings-review decision
  and explicitly stated that a report was unavailable without verifiable
  finalization provenance. `/export` returned
  `application/x-ndjson`; the response had six valid JSON lines (2,398 bytes).
- Selected the new UUID session from Recent history, reloaded its session URL,
  reselected the tenant after the selector reset, and reopened Session history.
  The selected transcript and saved findings-review decision restored after
  reload. This supersedes the earlier statement that no history selection or
  reload-restoration claim could be made for the guarded browser session.
- The expanded seeded-history fixture's older session IDs are strings rather
  than UUIDs. Its session-list endpoint returned HTTP 200 with 30 rows and its
  transcript endpoint returned HTTP 200 with the expected six-row page. The
  separate authorized current-interrupt endpoint returned HTTP 422 for one of
  those seeded IDs because `thread_id` failed UUID path validation. This is a
  fixture identifier limitation, not evidence that the UUID-backed current
  session endpoint fails. The earlier logged 500 remains unattributed; no 500
  was reproduced in this pass. The browser's history list eventually loaded,
  although it remained in its loading state during some slow reads.
- At 375×812, `documentElement.scrollWidth` and `innerWidth` were both 375;
  transcript and report facts remained visible. The pass also used a 974×610
  viewport. It did not establish scroll-position preservation while new events
  arrive or while an evidence drawer changes; the fixture output did not
  overflow the live transcript during streaming.

### Remaining 3.4 acceptance gaps

- Long-stream live-edge scrolling and reader-position preservation across
  evidence-drawer changes; disconnect/cancellation reconciliation and recovery
  after connection loss; stale/unknown progress event fallback; and
  resolved-elsewhere reconciliation.
- Clarification waiting/answer/confirmation, focus placement and Action
  required navigation through that path; OCR intake, terminal replacement
  ingestion, and same-session reauthorization (including any explicit
  unavailable affected-document return).
- A separately verified persisted finalized report with provenance beside the
  transcript/export. This run verified the distinct saved findings decision
  and demonstrated truthful unavailable finalization, not a finalized report.
- Identity/session changes during a run and visible success/transient-error
  toast behavior. The earlier source audit remains source-only for toast
  filtering and deduplication.

Task 3.4 remains open because these scenarios require additional supported
owner-authorized evidence. Task 3.5 was not started. No tests or test files
were added or run.

| User decision | Artifact to reconcile | Audited status |
| --- | --- | --- |
| Cover backend APIs through user and admin workflows. Include selected restricted operator actions. | [API inventory](api-inventory.md) and [workspace spec](specs/console-api-workspace/spec.md) | Source wiring confirmed for the audited Account, Administration, Documents, Search, Crawler, and Billing flows. The inventory corrected 71 stale planned dispositions. The selected invoice credit workflow now uses dedicated live platform-admin, same-origin cookie operations and records the operator separately from the invoice owner. Confirmation and reconciliation use explicit integer paisa fields. The Razorpay webhook retains its provider callback contract. |
| Use the local React template and shadcn components, with strict TypeScript and protected cookie-session navigation. | [Source layout](design.md#console-source-layout) and [foundation tasks](tasks.md#1-foundation) | Template-derived primitives and the cookie-gated workspace are in source. The audit aligned the Agent Saul SDK transport with the shared same-origin credential and header policy. Existing browser observations cover guest deep links, cookie-backed access, history navigation, and mobile menu focus. |
| Use Effect v4 with runtime Schema, typed Result/Outcome, explicit states, cancellation, predictable scheduling, and typed handling of expected failures. | [Effect package audit](effect-v4-package-audit.md) and [ADR](adr.md) | The console pins Effect 4.1.7. Agent Saul bootstrap now refreshes serially and cancels on teardown or identity change. Its JSON API workflows and export return typed outcomes. SDK and browser platform failures are captured at their respective boundaries. Console type checking, lint, format, build, and strict OpenSpec validation passed after the migration. |
| Use Vite for local UI development, FastAPI for the production build, and the documented uv startup with optional workers as needed. | [Serving design](design.md#development-and-production-serving) and [console startup guide](../../../apps/console/README.md) | Prior recorded acceptance covers Vite proxy, loopback, hot reload connection, and the FastAPI build mount. The root quickstart now identifies Docker as optional for local infrastructure and links the uv console workflow. |
| Use shadcn Sonner and Agent Saul chat patterns. Add Zustand in a future UI change. | [Chat and notification design](design.md#agent-saul-chat-presentation-and-toast-policy) and [Effect package audit](effect-v4-package-audit.md) | The root Sonner toaster deduplicates notifications by attempt. Shared loading and layout rules respect reduced motion, and Agent Saul owns the chat components. Zustand is a planned follow-up. |
| Deliver the five review priorities, five approved interactions, and the single findings-review workflow with an independently finalized report. | [Agent Saul frontend spec](specs/agent-console-frontend/spec.md) and [workspace API spec](specs/console-api-workspace/spec.md) | Source audit confirmed history, active document and stage, decision restoration, progress, reader positioning, starters, report, and export paths. The audit added omitted document readiness counts and report facts, plus a quiet progress state. Finding-level coverage and a document-specific OCR return remain unavailable when their server projections lack those facts. Full browser acceptance remains open. |
| Update the two existing contract test callers. Complete OpenSpec Verify and full browser acceptance before the final visual and motion pass. | [Release tasks](tasks.md#3-release-acceptance) and the acceptance records above | Account and Billing caller updates passed type checking. The static OpenSpec review ran. Full browser acceptance resumes after integrated checks of the audit corrections. |

### Guarded live-stream continuation — 2026-12-02

- Read the repo rules and the `openspec-apply-change` workflow; task 3.4 is
  `21` in the current `spec-gated` apply instructions. Task 3.5 remains out of
  scope. The guarded fixture manifest was absent at setup. Seeded one fresh
  synthetic fixture with the registry-backed fixture runner; the runner
  reported 3 documents, 3 chunks, and 40 history sessions. No registry values
  were copied into this record.
- Started the guarded API at `127.0.0.1:5000` with the fixture server and Vite
  at `127.0.0.1:5173`. The first browser auth attempt reached the API during
  its slow lifespan initialization and returned 500; after initialization the
  listener appeared, `/health` returned 200, the browser session bridge
  returned 204, `/api/v2/auth/me` and tenant reads recovered, and the visible
  UI loaded. Selected this run's synthetic team workspace and verified its
  ready root-team document through the visible form. The run-created session
  and AG-UI POST returned HTTP 200 through Vite.
- Started the fixture's `cancel resume` 60-token scenario. After the first 16
  tokens, the visible Cancel run action stopped the stream. The terminal UI
  said the run stopped with abort and would not be retried automatically. A
  second guarded run continued streaming while the browser was scrolled up:
  `documentElement.scrollTop` stayed at 284 px while rendered content grew
  from 1,534 px to 2,174 px; 45 stream tokens were present in the output at
  the later observation. Cancel was then used to stop the remaining stream.
  This verifies reader-position preservation during incoming content and
  explicit user cancellation for this fixture. It does not simulate an
  unexpected network disconnect or prove recovery after that disconnect.
- The guarded server initialized slowly, then served the app and stream. One
  initial workspace/auth request failed during startup; retries after startup
  succeeded. This was recoverable and is not treated as a product auth defect.
- Cleanup used the same private manifest and guarded cleanup command. It
  reported removal of 3 documents, 3 chunks, 42 sessions, 83 messages, 2
  memberships, 1 tenant, and 7 checkpoint threads; zero Redis keys remained.
  The manifest was removed. The preview tab was closed and both loopback
  processes were stopped. No tests or test files were added or run.

### Remaining task 3.4 criteria after this continuation

- **Not exercised by the operational fixture:** clarification interrupt
  waiting/answer/confirmation, focus placement and Action required count along
  that path; OCR re-upload handoff/terminal ingestion/same-session
  reauthorization; and a resolved-elsewhere race. The checked-in graph fixture
  emits only plan approval and findings review (plus the long stream, cancel,
  retry, and terminal branches). Production contracts define clarification
  and OCR interrupt types, but this fixture has no safe scenario that produces
  them or lets another actor resolve one. No fixture behavior was added to
  imitate those production transitions. The OCR affected-document return must
  continue to display unavailable unless the owner-authorized intake contract
  supplies it.
- **Still no positive persisted finalized report.** The fixture's `finish`
  node constructs its own synthetic `FinalReport` without the production
  finalization gate. A positive acceptance claim would need to pass the
  production `make_finalization_node` gates (verified grounding, assessable
  compliance, approved human review, and approved plan), persist the server
  finalization ID/provenance, then read back the report facts beside transcript
  and export. This pass did not create those facts by directly editing a
  synthetic report. The earlier browser run still establishes that missing
  provenance is shown as unavailable.
- Stale/unknown progress fallback, unexpected disconnect reconciliation and
  recovery, same-session identity change during an active run, evidence-drawer
  reader-position preservation, and report/transcript/export with positive
  finalization evidence remain unverified. Existing source inspection is not
  browser acceptance for these behaviors.

Task 3.4 remains unchecked. Task 3.5 was not started. Do not infer that task
3.4 is complete from the successful long-stream/cancel observations above.

### Positive persisted report and evidence-handle trace — 2026-12-02

The requested positive report/evidence branch was traced to its exact production
dependencies before changing the guarded fixture:

- The operational fixture seeds a synthetic ready document and chunk, but
  `agui_browser_server.py` replaces the application graph with its own
  four-node graph. Its `analyze` node puts the document UUID in
  `risk_analysis.findings[].evidence_refs`; that value is a document identity,
  not a server-issued evidence handle. Its `finish` node directly constructs
  `FinalReport` and never calls `make_finalization_node`.
- Production handle issuance happens inside `EvidenceService.search_evidence`
  after authorized retrieval/readiness checks. That method binds the opaque
  handle to the principal, tenant, exact document scope, thread, run, and
  checkpoint. The only production search caller in this feature is the
  graph-bound `make_search_evidence_tool`, which gets run/checkpoint scope from
  the active LangGraph tool runtime. The owner-authorized HTTP evidence route is
  read-only: `read_evidence_for_thread` resolves an already-issued handle and
  checks principal, tenant, thread, and exact document scope. There is no
  supported HTTP fixture operation to mint a handle for the substituted graph.
- `make_finalization_node` blocks unless grounding is verified, compliance is
  assessable, the authorized human-review output is approved, and
  `plan_approved` is true. It then calls the configured finalizer, copies
  verified findings/reviewer facts into the report, validates mechanical
  citations against state evidence, and only then stamps
  `agent_saul_finalization_v1` plus a generated finalization ID. The owner
  report read additionally requires that marker/ID, a checkpoint, document
  scope, and citations that correspond to finding evidence. Supplying a
  prebuilt report, fabricated `EvidenceHandle`, or directly assembled approval
  and grounding state would skip the acceptance boundary and was not done.
- The minimal positive path therefore needs the production graph's real tool
  runtime and evidence service plus controlled deterministic implementations
  for its model-backed grounding/compliance/finalization stages. The guarded
  browser fixture has no adapter for that composition. Building those
  dependencies would be a new acceptance harness, not a narrow fixture
  correction, so the positive persisted-report branch is stopped here.

The existing UI path can still truthfully display unavailable evidence/report
facts. Prior browser evidence in this review confirms the report's unavailable
fallback and that the synthetic finding did not claim a verified excerpt,
provenance, or coverage. It does not establish a positive evidence drawer read.
For this resumed pass, T3 `preview_status` returned `available: false` and no
tab; the configured CUA fallback failed because
`CUA_REPL_ENABLED_SURFACES` is unset. No new browser claim is made. FastAPI and
Vite were started on loopback after the guarded fixture seeded 3 documents, 3
chunks, and 40 history sessions. FastAPI then returned two fresh healthy
`/health` responses, each reporting all seven dependencies healthy. The
fixture's exact cleanup removed those 3 documents, 3 chunks, 40 sessions, 80
messages, 2 memberships, 1 tenant, and 5 checkpoint threads; it reported zero
Redis keys remaining. The private manifest was removed and both loopback
processes were stopped.

No tests or test files were added or run. No production approval, handle,
provenance, or report was fabricated. Task 3.4 remains unchecked; task 3.5 was
not started.

### Single production-graph availability attempt — 2026-12-02

The user authorized one synthetic review through the production Agent Saul
graph. Preflight confirmed an agent-owned, controllable local browser, healthy
loopback Vite at `127.0.0.1:5173`, and the documented uv/FastAPI backend at
`127.0.0.1:5000`; Docker was unavailable and was not used. The app was in
development mode with both console feature flags enabled, the configured
Gemini model service present, and ordinary budgets of 32 model calls, 30
retrieval calls, 50 tool calls, 100,000 tokens, and 1,800 seconds. Health
reported all seven dependencies healthy. The development PostgreSQL endpoint
was managed Timescale. Only the existing registry-backed fixture seed path was
used; the root-team scope contained one synthetic ready document and the
question was limited to the synthetic corpus's notice-period figure and its
stated limitation.

The single form submission created session
`aceb6888-ef8d-48e2-a8b5-81d9cf773d85` and made one `POST
/api/v2/agent-saul/agui/runs`. That production endpoint returned HTTP 503 with
`SERVICE_UNAVAILABLE: Saul graph is not wired`. The report read and interrupt
read also returned 503; the owner-authorized transcript endpoint returned 200.
The UI reported that current session state could not be fully verified and
recovery was unavailable. No graph/model stage ran, so this attempt produced no
finding, positive citation, evidence handle, human-reviewed fact, finalized
report, or persisted positive evidence/report reads. No replay or second review
was made. This is an application wiring availability failure, distinct from
the configured model service and budget preflight.

The exact fixture cleanup reported 3 documents, 3 chunks, 40 history sessions,
80 history messages, 2 memberships, 1 tenant, and 5 checkpoint threads
removed; it reported zero Redis keys remaining and zero object keys removed.
The private manifest was absent afterward. Since the successful session-creation
request had also written an application `chat_sessions` discovery row outside
that fixture manifest, a guarded, owner/tenant/document-scope-matched cleanup
removed that exact row and zero `chat_messages` rows; a follow-up read found
zero session and transcript rows for that ID. Both agent-started loopback
processes exited, ports 5000 and 5173 had no listeners, and the agent-owned
preview tab was closed. No tests were authored or run. Task 3.4 remains open;
task 3.5 was not started.

### Agent Saul graph startup diagnosis — 2026-12-02

The single 503 was reproduced without submitting another run. The documented
loopback API startup completed; the LangGraph checkpointer initialized, but the
`agent_saul_graph` startup policy degraded with the safe logged type
`TraversalGateError`. `/health` returned 200 with all seven dependency probes
healthy (Postgres, Redis, MongoDB, Neo4j, Neo4j plugins, Graphiti, and Cognee).
That health contract checks dependencies, not the compiled Agent Saul graph,
so it does not mean Agent Saul is graph-ready.

The source path is `_setup_saul_graph_state` → `provide_saul_graph` →
`traversal_gate_probe` → `build_saul_graph` / `build_agent_registry` →
`require_traversal_gate`. The observed exception type and this path identify the
completed `no_edges` verdict: corpus scope was present, the read-only Graphiti
probe completed with zero typed relationship edges, and the binding-time gate
refused to register portfolio traversal tools. Empty corpus and probe/backend
failure return no probe and skip those bindings; they do not raise this gate
error. The startup policy catches the graph-build exception, sets
`app.state.saul_graph=None`, and continues boot, which is why the request later
returns `Saul graph is not wired`.

This is a data/capability prerequisite in the current design, not a missing
database, Redis, Graphiti, checkpointer, model-key, or console-flag setting.
Model clients are constructed while the graph is provisioned, but no model
stage was invoked. No AG-UI POST, review, fixture seed, or test was run during
this diagnosis. The diagnostic API was stopped and port 5000 had no listener
after cleanup.

**Next bounded action:** provision one authorized synthetic document scope with
at least one valid typed Graphiti relationship edge through a guarded fixture
path, then start the API and confirm `Agent Saul graph initialized` before any
review request. The current browser fixture seeds ready document/chunk data but
does not provision relationship edges, so it cannot satisfy this gate as-is.
If Agent Saul reviews must work on corpora without typed edges, that requires a
separate design/spec decision to make traversal optional at graph construction;
loosening this fail-closed gate ad hoc would contradict its current contract.

### Startup prerequisite follow-up — 2026-12-02

No additional API startup or graph write was attempted. CodeGraph confirmed the
binding contract: `relationship_edges_available` only opens on a completed,
scoped read that parses at least one persisted episode whose
`source_description.type` is `relationship_edge`; `require_traversal_gate`
rejects every other verdict. The read derives Graphiti group IDs from the
authorized tenant, document ID, version, and contract scope. A valid fixture
edge therefore has to use the same scope as its ready synthetic document and
the production `LegalEdgeInput`/`write_relationship_edge` path.

The existing `tools/operations/live_measurement/agui_browser_fixtures.py` is
not a safe path for this prerequisite yet. Its dev/test + explicit
acknowledgment guard, private exact-ID manifest, and public-schema/revision
guard cover its SQL/Redis fixtures only. `_load_manifest` explicitly rejects
nonempty `graph_identities`; `_seed` creates no Graphiti episode; `_cleanup`
does not connect to Graphiti/Neo4j. The fixture's Postgres target check does
not constrain the separately configured Graphiti destination. Consequently,
the prior recorded startup remains evidence of healthy dependencies and a
closed graph gate (`saul_graph=None`), not evidence of successful production
graph initialization.

Smallest safe prerequisite-fixture change: extend this existing guarded fixture
(not a general harness) to persist one namespace-bound `LegalEdgeInput` under
the already seeded root-team document's exact tenant/document/version/contract
scope; record its deterministic exact episode identity in the private manifest
before issuing the write; and extend cleanup to remove and verify absence of
only that episode identity. Before enabling the write, add a fail-closed check
that the resolved Graphiti target is explicitly approved for local
development/test, since the current SQL guard does not protect it. Reuse the registered
synthetic document text/span and a closed `RelationshipType`; include the run
namespace in the edge identity so a fixture run cannot collide with unrelated
episodes. Then the documented loopback API startup can be repeated and judged
by the `Agent Saul graph initialized` log/state, without an AG-UI request or
model invocation. No graph target, edge identity, or Graphiti record was
created in this follow-up. Tasks 3.4 and 3.5 remain open.

### Official shadcn primitive substitution — 2026-12-02

The console presentation primitives use local Tailwind 3 adaptations of
official shadcn Radix Sheet and Dialog components and the Message, Bubble,
Message Scroller, and Input Group registry patterns. The workspace Sidebar
still uses its local aside wrapper; the current upstream Sidebar provider and
mobile sheet are not integrated. Mobile workspace navigation and the Agent
Saul progress/history panel use Radix Sheet; citation detail uses Radix
Dialog. The UI changes keep `RunProvider`, the safe Markdown renderer, typed
outcomes, transcript live-edge behavior, and existing interrupt controls as
their current owners. Custom Escape handlers, focus traps, and body-scroll
locking for these overlays were removed in favor of Radix behavior.

No browser acceptance was run for this substitution. Task 3.4 remains open
for the owner-authorized review journeys and should include narrow/wide
navigation, panel and evidence-overlay close/focus restoration, transcript
scroll preservation while evidence opens/closes, IME-safe composer submission,
and confirmation that the production CSP permits the emitted Radix styles.
Task 3.5 remains ordered after 3.4 and has not started; neither release
acceptance checkbox was changed.

### Official Message Scroller runtime integration — 2026-12-02

The Message Scroller adapter now follows the current shadcn Radix registry
source at
`https://github.com/shadcn-ui/ui/blob/main/apps/v4/registry/new-york-v4/ui/message-scroller.tsx`
and delegates behavior to the official `@shadcn/react/message-scroller`
runtime. The pinned runtime is `@shadcn/react@0.3.1`; its package exports the
Message Scroller subpath and declares React 19 as a peer. The source package is
`https://github.com/shadcn-ui/ui/blob/main/packages/react/src/message-scroller/components.tsx`.
The Message, Bubble, and Input Group adapters identify their current registry
source in-file and retain only the exports used by this console. Styling
classes and existing forest/ink tokens are adapted to the installed Tailwind 3
configuration.

The feature's hand-written scroll listener and effect loop were removed. The
official provider now owns live-edge follow, message row observation, and
reader-position behavior across streaming resize; the active jump button
returns to the latest output. Existing stable thread-scoped message IDs and
user-turn anchor remain attached to items. The feature retains the existing
reduced-motion preference for explicit jump behavior. The UI runtime does not
own transcript data, AG-UI transport, run state, or authorization.

Verification on 2026-12-02: from `apps/console`, `bun run check`,
`bun run lint`, `bun fmt --check`, and `bun run build` all exited zero. The
production build transformed 2,311 modules. Rollup emitted two existing
third-party Zod `@__PURE__` annotation placement warnings and removed the
annotations; the application build completed successfully. No tests were
authored or run. No browser acceptance was run for this integration, so the
review does not claim verified scroll, focus, motion, or CSP behavior. Tasks
3.4 and 3.5 remain open and their task checkboxes are unchanged.

The current workspace Sidebar remains the existing local aside wrapper. The
current official Sidebar registry source requires its `SidebarProvider` state
and owns a responsive mobile sheet; the console currently keeps mobile
navigation in `WorkspaceFrame`'s Radix Sheet. Substituting the registry root
without changing that composition would create competing mobile disclosure
owners. The exact source is
`https://github.com/shadcn-ui/ui/blob/main/apps/v4/registry/new-york-v4/ui/sidebar.tsx`.
This follow-up did not change `WorkspaceFrame` to transfer that ownership, so
the Sidebar portion of the original “entirely shadcn components” request
remains open. The Message, Bubble, and Input Group adapters and the official
Message Scroller runtime are integrated as described above.

### Guarded Graphiti startup fixture prerequisite — 2026-12-02

Extended the existing `tools/operations/live_measurement/agui_browser_fixtures.py`
with opt-in `seed --include-graphiti-edge --graphiti-target development` and
matching target-selected cleanup. The normal seed remains Graphiti-free. The
opt-in path requires both the process and resolved settings environment to be
`development`, and stores only a SHA-256 fingerprint of the configured Neo4j
URI/database in the private mode-0600 manifest. It seeds one `LegalEdgeInput`
using `RelationshipType.DEFINES` under the root team document's canonical
tenant/document/version-1/contract-0 group. The fixture writes the exact
production-shaped typed episode through Graphiti's `EpisodicNode.save`; the
production `write_relationship_edge` helper was not used because its
`add_episode` path runs entity/edge extraction and embeddings. No model or
embedding call was made.

Before graph creation the fixture checks the deterministic episode UUID is
absent. It records the exact UUID, group ID, and source metadata in the manifest
before saving. Cleanup is bound to the same configured development target,
deletes only rows matching all three identity predicates, and verifies the
episode UUID is absent afterward. A collision is refused before adding graph
ownership to the manifest. Partial failures preserve the manifest if cleanup
does not complete. The local live-measurement runbook documents the optional
path and its rollback boundary.

Verification: scoped Ruff and Python byte-compilation passed. The guarded seed
reported one graph edge. The documented `make backend BACKEND_HOST=127.0.0.1`
startup completed on loopback with `AGENT_CONSOLE_ENABLED=true`; the startup
log emitted `Agent Saul graph initialized`, and `/health` returned 200 with all
seven dependency probes healthy. No AG-UI request was sent. The first cleanup
command reported a timeout. Its idempotent retry removed one exact Graphiti
edge and verified zero matching UUIDs remained. On that retry, all SQL fixture
row counts were already zero and zero Redis keys remained. The private manifest was
removed, and port 5000 had no listener after shutdown. No tests were authored or
run. Tasks 3.4 and 3.5 remain open and their checkboxes are unchanged; this
startup prerequisite does not claim the browser journeys or visual acceptance.

### Official Sidebar provider integration — 2026-12-02

The workspace shell now follows the responsive ownership seam in shadcn's
official New York v4 Sidebar registry source at
`https://github.com/shadcn-ui/ui/blob/main/apps/v4/registry/new-york-v4/ui/sidebar.tsx`.
`SidebarProvider` owns the mobile disclosure state, and `Sidebar` renders the
Radix-backed Sheet on narrow screens. `WorkspaceFrame` no longer owns a
standalone Sheet or a second menu-open state; its header button is the Radix
Sheet trigger for provider state, and route changes close that state. Keeping
the trigger in the same Radix root preserves focus restoration on close. The
provider omits the registry's optional sidebar cookie persistence and `b` keyboard shortcut,
which are not part of this workspace navigation contract. Desktop layout,
navigation links, capability and role filters, and the app's 680px breakpoint
remain unchanged. Existing Sheet/Radix behavior owns Escape and focus return.

Verification on 2026-12-02: `bun run check`, `bun run lint`,
`bun fmt --check src/components/ui/sidebar.tsx
src/layouts/workspace/WorkspaceFrame.tsx`, and `bun run build` all exited
zero from `apps/console`; `openspec validate expand-console-api-coverage
--type change --strict` also passed. The build emitted two existing third-party
Zod `@__PURE__` annotation warnings and completed successfully. No tests were
authored or run. No browser acceptance was run for this follow-up, so this note
does not claim visual or runtime focus verification. Tasks 3.4 and 3.5 remain
open and their checkboxes are unchanged.

### Targeted shadcn migration browser acceptance — 2026-12-02

Scope was limited to the migrated workspace Sidebar/Sheet and Agent Saul chat
presentation surfaces. The run used the guarded deterministic browser fixture;
no production graph, hosted model, embedding call, test suite, or test file was
used. The fixture seeded three synthetic documents/chunks and 40 history
sessions. Browser preview was initially unavailable, then `preview_open` on the
documented loopback Vite port succeeded after the API and Vite startup.

At a 390px viewport, the workspace navigation Sheet opened with an accessible
dialog named “Workspace navigation”. Pressing Escape closed it and restored
focus to the “Open navigation” trigger. Opening it again and following the
Agent Saul navigation link changed the route and left the workspace Sheet in
the closed state. The Agent Saul route rendered its compact progress/history
controls and chat layout. The newly seeded root-team document did not appear
in its authorized record scope (the page reported no records in scope), so a
run could not be started from the UI. Streaming at the live edge and while
scrolled away, the Agent Saul mobile panel focus journey, and citation evidence
Dialog label/Escape/return-focus behavior were therefore not exercised by this
fixture pass. The synthetic document scope mismatch needs diagnosis before
those journeys can be called accepted; no alternate or production model path
was used.

The built FastAPI console was also opened at `/console/` under the production
same-origin CSP. The HTML and hashed JS/CSS assets loaded with HTTP 200, but
the browser recorded two blocked inline-style operations under `style-src
'self'` and a blocked `data:image/svg+xml` load under `img-src 'self'`. This is
a failed production CSP acceptance signal. This pass did not loosen CSP or
attribute the violations to the migrated primitives, so no security policy
change was made. Reduced-motion emulation and reliable narrow/tablet/desktop
boundary measurements were not established in this preview run.

Cleanup timed out on the first fixture cleanup attempt; the idempotent retry
completed and reported zero fixture documents, chunks, history rows, graph
edges, and Redis keys remaining. The private manifest was removed, both
loopback listeners were stopped, and both preview tabs were closed. No tests
were authored or run. This is targeted partial acceptance only; task 3.4
remains unchecked and task 3.5 has not started.

### Production-mount CSP and deterministic flow follow-up — 2026-12-02

The prior production-mount CSP events were attributed before changing the
console bundle. The `style-src-elem` event came from Sonner's runtime CSS
insertion (`sonner/dist/index.mjs`, rendered in the shared vendor bundle); the
blocked SVG data image was the Tailwind Forms select background rule. The two
reported style messages were the same Sonner style-element source. No evidence
showed a blocked style attribute or a violation from the FastAPI shell. The
console now renders notifications from a local external-store queue with
static CSS, and overrides the generated form-control SVG backgrounds using
same-origin CSS. FastAPI's CSP was not changed and no inline/data source was
allowed.

On the rebuilt production FastAPI mount, a fresh `securitypolicyviolation`
listener captured zero events across a page reload, tenant selection, and
navigation into Agent Saul. The page had no dynamically injected `style`
elements; the select computed to `background-image: none`. Historical console
entries shown by preview still contained the earlier violations, so only the
fresh listener and post-rebuild page state were used as evidence. This browser
check did not exercise a notification toast or every console route.

The earlier missing root-team record was a workspace-selection issue. The
fixture principal has multiple memberships and the browser starts without an
active workspace when there is more than one. The earlier pass verified the
synthetic document under a different membership and received 404. After
selecting the fixture manifest's authorized team workspace, the same document
status request returned 200 and the UI showed `Ready`; no fixture or real
policy change was needed.

With the run-scoped deterministic graph and no model or embedding calls, the
review UI streamed its 40 delayed recovery-branch chunks. During that stream,
the browser remained at `scrollY = 0` while the response appeared below the
current reading position; it did not force the reader to the live edge. The
UI then showed the server-reported progress outcome. The separate initial
attempt made after the prior session expired returned 401; refreshing through
the guarded session bridge restored the test session. This confirms a live
stream and reader-position behavior, but not the full connection-loss and
retry semantics in task 3.4.

At 390px, the mobile workspace navigation opened as a dialog. Escape closed
it and restored focus to `Open navigation`. The run did not produce an
evidence-dialog journey, so evidence dialog labels, focus, and Escape behavior
remain unverified. Other task 3.4 journeys, route breadth, connection loss,
and task 3.5's full visual, focus, and motion acceptance also remain open.
Tasks 3.4 and 3.5 remain unchecked.

### Sonner CSP restoration follow-up — 2026-12-02

Restored the required shadcn Sonner integration at the console composition
root. The custom notification queue and hand-built toaster were removed;
confirmed outcome helpers now call Sonner's success/error API while retaining
the existing attempt-id deduplication bound and identity/tenant reset behavior
(`toast.dismiss()` plus dedupe reset). Sonner theme is derived from the
existing root `data-theme` attribute, so the toaster observes the console's
preference without introducing a separate theme owner. There remains one
mounted Toaster, and pending or ambiguous outcomes remain inline.

Sonner 2.0.8 exports `sonner/dist/styles.css`, but both package entrypoints
unconditionally inserted that stylesheet through a module-scope helper. Bun's
native pinned-package patch removes only the helper and its invocation from
the ESM and CommonJS entrypoints; the official stylesheet is imported into the
production bundle as a same-origin hashed CSS asset. The FastAPI CSP files were
not changed, and the independent Tailwind Forms select-background fix was
preserved.

`bun install --frozen-lockfile`, `bun run check`, `bun run lint`, `bun fmt
--check`, `bun run build`, and `openspec validate expand-console-api-coverage
--type change --strict` completed successfully. Static bundle inspection found
Sonner selectors in `vendor-shared-nsjxEyDJ.css`, the production HTML links
that same-origin stylesheet, and no `__insertCSS` marker in emitted JavaScript
or either patched Sonner entrypoint. The browser preview service reported no
available browser (`available: false`), so a fresh CSP event capture and an
actual notification appearance/dismissal were not exercised in this follow-up.
No tests were added or run. Tasks 3.4 and 3.5 remain unchecked.

The refreshed console checks completed with `bun run check`, `bun run lint`,
`bun fmt --check`, and `bun run build`; the build retained only the two
existing third-party Zod annotation warnings. No tests were authored or run.
The guarded fixture cleanup removed its manifest and seeded rows; the local
API process and preview tab were stopped/closed.

### Task 3.4 resumed offline acceptance check — 2026-12-02

`preview_status` returned `available: false`, with no controlled tab. No browser
acceptance surface could be opened. `ss -ltnp` showed no listener on the guarded
API/Vite ports (`127.0.0.1:5000` and `127.0.0.1:5173`), so this pass did not
reuse or start a fixture session. The authorized-team rule and fixed fixture
manifest remain documented above; no fixture records, identity, production
graph, model, or embedding calls were made.

#### Offline production-bundle evidence

- `cd apps/console && bun run build` completed successfully. It emitted the
  production HTML and hashed JS/CSS assets. The only output warnings were the
  existing two Rollup `@__PURE__` annotation warnings from Zod.
- Static inspection of the built output found the hashed external
  `vendor-shared-nsjxEyDJ.css` linked by `index.html`; it contains Sonner's
  `[data-sonner-toaster]` and `[data-close-button]` rules. The production JS
  contains the Agent Saul success and transient-failure messages and the
  Sonner close-button configuration. The Sonner package patch is present in
  `apps/console/patches/sonner@2.0.8.patch`; it removes its module-scope
  `__insertCSS` helper and invocation from both package entrypoints.
- This static check proves the compiled assets and Sonner close-button code
  are present. It does not prove a toast becomes visible, can be dismissed by
  pointer or keyboard, or disappears after dismissal.
- The built CSS still contains Tailwind Forms' data-URI select background
  declaration. The built JS also contains generic `document.createElement("style")`
  code in the shared React/vendor chunk. The latter is not Sonner's patched
  helper. Without a browser `securitypolicyviolation` listener on the mounted
  FastAPI document, the effect of the active cascade/runtime on CSP cannot be
  established from those strings alone. Therefore this pass makes no fresh
  zero-CSP-violation claim; the earlier production-mount capture above remains
  evidence only for its earlier bundle.

#### Source contract review; browser scenarios still blocked

- `RunProvider` maps a transport close without a terminal outcome to
  `unconfirmed` and marks progress as `checking`. `openSession` reads the
  authorized transcript and current interrupts before marking the session
  resolved; failed or incomplete reads leave recovery unavailable. Its source
  path contains no automatic `runAgent` replay. This is source evidence only:
  no disconnect was induced and no visible Checking/recovery sequence was
  observed in a browser.
- Identity/session change handling clears notification and transient workspace
  state and invalidates/aborts superseded reads. No in-flight identity change
  was exercised.
- The source exposes the plan and clarification/findings interrupt paths,
  per-interrupt answer mapping, and resolved-current-interrupt reads. The
  deterministic fixture documented above produces plan and findings-review
  interrupts, not a clarification or resolved-elsewhere response. No supported
  clarification or resolved-elsewhere browser variant was available in this
  pass.
- The OCR-specific affected-document return journey remains unsupported by the
  documented fixture. No authorized affected-document return contract was
  found in the inspected console surface; browser behavior for the explicit
  unavailable path and same-session reauthorization remains unobserved.
- Evidence dialog source retains an opener reference, explicit close cleanup,
  and saved scroll-position restoration; Radix Dialog primitives own modal
  focus management. No evidence-dialog open/close, focus-return, or scroll
  restoration observation was possible without a browser.

No source defect was established by offline inspection, so no implementation
change was made. No tests were authored or run. Tasks 3.4 and 3.5 remain
unchecked. To close 3.4, a browser preview must become available for the
correct registry-backed identity and authorized team workspace; at minimum the
missing toast/dismissal and fresh built-FastAPI CSP observations, disconnect
reconciliation, decision/clarification branches, OCR unavailable path, and
evidence-dialog focus return remain unobserved here.

### Task 3.4 guarded browser continuation — 2026-12-02

The preview was available on retry. The guarded fixture was seeded with the
documented development-only command, and the built FastAPI app served the
compiled console from `127.0.0.1:5000`; the pre-existing Vite listener was not
used for this production-mount capture. The browser selected the exact team
workspace from this run's fixture manifest (the UI shows duplicate tenant
labels, so selecting by label alone is ambiguous). Its synthetic root-team
document status read returned HTTP 200 and the UI showed `Ready`.

#### Production-mount CSP

A new `securitypolicyviolation` listener was active in the mounted console
document before navigating into Agent Saul. That fresh capture recorded one
`style-src-elem` violation with `blockedURI=inline`, from
`vendor-shared-C62aa-tR.js:79`, while the Agent Saul surface mounted. The
listener did not record an image violation in this capture. This is a failed
production CSP acceptance signal for the current bundle. The source path
includes Radix Dialog scroll-lock behavior through `react-remove-scroll` /
`react-style-singleton`; the CSP was not weakened. A browser snapshot also
showed the Radix overlay/focus guards on the earlier page, but no evidence
Dialog was opened, so this does not establish evidence-dialog focus or
scroll-restoration behavior.

#### Disconnect and authorized reconciliation

The first synthetic run reached one server-backed `plan_approval` interrupt.
Navigating away while its AG-UI phase was pending closed that consumer. A
fresh page load for the same session then fetched the owner-authorized session
transcript and current-interrupt reads and rendered `Action required · 1
prompt · 0/1 valid answers` with the plan approval form. The newly loaded
page's resource entries showed those reads and no new `/agui/runs` request;
the approved action was presented from server state rather than replaying the
phase. This is positive evidence for reconnect reconciliation and no automatic
run replay in this fixture path, but the initial stream did not reach a
confirmed terminal outcome and late old-phase events were not injected.

Submitting the displayed plan approval left the UI at `Sending your decision`.
The local API log then reported a closed Postgres connection during request
commit. No subsequent authorized terminal read or completed phase was
observed. Consequently no actual Sonner toast appeared, and its visible
dismissal behavior remains unverified despite the restored Sonner source and
hashed external stylesheet. The same interruption prevented an evidence-backed
report/dialog journey.

#### Remaining browser requirements

- Clarification and resolved-elsewhere reconciliation were not produced by
  this deterministic graph fixture; both remain unverified in browser.
- The fixture does not produce OCR intake or an affected-document return
  contract, so OCR-unavailable UI and same-session reauthorization remain
  unverified.
- Identity/session change during a run was not exercised.
- The evidence Dialog was not opened; focus entry, Escape, focus return, and
  reader-position restoration remain unverified.
- A real Sonner notification and pointer/keyboard dismissal were not observed.
- The mounted bundle currently violates CSP as above. This must be resolved
  and recaptured before production-mount CSP acceptance.

Fixture cleanup completed and reported status `cleaned`, with zero remaining
graph edges and Redis keys in the fixture namespace. The guarded API was
stopped and both owned preview tabs were closed; the unrelated Vite process
was not stopped. No tests or test suites were run, no production graph review
was performed, and no task checkbox was changed. Tasks 3.4 and 3.5 remain
unchecked.


### Additional production-graph review attempt — 2026-12-02

The user authorized one additional synthetic review with the configured Gemini/model services, including normal approval resumes within that same review. I used the built FastAPI console on loopback port 5001, a fresh incognito preview tab, the registry-backed root identity, and a distinct private fixture manifest at `/tmp/agui_review_20261202_luna_3_4.json`. I did not use Docker, Vite, or the guarded graph-substitution server.

Startup evidence: the normal application log recorded `Agent Saul graph initialized`; `/health` returned 200 with all seven dependency probes healthy. The configured Agent Saul limits were 32 model calls, 30 retrieval calls, 50 tool calls, 100,000 tokens, and 1,800 seconds. The guarded development fixture seeded three documents, three chunks, 40 history sessions, and one typed development Graphiti edge. The Agent Saul page showed the manifest's exact root-team document as Ready and added it to scope; its authorized status read returned `completed` with one chunk and zero verified chunks.

I submitted one review question about the synthetic document's stated notice period and retrieval-only limitation. The authorized `POST /api/v2/agent-saul/sessions` returned 200 and created session `b89fd6e8-45e1-47d4-83cc-6eb7d7e8356d`; I immediately added that exact session to the private fixture manifest for cleanup. Browser resource timing confirmed a request to `POST /api/v2/agent-saul/agui/runs`, but the browser did not provide its response status. The page then cleared scope and showed “The console could not confirm your sign-in context.” The owner session-list read returned 503 `DATABASE_ERROR: Tenant selection read failed`; subsequent bounded reads of report, transcript, and export each timed out after seven seconds. The preview screenshot channel also stopped producing frames, though page evaluation remained available. No interrupt or successful run outcome was confirmed, so no resume was sent. I did not replay the review.

This attempt did not verify a fresh citation/evidence handle, a finalized report with provenance after reload, or transcript/export content. It does not close task 3.4; task 3.5 remains open and was not started. No tests were added or run.

Cleanup closed the owned preview tab and stopped only the port-5001 backend. Guarded cleanup removed three documents, three chunks, 41 history/review sessions, 82 messages, two memberships, one tenant, six checkpoint threads, and the exact Graphiti edge; it reported zero remaining Graphiti edges and Redis keys and removed the private manifest. A read-only PostgreSQL verification returned zero rows for the exact review session, its messages, all three fixture documents, and all three fixture chunks. Port 5001 had no listener afterward.

### Read-only 503 diagnosis — 2026-12-02

The surviving browser activity records the same-origin owner session-list read
returning HTTP 503 `DATABASE_ERROR: Tenant selection read failed` at
13:20:22 UTC. This is the auth dependency path, before the session-list route
body: `get_current_authorization_context` calls
`TenantMembershipService.resolve_tenant`, which queries SQL
`app_tenant_memberships`; its
`SQLAlchemyError` branch emits `tenant_selection_read_failed` and returns the
retryable infrastructure error rendered as 503. This is consistent with a
PostgreSQL/membership-read failure, not evidence of rejected credentials or a
tenant authorization denial. The route’s downstream summary query and Agent
Saul graph are not reached when this dependency fails.

The only surviving local service artifact is `/tmp/saul_health_5001.json`:
the health request returned 503 with Postgres probe timeout and the Redis,
MongoDB, Neo4j, Neo4j-plugin, and Cognee probes also unhealthy at roughly two
seconds; Graphiti alone was healthy. Thread activity then records a health
request returning 200 at 13:21:31 UTC. This establishes transient service
unavailability around the failure, but not whether Postgres itself, connection
pool/driver state, event-loop starvation, or another shared runtime condition
caused it. No surviving Uvicorn exception log, SQLAlchemy exception detail, or
request/correlation ID was found.

The browser recorded one resource entry for `POST /api/v2/agent-saul/agui/runs`,
but did not capture its response status; later bounded report, transcript, and
export reads timed out. Thus the evidence proves request dispatch from the
browser only. It does not prove server receipt, model invocation, run completion,
or a model-budget timeout. No separate authentication failure is supported by
the 503 payload; the UI’s “could not confirm sign-in context” is the resulting
client state after an infrastructure failure. No cause beyond transient
tenant-membership/database-path unavailability is established.

No code change is justified from this evidence alone. Next no-model action:
start the API against the same development DB and capture one authenticated
owner session-list request with its response correlation ID and the redacted
`tenant_selection_read_failed` exception chain/connection pool state. If that
confirms a database or pool fault, fix that specific fault, then verify the
existing owner-authorized reads before any review replay. Task 3.4 remains open.

### Radix scroll-lock CSP follow-up — 2026-12-02

The production CSP event path was confirmed in installed sources: Radix
`DialogOverlay` mounts `react-remove-scroll` with `allowPinchZoom: true`;
`react-remove-scroll` defaults `removeScrollBar` to true and its sidecar then
mounts `react-remove-scroll-bar`, whose `RemoveScrollBar` renders the
`react-style-singleton` style element. This is the scrollbar-style emitter
behind the observed `style-src-elem` event.

Applied the pinned Bun patch to `@radix-ui/react-dialog@1.3.1` only at the
`DialogOverlay` `RemoveScroll` call, setting its supported
`removeScrollBar={false}` option. This leaves the Radix and react-remove-scroll
protocols in place: event isolation, overlay/content shards, nested layers,
focus management, Escape/keyboard behavior, and `allowPinchZoom` remain
unchanged. The optional scrollbar component no longer mounts for Radix dialog
and sheet overlays. Same-origin CSS now reserves scrollbar geometry with
`scrollbar-gutter: stable` and locks document scrolling while an open console
Dialog overlay is present. The FastAPI CSP and `style-src 'self'` were not
changed. `react-style-singleton` remains bundled, so bundle text alone is not
evidence that no other consumer can invoke it.

The production build succeeded and includes the patched
`removeScrollBar:!1` call and the external CSS rules. Bun check, lint, format
check, and strict OpenSpec validation passed. T3 preview reported
`available: false`; no browser tab or production mount could be opened in this
session. Therefore there is no fresh post-fix CSP event capture, no observed
open/close scroll/focus/pinch-zoom behavior, and no proof that the remaining
style-singleton code is dormant at runtime. No tests were authored or run.
Tasks 3.4 and 3.5 remain unchecked pending that browser evidence and the
other outstanding acceptance journeys.

The requested preview-open attempt against `http://localhost:5000/console/`
failed with `ERR_CONNECTION_REFUSED`; no service was started or restarted.

### Task 3.4 no-model production-mount follow-up — 2026-12-02

- Started the documented `make backend` command on `127.0.0.1:5002` with
  `AGENT_CONSOLE_ENABLED=true`; no Docker or Vite process was used. The existing
  `apps/console/dist` was not rebuilt or replaced. `/health` returned HTTP 200
  with correlation ID `UmrtpNW9TTiEaKxZacCHy`; its payload was degraded because
  the PostgreSQL probe was unhealthy while Redis, MongoDB, Neo4j, Graphiti, and
  Cognee probes were healthy. `/console/` returned HTTP 200 with correlation ID
  `cryS6pY3WbTjoQVkuoQSo`, the existing content-hashed production assets,
  `Cache-Control: no-cache, no-store, must-revalidate`, and the production
  same-origin CSP (`style-src 'self'`). The only listener was loopback port
  5002. The served HTML referenced the existing hashed JS/CSS, and a literal
  bundle check found `removeScrollBar:!1` in its loaded `vendor-shared` JS plus
  `scrollbar-gutter:stable` in the loaded CSS.
- `preview_status` showed no existing tab; opening the production mount loaded
  the `Saul Review Workspace` document. The page was evaluable, but screenshot
  capture failed with “The browser is not producing screenshot frames.” The
  registry-backed root identity was refreshed through the documented
  `ensure_test_session` path after its saved session expired; `/api/v2/auth/me`
  returned 200 and matched the registry identity without exposing its value.
  The read-only tenant-choice request returned 200 and included two same-named
  `AG-UI acceptance tenant` entries, so the UI selected the first listed team.
- A bounded owner session-list request from that production-mounted browser
  returned 200 with correlation ID `xPGXs1dknm_Aa1pjjoU98`, five summaries,
  and `hasMore=true`; the response contained status, attention, interrupt
  reason, and one-document scope counts. No transcript content was requested
  from the browser during this successful pass. Subsequent CLI repeats omitted
  `Origin` and returned the expected same-origin guard error
  `CONSOLE_ORIGIN_FORBIDDEN` (403; correlation IDs
  `r47L24_rcsIke__Ms5twK` and `Uz4yDfyCV3gud4vnIQJat`). The API process then
  exited, and the origin-correct bounded retry could not connect to port 5002.
  No session-list 503 or SQL tenant-selection exception was observed, so there
  is no new SQL exception class or pool-checkout evidence to report. The
  PostgreSQL health probe alone does not establish a cause.
- Attached a fresh `securitypolicyviolation` listener to the production-mounted
  document before the DOM interaction attempt. The listener recorded zero
  events during that attempt, but the interaction did not yield affirmative
  Sheet open/close, Escape dismissal, or focus-restoration state; screenshot
  frames were unavailable. No citation Dialog was opened because the browser
  pass did not establish an authorized evidence fixture/handle. Sonner
  appearance and dismissal were not exercised. No model or embedding call,
  review submission, or test-data write was made; the only persistent change
  was refreshing the registered test session.

This is partial operational evidence only. Tasks 3.4 and 3.5 remain unchecked.
The API process no longer owned port 5002 at the end of the pass; the preview
tab was no longer under this caller's control and was not closed by this run.

### Task 3.4 / 4.2–4.6 bounded production-mount continuation — 2026-12-02

- Started the documented `make backend` command on `127.0.0.1:5002`. The first
  launch omitted `AGENT_CONSOLE_ENABLED=true`, so `/console/` correctly returned
  404; that process was stopped. A single restart with the flag enabled served
  the current `apps/console/dist` mount at HTTP 200 with the expected
  same-origin `style-src 'self'` CSP, current no-store HTML cache policy, and
  correlation ID `i6NneV_jOWRSHLWroJihr`. `/health` returned HTTP 200 and
  reported overall healthy; its separate dependency entries for Postgres,
  Redis, MongoDB, Neo4j, Neo4j plugins, Graphiti, and Cognee each reported
  healthy. This health result is operational context only, not proof of any
  browser workflow.
- Opened a fresh owned preview tab for the production mount. Page evaluation
  confirmed the `Saul Review Workspace` document and attached a fresh
  `securitypolicyviolation` listener before interaction; the listener remained
  empty through the bounded interaction attempt. At a 390×844 CSS viewport,
  the DOM exposed the `Open navigation` button. Preview click timed out after
  10 seconds with the browser-frame path unavailable. Programmatic button click
  and Enter key dispatch left `aria-expanded="false"`; no dialog/sheet role
  appeared, and `document.activeElement` stayed on the trigger. Therefore no
  positive Sheet open, Tab containment, Escape dismissal, focus return, or
  open-sheet background scroll-lock geometry was established. The root could
  scroll while no sheet was open, which does not satisfy the scroll-lock
  criterion. No screenshot was available.
- Did not authenticate the browser, select a tenant, or seed the guarded
  registry fixture because the browser input path could not establish the
  required authorized fixture context. Consequently there is no authoritative
  bootstrap `new_reviews_available=false` observation, composer admission
  result, history/export control observation, or recovery scenario evidence
  for tasks 4.2–4.6. No resume/write request, review action, model call,
  embedding call, or test-data mutation was made; no fixture cleanup was
  needed. The feature-flagged API process was stopped and all three preview
  tabs created in this continuation were closed.

This is a bounded partial attempt only. Tasks 3.4, 3.5, and 4.2–4.6 remain
unchecked. Smallest actionable next step: restore a preview browser that can
produce frames and dispatch input, then repeat the authorized fixture-backed
browser pass against the existing built mount.

### Focused mobile workspace Sheet acceptance — 2026-12-02

- Started the feature-flagged FastAPI mount with the documented loopback
  `make backend` command on port 5002. The first preview-open raced application
  startup and reported `ERR_CONNECTION_REFUSED`; after `/console/` returned
  HTTP 200, preview-open succeeded. The served document returned HTTP 200,
  `Cache-Control: no-cache, no-store, must-revalidate`, and the production
  same-origin CSP (`style-src 'self'`).
- Set the preview CSS viewport to 390×844 and attached a fresh
  `securitypolicyviolation` listener after a page reload at that width. The
  first resize-in-place left the mounted sidebar in its desktop React state
  even though `matchMedia("(max-width: 680px)")` was true; the provider
  initializes this state on mount and listens for media-query changes. Reloading
  at the narrow viewport initialized the mobile branch.
- The preview could not produce screenshot frames (`Preview snapshot failed:
  Preview automation snapshot failed: The browser is not producing screenshot
  frames. For a desktop tab, show or restore the T3 Code window and try again.`)
  and its locator click timed out after 10 seconds. Using the grounded visible
  `button[aria-label="Open navigation"]` with DOM `.click()` after the mobile
  reload set `aria-expanded="true"` and opened the actual dialog named
  “Workspace navigation”. This records DOM-triggered activation, not mouse
  evidence.
- With the dialog open, its rectangle was x=0, y=0, 352.875×844 CSS pixels;
  the dialog's client and scroll heights were both 844. The document root's
  computed overflow was `hidden` while the body's was `visible`, with the page
  body taller than the viewport. The listener recorded zero CSP violations
  through open and close interactions. This is static geometry and computed
  scroll-lock evidence, not a gesture-based scroll attempt.
- A supported preview keyboard `Escape` action closed the dialog, returned focus
  to “Open navigation”, and restored root overflow to `visible`. In a separate
  DOM-triggered check, the visible “Close navigation” trigger closed the dialog
  and likewise returned focus. Keyboard Escape is observed; keyboard opening,
  Tab containment, reduced-motion behavior, and screenshot-backed visual
  evidence remain unverified.
- No login, tenant selection, or review/history API read was attempted in this
  focused continuation. No model or embedding call, review write, test, or CSP
  change was made. The production bundle and application source were not
  changed. Tasks 3.4 and 3.5 remain unchecked.

### Guarded deterministic production-mount continuation — 2026-12-02

- A bounded check of the configured development PostgreSQL endpoint resolved
  and accepted TCP. The already-running port-5000 API had the console flag off
  and returned 404 for `/console/`; it was left untouched. The guarded
  `agui_browser_server.py` process was started with the console flag on at
  loopback port 5001 and the existing deterministic in-memory graph. The
  production FastAPI mount returned 200 for `/console/`, with the expected
  same-origin restrictive CSP and no-store HTML policy. All five hashed JS/CSS
  assets referenced by that index returned 200. No bundle build was run.
- T3 Preview opened the owned Incognito tab and rendered the app DOM, but the
  screenshot channel again failed with “the browser is not producing
  screenshot frames.” The owner identity was re-logged in through the guarded
  registry helper after `/auth/me` rejected the previously cached cookie as
  expired. Selecting this run's synthetic team enabled the normal tenant
  header path. The authenticated bootstrap returned
  `new_reviews_available=true`; the authorized synthetic document status read
  returned `completed` with one chunk and zero verified chunks.
- One deterministic browser review was started for the synthetic document.
  The owner-authorized current-interrupt read returned one open
  `plan_approval`. I submitted one approval. The UI then showed that the answer
  remained unconfirmed and that resume was held pending authorized session
  state; a subsequent owner-authorized current-interrupt read still showed the
  plan approval open. I did not replay the resume or infer that it had been
  applied. The run used the local deterministic graph only; no hosted model or
  embedding was called. This is partial evidence for the pending-answer safety
  path, not the full lost-response matrix.
- Exact fixture cleanup returned `cleaned`: 41 history/review sessions, 84
  messages, three documents, three chunks, two memberships, one tenant, seven
  checkpoint threads, and all fixture Redis keys removed; zero Redis keys
  remained. The private manifest was removed. The guarded port-5001 process
  and owned Preview tab were stopped/closed. The unrelated port-5000 process
  remains untouched. During guarded server shutdown, its asynchronous Postgres
  listener logged a closed-connection error; fixture cleanup had already
  completed successfully.

This continuation confirms the production mount, CSP, hashed assets, selected
owner scope, bootstrap capability, and ready synthetic document. It does not
cover the required five journeys, the remaining 4.2–4.6 cases, mobile/wide
visual and focus acceptance, or screenshots. The Preview frame failure and the
unconfirmed still-open plan interrupt prevent authoritative completion claims.
Tasks 3.4, 3.5, and 4.2–4.6 remain unchecked.

### Bounded route-navigation and slow-stream continuation — 2026-12-03

- Reused the guarded production FastAPI mount on loopback `127.0.0.1:5001`
  with the existing built bundle and console flag enabled; no rebuild occurred.
  The browser and login-only helper both used the exact owned loopback origin
  and port. The registry session was refreshed through login only after an
  authenticated read failed; no registration or verification request was made.
- Selected the run-scoped synthetic team and verified its root-team document
  as ready. Authenticated Agent Saul bootstrap and owner session-list reads
  returned 200. One guarded slow synthetic run returned 200 with
  `text/event-stream; charset=utf-8`; bounded event-name evidence reached 41
  events before route navigation. No SSE payload content was recorded.
- While the stream was active, in-app navigation to Account ended the browser
  stream reader and rendered the signed-out Account view. The subsequent
  `/api/v2/auth/me` read returned 401, with cause unconfirmed. After login-only
  refresh on the same origin, the owner-authorized session list correlated the
  tracked run with server status `cancelled`; the authoritative current-
  interrupt read returned 200 with zero open interrupts. No decision,
  approval, resume, or uncertain write was replayed.
- Preview snapshot failed with “The browser is not producing screenshot
  frames”; a later evaluation timed out after 15 seconds. CUA initialization
  failed with `CUA_REPL_ENABLED_SURFACES is required`. DOM evidence was usable
  for route, readiness, and the initial stream state, but no second browser
  surface was available. Full five-journey acceptance, live recovery/read
  failure behavior, report/transcript/export, narrow/wide focus and visual
  acceptance, and a switch to a second principal remain unverified.
- Exact fixture cleanup timed out once, then a retry against the same private
  manifest returned `cleaned`, with zero fixture document/session rows left,
  all six checkpoint identities processed, and zero Redis keys remaining. The
  manifest was removed, the owned tab was closed, and port 5001 is closed. No
  tests, model, embedding, Docker, or interrupt write were run.

This continuation supplies only partial stream-cancellation evidence. Tasks
3.4 and 3.5 remain unchecked; tasks 4.2–4.6 remain unchecked because their
required failure, reconciliation, retry, paging, and accessibility scenarios
were not covered. The dependent harden-agent-saul-review-resilience task 1.1
therefore remains pending.

### Router detail and active-phase follow-up — 2026-12-03

The related router acceptance pass independently confirmed that the
authenticated synthetic Documents detail path survived a full reload and
loaded the authorized root-team document as `completed` after selecting the
run-scoped team. The Agent Saul page also reported the document `Ready`, but
its start control stayed at “Preparing review…” and no AG-UI run request or
SSE phase reached the guarded acceptance bridge. Sanitized resource timing
showed an owner-authorized session report read returning HTTP 500 after about
36.8 seconds. No identity transition, interrupt write, or replay was attempted.
Thus this pass adds no evidence for tasks 3.4 or 4.2–4.6 and does not satisfy
the active-phase behavior required by 3.5. The 500 is recorded as an
environmental blocker; no feature behavior change is justified by this
observation alone.

### Preflight/report failure source trace — 2026-12-03

The available browser record has a report GET returning 500 after about 36.8
seconds and the start control remaining at “Preparing review…”, but it does
not include the statuses/timings for session creation, the separate authorized
document-readiness GET, or the `HttpAgent.runAgent()` request. No new AG-UI run
was observed, so the browser record does not locate the stalled phase.

Source trace rules out direct frontend-await coupling: `AgentSaul.tsx:start`
awaits `preflightSession`, then `checkDocumentStatus`, then `beginRun`; the
session detail's `FinalReportPanel` starts `readSessionReport` with `void` and
does not gate that sequence. The report HTTP handler separately checks the
owner-authorized session metadata and review fact, then calls the graph
checkpointer's `aget_state()`. A checkpointer/database failure can therefore
explain a report 500 without proving why session creation, readiness, or SDK
launch did not appear in the fixture manifest. Shared backend resource
contention remains possible but unproven; the recorded 500 is insufficient to
attribute causality or justify changing retry/timeout behavior.

T3 Preview reports unavailable in this continuation, so no isolated runtime
reproduction could capture the missing phase timings. No request was made to
port 5000, no test or model call was run, and no write was replayed. Keep task
3.4/3.5 and router acceptance unchecked pending browser evidence. The same
phase trace does not satisfy `harden-agent-saul-review-resilience` task 1.1.

### Deterministic corpus fixture and guarded Playwright continuation — 2026-12-03

The browser fixture now uses the fixed `SYN-01` source identity registered in
the credentials fixture registry and corpus acquisition metadata. It verifies
the in-repo artifact hash and synthetic-owned status before seeding, derives
stable row IDs from the fixed source namespace and labels, and refuses an
existing private manifest or any existing exact fixture rows. SQL collisions
are checked before fixture writes; the optional exact Graphiti identity is
checked before SQL writes and again before graph persistence. A detected
collision removes only the newly created manifest and never invokes cleanup
against the colliding identity. Existing registry tenant memberships are left
unchanged. The seeded text and deterministic graph answer now match the
normalized SYN-01 statutory passage rather than the former unrelated
notice-period example.

T3 Preview returned `available: false`. The already installed local Python
Playwright Chromium fallback was available. The guarded server used the
production FastAPI mount on `127.0.0.1:5001`; the browser login bridge and
`/api/v2/auth/me` returned 204 and 200 after one login-only refresh from the
registry. A duplicate tenant display name initially selected a different
workspace and produced document-status 404. Selecting the exact tenant from
the private run manifest changed the authorized document-status read to 200,
and the ready synthetic document appeared in the review scope.

One review submission did not reach SSE. Session creation reached the
production route, but the PostgreSQL connection closed while the request
dependency committed. The browser received no confirmed session response or
interrupt; no decision was submitted and no retry was sent. A scoped read of
the newly created run tenant found exactly one session outside the 40 seeded
history sessions. Its API-generated ID was recorded in
`/tmp/agui_browser_fixture_manifest.json` before cleanup. No new run thread or
message ID was observed.

The guarded cleanup removed only that manifest's fixture records, tenant,
memberships, exact Graphiti episode, Redis lock keys, and the captured
application session. The private manifest was removed. A post-cleanup
read-only query found zero fixture documents, chunks, history sessions,
history messages, application sessions, tenant, and memberships. No listener
remained on port 5001; the pre-existing listeners on ports 5000 and 5173 were
left untouched. No model, embedding, Docker, test, or test suite was run.

This is fixture-safety and preflight evidence only. The production session
commit failure prevented the run from reaching SSE, so the five review
journeys, full failure reconciliation matrix, identity transition, mobile and
wide visual/focus pass, and task 3.5 remain unverified. Tasks 3.4, 3.5, and
4.2–4.6 remain unchecked; no ambiguous decision was replayed.

### Continuation scenario-to-evidence inventory — 2026-12-03

| Task | Existing evidence | Acceptance gap |
|---|---|---|
| 4.2 — unconfirmed stream close | `RunProvider` fences the ended generation and leaves an unconfirmed phase; `AgentSaul.openSession` reads the selected owner's transcript and current interrupts and retains visible output on reconciliation. | No fresh browser disconnect, late old-phase event, failed read/Check again, successful reconciliation, or checkpoint read was captured. |
| 4.3 — lost interrupt answer | `submitDecisions` keeps a bounded answer in component memory, scopes it to identity/session/interrupt IDs, and does not replay `resumeRun`; current-interrupt reads distinguish open from resolved-elsewhere. | No lost response, identity/session switch, still-open interrupt, or resolved-elsewhere browser observation was captured. |
| 4.4 — bootstrap and safe-read availability | Bootstrap schema and bounded cancellable `readWithRetry` exist; the earlier acceptance record includes successful auth and session-list reads. | No bootstrap-false/read-failure/retry-budget/navigation-cancellation/identity-change browser matrix was observed. Independent availability of report, transcript, evidence, and export remains unproven in this lane. |
| 4.5 — transcript reading context | The console requests the existing cursor page contract and the Agent Saul view uses its feature scroller. | No older-page insertion, stable row/offset restoration, responsive resize, or evidence-focus browser observation or profiling record was captured. |
| 4.6 — quiet work status | The source models correlated progress stages and uses inline phase state; the earlier pass verified the reduced-motion preference only. | No silent-work, repeated-event/read deduplication, terminal notification, or cancellation-by-navigation/identity browser observation was captured. |

No 4.2–4.6 criterion is marked complete from source inspection alone. T3 Preview
status returned `available: false`; the CUA fallback could not initialize. A
read-only observation found the existing API/Vite listeners on
`127.0.0.1:5000` and `127.0.0.1:5173`; those processes were left untouched. A
health response from the existing API showed PostgreSQL unhealthy at about
2,005 ms, and a later bounded health request timed out. No request was sent to
create a session or start/resume a run through those shared listeners.

One guarded `SYN-01` fixture seed was attempted with a fresh private manifest.
The fixture process exited and the manifest is absent. The runner's normal
failure path performs manifest-scoped cleanup before unlinking; its success
path retains the manifest. A deterministic-collision path also unlinks the
manifest, so absence alone cannot establish which path completed. The command's
exit output and cleanup counts were not captured; this does not establish the
database failure class or fixture row counts. No API session, SSE phase,
checkpoint, or browser evidence is claimed from this attempt. Do not retry the
seed or start another mount until PostgreSQL is stable and a new owned-port
acceptance run can retain its command result.

Tasks 3.4, 3.5, and 4.2–4.6 remain unchecked. The next evidence dependency is a
stable PostgreSQL-backed guarded mount on an owned port, followed by one fresh
synthetic browser attempt with its resume HTTP/SSE and authoritative checkpoint
read captured. The previous uncertain session-create write was not replayed.

### Bounded read-only fixture presence and owned browser attempt — 2026-12-03

A private fixture manifest was present at mode `0600`. Its listed document,
chunk, session, message, and team-tenant identities were used for one read-only
PostgreSQL query. The transaction was set read-only with a three-second
statement timeout; the bounded connection attempt timed out before returning
counts. No fixture identity or tenant count is inferred from that timeout. The
manifest was left untouched, no cleanup was attempted, and no seed was
launched.

T3 Preview status initially reported `available: false`; opening the owned
synthetic accessibility harness on `127.0.0.1:5541` then succeeded. The built
console assets loaded, but the harness returned 404 for `/api/v2/auth/me`, so
the initial workspace remained unavailable with an explicit Retry connection
action. A page-local synthetic identity/bootstrap response allowed the shell to
render, after which the harness's tenant response failed the current console
tenant schema and produced an accessible workspace-unavailable alert. This
observation is client fixture behavior only: it does not prove real identity,
tenant authorization, bounded retry behavior, transcript/checkpoint reads, or
Agent Saul run recovery. The harness tab and owned listener were closed after
the observation. No request reached ports 5000 or 5173; no writes, tests, model,
embedding, Docker, seed, or cleanup command ran.

Tasks 3.4, 3.5, and 4.2–4.6 remain unchecked. The blocker remains: those
criteria require production projections and checkpoint evidence from a stable
authorized backend, while the current local acceptance harness has a stale
identity/tenant contract that prevents reaching those paths.

### Session-create transaction trace and direct-detail reload continuation — 2026-12-03

The session-create path was traced from `POST /api/v2/agent-saul/sessions` to
`PostgresTranscriptRepository.ensure_session()`. The handler completes document
scope/readiness preflight, then calls the transcript repository. That
repository creates its own `AsyncSession` and `session.begin()` context; this
is not the FastAPI `get_postgres_db` dependency. The transaction context owns
the commit while unwinding. The earlier phrase “request dependency committed”
described the request boundary imprecisely. The prior acceptance record did not
capture a sanitized SQL exception class or SQLSTATE for that failed request,
so its exact commit failure cannot be classified from the available evidence.
The repository's explicit `session.rollback()` in the `SQLAlchemyError`
handler occurs after the nested transaction/session contexts have unwound and
is redundant cleanup, but no evidence shows it caused the closed connection;
no transaction code was changed.

An independent guarded mount on `127.0.0.1:5001` served the existing built
`/console/` HTML and hashed assets without rebuilding. After one login-only
request to that exact origin, installed Chromium directly opened and fully
reloaded the synthetic crawler detail, billing subscription detail, and one
fixture-owned Agent Saul session detail. Each route retained its path, returned
the SPA document with HTTP 200, and had a visible `<main>` after direct load
and reload. All 77 observed hashed asset responses succeeded. No session
creation, Agent Saul run, or SSE request was made. T3 Preview status first
reported unavailable; opening the guarded mount later succeeded, and the owned
Preview tab was closed after the run.

The guarded API emitted repeated sanitized `asyncpg_listen` keepalive
`TimeoutError`s (`SELECT 1`) during startup/shutdown. This demonstrates a
current PostgreSQL notification-path timeout, but does not establish that it
was the same failure as the earlier session transaction. The first exact
manifest cleanup returned `DBAPIError`; the documented idempotent retry on the
unchanged manifest completed and reported zero Redis keys and graph edges
remaining. The manifest is gone and port 5001 is closed. Ports 5000 and 5173
were not contacted or changed. The failed earlier POST remains unreplayed and
no new run thread was created. Tasks 3.4/3.5 and 4.2–4.6 remain open pending
stable PostgreSQL transaction service and the still-missing review/identity
acceptance scenarios.

### Owned-port console API fixture continuation — 2026-12-03

The preceding paragraph remains accurate for PostgreSQL-backed
owner-authorized acceptance. This continuation addresses only the isolated
browser harness contract gap; it does not retry PostgreSQL or change the
private live fixture manifest. A temporary Starlette fixture served the
already built console on the owned loopback port `127.0.0.1:5541`. Its identity,
tenant, bootstrap, session, transcript, report, interrupt, preflight, and SSE
envelopes were adapted to the current console Effect Schema/API DTOs.
Playwright blocked every browser request outside that origin. All fixture
values were deterministic, process-local, and synthetic. No real credential,
port 5000/5173, database, Redis, provider, model, or embedding request was made.

**Simulated browser observations:**

- Bootstrap `new_reviews_available: false` produced the composer-only
  admission message while history remained available. Three session-list 503
  responses exhausted the automatic retry budget and exposed Try again; a
  manual retry loaded history. Transcript and report read failures appeared
  independently while each preserved the other view. A delayed retry was
  cancelled after navigation, and an identity epoch change returned to the
  workspace chooser and cleared the selected view. Screenshots and DOM
  captures are in `/tmp/expand-console-api-evidence/44-*`.
- Cursor paging requested the first 30-row page and then the exact
  `transcript-page-2` cursor. After loading older rows, the same visible row ID
  and within-row offset remained anchored (`3`, `-75px` before and after); the
  scroller retained `scrollTop=420` with 60 rows. Evidence is in
  `/tmp/expand-console-api-evidence/45-before-page.png` and
  `45-after-page.png`. The compact navigation attempt did not complete a
  session-history selection/focus cycle, so responsive anchor and focus
  acceptance remains open.
- During a delayed synthetic run, the visible stage remained “Analysis in
  progress” across a silent interval. The live-region text did not change
  during that interval, and no ETA, percentage, or token progress appeared.
  After terminal stream events, the UI reported completion. A second browser
  interaction changed the simulated identity while the same stage was active;
  the workspace chooser replaced the run view and no success/unconfirmed run
  claim remained. No request left the fixture origin. Evidence is in
  `/tmp/expand-console-api-evidence/46-silent-stage.png`,
  `46-terminal.png`, and `46-identity-change-cancel.png`.
- For the client-only decision path, a lost synthetic resume response left the
  submitted answer visible as unconfirmed and did not replay the POST. Switching
  sessions hid the pending answer; changing identity cleared it. A separate
  interrupt-read transition to “resolved elsewhere” retained the safe
  uncertainty copy. These are UI state observations only: the fixture cannot
  prove checkpoint persistence or owner-authorized saved state. Evidence is in
  `/tmp/expand-console-api-evidence/42-*` and `43-*`.

The decision reconciliation interaction exposed a UI defect: error paths
reopened the session with state cleanup enabled, discarding the visible answer;
the asynchronous read also used a render-stale decision snapshot. The in-scope
fix in `AgentSaul.tsx` preserves visible state and passes the submitted answer
snapshot through reconciliation. The production console bundle built
successfully after the fix. No tests were added or run.

These fixture results supersede the earlier statement that the owned harness
could not reach feature paths, but do not supersede any limitation requiring
live authorization, durable session/checkpoint proof, or full responsive
acceptance. Tasks 4.2–4.6 remain unchecked: 4.2/4.3 still need authoritative
reconciliation proof, 4.4 did not demonstrate independent successful evidence
and export reads, 4.5 lacks a completed compact focus/anchor cycle, and 4.6's
full repeated-read acceptance was not established. Tasks 3.4 and 3.5 remain
open as before.

### Owned browser continuation for independent reads and responsive context — 2026-12-03

T3 Preview returned `available: false`, so the authorized local Playwright fallback
used the existing production console bundle on the owned `127.0.0.1:5541` static
fixture. Every browser request was restricted to that loopback origin; API
responses were deterministic, process-local synthetic envelopes. No request
reached ports 5000 or 5173, and no database, Redis, identity credential, model,
embedding, or persistent write was used.

With `new_reviews_available: false`, the composer displayed its unavailable
admission message while history selection remained active. Selecting a
synthetic session loaded its transcript and finalized report, with findings
review and report finalization rendered as separate facts. The NDJSON export
control remained available and completed a browser download named
`transcript-synthetic-review-session.ndjson`. The intercepted request log
contains separate transcript, report, and export reads. Screenshot and download
artifacts are under `/tmp/expand-console-api-evidence/44-independent-successful-evidence-export.png`
and `/tmp/expand-console-api-evidence/44-synthetic-transcript.ndjson`.

The synthetic current-interrupt response did not produce a resolved session
view, so no successful evidence excerpt read or drawer interaction is claimed.
This leaves the successful evidence availability requirement for 4.4 open and
prevents the narrow/wide Escape, focus-return, resize-anchor, and report-link
checks for 4.5. Earlier verified retry, Retry-After, online hint, individual
read failure, cancellation, identity clearing, and wide page-anchor evidence
remain as recorded above. The responsive anchor check returned conflicting measurements: the original selector measured a hidden desktop transcript node after the compact breakpoint, so its 38 px to 0 px movement is not valid viewport evidence. A scoped source change now also observes individual transcript rows, whose heights can change while the capped list box remains the same size; the browser continuation did not reach a visible compact transcript node to verify that adjustment. No product defect is claimed from this run. No tests were added or run.

Tasks 4.4 and 4.5 remain unchecked. Task 4.6 also remains unchecked: prior
synthetic evidence covers a quiet interval, terminal completion, and identity
cancellation, but repeated event/read deduplication and route cancellation with
a live phase were not captured here. This evidence does not satisfy task 4.2's
unconfirmed-stream reconciliation dependency or any durable owner/persistence
claim.

### Recovery control browser check

On an owned loopback mount with simulated session, interrupt, and stream
responses, a single approval POST ended without an SSE terminal event. The
transcript read failed through its retry limit. The transcript row remained
visible and the console offered **Check again**. With the same interrupt in
the next successful read, the transcript remained visible, approval stayed
disabled, and **Check session** remained available. A subsequent read returned
a different interrupt. The console enabled the different prompt without
resending the previous approval. The fixture counted exactly one resume POST
across the exercise.

Manual recovery now preserves the selected transcript and blocks decisions
during an unavailable or pending reconciliation read. A retained submitted
answer blocks its unresolved prompt without disabling a different prompt
returned by a fresh read. Frontend type checking, ESLint, scoped formatting,
and a separate production bundle build passed. This browser check establishes
client behavior only. It does not establish owner authorization or a durable
server decision, and tasks 4.2 and 4.3 remain open.

### Current-interrupt evidence and responsive reading anchor — 2026-12-03

Closed the 4.4/4.5 browser blocker with the owned synthetic console fixture on
`127.0.0.1:5541`. The fixture used a single current interrupt whose payload
matches the current Effect decoder and authorized AG-UI DTO: `reason`,
`responseSchema`, `metadata.ui`, and camel-case `decisionContext` with one
`human_review_required` finding and one `evidenceHandles` entry. The selected
tenant, route, and session were visible before measuring. The browser loaded
`/console/agent-saul/synthetic-review-session`, selected `Synthetic Workspace`,
and rendered the one `Read cited excerpt` control from that interrupt. The
current-interrupt request was
`GET /api/v2/agent-saul/agui/sessions/synthetic-review-session/interrupts`.

With bootstrap `new_reviews_available: false`, the composer showed the
admission message while history, transcript, report, export, and evidence reads
continued independently. The handle control made
`GET /api/v2/agent-saul/sessions/synthetic-review-session/evidence/synthetic-evidence-1`;
the typed response returned status `ok`, exactly one item for the same handle,
and the browser rendered the synthetic excerpt. The report projection exposed
one outline link, with href `#report-finding-finding-1`, matching its sole
projected finding. No report link was derived from the interrupt or transcript.
Prior recorded history/retry, bounded retry, `Retry-After`, online-hint,
navigation cancellation, identity clearing, individual read failure, and cursor
page/export observations remain the evidence for those 4.4 clauses.

Wide and compact evidence dialogs both opened from the projected handle. Escape
closed each dialog and returned focus to its `Read cited excerpt` opener. The
compact pass entered at 390 px in a fresh page, opened Session history, and
reselected the same session before opening the excerpt. After loading the
second cursor page, the first transcript row crossing the scroller edge was row
`2` at offset `-214.5px`; that same row and offset remained after rewrap from
390 px to 430 px and through compact evidence open/Escape. The visible boundary
row changed after rewrap because the prior row became shorter; the tracked
row-plus-offset stayed constant. The 60-row rendered transcript required no
virtualization, so no virtualization profiling was introduced. Evidence
captures: `/tmp/expand-console-api-evidence/44-independent-successful-evidence-export.png`,
`45-wide-evidence-open.png`, `45-wide-evidence-escape-focus.png`,
`45-narrow-history-sheet.png`, `45-narrow-evidence-open.png`, and
`45-narrow-evidence-escape-focus.png`; the intercepted transcript export is
`44-synthetic-transcript.ndjson`. Browser requests were restricted to the
fixture origin and none were blocked as external.

The Escape check exposed that the conditionally rendered Radix dialog could
unmount before its auto-focus callback restored focus. `ReviewSurfaces` now
restores focus to the connected opener after the close render, guarded by the
citation generation so a newer read is not interrupted. The production console
bundle rebuilt successfully after this fix. These observations use process-local
synthetic identity, tenant, session, report, and excerpt values; they establish
client decoding and presentation behavior only. They do not establish live
tenant authorization, server-issued handle provenance, durable evidence, or
persisted report provenance. No backend evidence or provenance was fabricated,
and no tests were added or run.

### Durable Agent Saul reconciliation preflight — 2026-12-03

This continuation attempted the required single bounded PostgreSQL check before
any live fixture write. Before the check, the existing mode-0600 private
manifest was inspected: it belongs to the `SYN-01` synthetic fixture namespace,
contains exact IDs for its seeded documents, chunks, history sessions/messages,
tenant/memberships, Redis keys, and run threads, and lists no application
sessions from a review attempt. The manifest was left unchanged.

The check loaded the configured development environment, opened a read-only
PostgreSQL connection with a three-second connect deadline and a 2.5-second
statement timeout, and ran only `SELECT 1`. It failed during name resolution
with `gaierror` before a database connection was established. No second
database probe, fixture seed, mount, browser request, live write, cleanup, or
request to ports 5000/5173 followed. No fixture-row counts or database health
are inferred from this failed connection.

Static inspection confirms the implemented client behavior: `RunProvider`
closes a phase on EOF without a terminal event, marks it unconfirmed before
publishing the phase, and rejects late callbacks by generation. `AgentSaul`
retains submitted answers only in bounded component memory, scoped to the
identity epoch, selected session, and interrupt IDs; reconciliation uses the
owner-authorized transcript and current-interrupt reads, preserves visible
transcript content on failure, and does not automatically replay a resume.
The prior owned synthetic browser record demonstrates lost-response UI
handling, one resume POST, session/identity clearing, and interrupt changes,
but cannot prove persisted checkpoint state or live owner authorization.

Tasks 4.2 and 4.3 remain unchecked. Their remaining acceptance requires a
reachable stable PostgreSQL-backed owner-authorized run and read-model proof;
the existing probe failure is the stop condition for this continuation. No
source changes or tests were made here.

### Quiet-work announcement and route cancellation check

A manual browser run used a separate production bundle on an owned loopback
fixture with repeated step and state events, a streamed text delta, and a
quiet interval spanning a second bootstrap read. The visible rail and the
dedicated stage announcer initially announced the active stage independently.
The rail now stays visible with live announcements off while the dedicated
region is announcing an active stage. The rail can announce waiting and
terminal status once active-stage announcements end.

After rebuilding, the browser observed one active-stage announcement across
the duplicated events and both bootstrap reads. The streamed token did not
enter a live region. The quiet phase showed no ETA, percentage, or success
toast. Its synthetic terminal success produced one Sonner notification. A
second active phase was left via the Account link. The fixture observed one
stream disconnect and no terminal event for that phase. The second page had
issued only its initial bootstrap read when it left. The earlier identity
transition and delayed-read cancellation observations remain applicable.

App type checking, ESLint, scoped formatting, and the isolated production
build passed. These are browser observations with synthetic protocol responses.
They do not establish a durable backend outcome. Task 4.6 retains its open
dependency on task 4.2.

### Terminal-event, decision, and CSP continuation — 2026-12-03

Ran the built console from `apps/console/dist` on the standalone owned-origin
accessibility harness at `127.0.0.1:5541`, with the same restrictive CSP as the
FastAPI console mount. The harness used only process-local synthetic identity,
tenant, document, session, and stream responses. Playwright observed DOM and
network events directly; no screenshots were needed for these assertions.

| Acceptance clause | Evidence | Result and boundary |
|---|---|---|
| Clarification prompts, Action required count, and focus | A synthetic clarification phase exposed three separate answer fields and `Action required · 3 prompts · 0/3 valid answers`. After submitting one locally validated answer, the affordance read `1/3 valid answers`. Activating it focused the first `Clarification` heading. | Presentation and keyboard focus passed. This is fixture behavior, not a durable server decision. |
| IME and keyboard submission | A `keydown` with Ctrl+Enter and `isComposing=true` produced zero run POSTs. A normal Ctrl+Enter then produced one. | Passed through a synthetic keyboard-event path; this does not emulate an operating-system IME composition session. |
| OCR with no safe return target | The interrupt explicitly said the document-specific handoff was unavailable, would not upload, replace, or resume anything, and instructed reopening the session after remediation. Captured requests contained only session creation and the run; no upload, replacement, or resume request or document-navigation link appeared. | Honest unavailable behavior passed. There is still no authorized affected-document destination in the backend contract. |
| Unknown and stale progress | The fixture sent an unknown `FUTURE_GRAPH_NODE` and a `STEP_STARTED` carrying a stale thread/run ID and the sentinel `credentialed_secret_node`. | The raw sentinel was absent from visible UI, a safe progress summary remained, and the page had no uncaught error. |
| Event after terminal | The fixture's recorded event sequence was `RUN_FINISHED`, a duplicate `RUN_FINISHED`, then `TEXT_MESSAGE_CONTENT` carrying `LATE_EVENT_MUST_NOT_APPEAR`. The UI rendered one completion toast and never rendered that sentinel. | The stream/UI remained unchanged after the terminal. The event log proves the fixture yielded the late frame; it cannot prove the AG-UI client invoked the subscriber after it had already consumed a terminal event. |
| Sonner notification | The confirmed synthetic terminal produced exactly one visible success toast despite a duplicate terminal event. Clicking its close button removed the toast from the DOM. | Visible, deduplicated-for-duplicate-terminal, and dismissible behavior passed. This does not cover every repeated-read or cross-attempt combination. |
| Strict CSP and reduced motion | The CSP listener was attached before page load and remained active while loading the built bundle, opening/closing the mobile navigation Sheet, and streaming. It recorded zero violations. The stylesheet and JavaScript were same-origin hashed assets. Browser emulation reported `prefers-reduced-motion: reduce`; both wide and narrow test contexts used reduced-motion preference. | The post-Zod-prelude built client loaded without the prior `script-src eval` violation. Mobile Sheet opened with root overflow locked; Escape closed it and restored focus to `Open navigation`. |
| Narrow layout | At 390 px, the mobile Sheet opened as a dialog, locked background scrolling, and closed on Escape with focus restored. The document width did not exceed the viewport. | Passed for workspace navigation. Existing 4.5 evidence records wide/narrow evidence dialog Escape focus restoration and the transcript row-plus-offset anchor through reflow/drawer changes. |
| Resolved elsewhere after uncertain decision | A bounded attempt to exercise this state with the standalone history row did not yield a usable current-interrupt projection; the fixture's arbitrary seeded history ID caused the selected-session reads to remain unavailable. A plan-decision variant also did not reach a visible plan prompt in this run. | Not established. No claim is made that the client displayed resolved-elsewhere after a fresh authorized read. Durable 4.2/4.3 owner-authorized reconciliation is still blocked by PostgreSQL reachability and remains open. |

The Zod CSP event was traced to Zod 4's default JIT capability probe, which
attempts `Function()` under the console's strict `script-src`. The entry file
now configures `z.config({ jitless: true })` before dynamically importing the
React bootstrap, so transitive AG-UI/Zod modules cannot run the probe first.
The built-mount capture after that ordering change reported zero violations;
the CSP was not weakened.

This continuation adds client-side evidence to the earlier owner-authorized
browser records. The earlier records remain the evidence for history selection
and restoration, current-interrupt facts, cited evidence, transcript/export,
findings review versus report finalization, and live stream cancellation. The
present synthetic fixture does not replace those backend reads or prove live
authorization.

Tasks 3.4 and 3.5 remain unchecked. Task 3.4 explicitly depends on the durable
reconciliation tasks 4.2 and 4.3, whose owner-authorized outcomes remain
unproven; the resolved-elsewhere presentation also remains unobserved here.
Task 3.5 follows 3.4. No test files were added or run. The standalone server
was stopped after the checks, and no service on ports 5000 or 5173 was used.

### Wrap-up — 2026-12-04

A checklist update briefly marked five pending tasks complete. The checklist
has been corrected to reflect the acceptance record. Tasks 4.2 and 4.3 still
need a correlated, owner-authorized recovery observation through the durable
backend. The quiet-work UI checks are recorded above, and 4.6 still depends
on 4.2. Task 3.4 also needs positive persisted report provenance alongside
transcript/export. Task 3.5 follows 3.4 and still needs a current production
CSP capture while exercising the citation dialog.

At the user's direction, this change was closed with 23 of 28 tasks complete.
Tasks 3.4, 3.5, 4.2, 4.3, and 4.6 remain open in the archived checklist.
The delta specs are preserved in the archive without syncing to the main
specs. Archiving records the closeout without certifying the pending acceptance.
