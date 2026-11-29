# Static acceptance: retrieval feedback capture

## Source review

- Search responses issue a result-specific signed context only while
  `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED` is enabled.
- Context claims are derived from the successful documents search response and
  bind the authenticated tenant/user, bounded query, one served chunk/document
  pair, evidence policy, random response identity, and a 30-minute expiry.
- Capture DTOs accept the signed context, kind, and idempotency key; arbitrary
  query, served IDs, and evidence policy are not accepted from the browser.
- Capture validates signature, principal, and expiry, then the application
  service checks served document IDs against the current authorized allowlist.
- The console reuses one action key for an uncertain retry and blocks duplicate
  in-flight requests. Capture facts contain no answer or evidence body.
- Agent Saul transcript rows remain outside this flow because they do not carry
  trustworthy served-result identity.

## Static gate evidence

**Checked:** 2026-11-28. No test commands were run; existing backend test evidence remains historical.

- `bun install --frozen-lockfile --offline`: passed with Bun 1.4.4; no lock or
  install changes.
- `bun check --threads 4`, `bun run lint`, `bun fmt --check`, and
  `bun run build`: passed. The build reports two non-fatal Rollup notices about
  removable purity annotations in Zod 4.6.7.
- `bun audit --audit-level=high`: passed; zero high or critical findings among
  283 audited packages. An unthresholded `bun audit` confirms one moderate
  minimatch advisory (GHSA-g3hv-75wg-m249) on the ESLint and
  `@typescript-eslint/parser` dependency paths. Bun lists minimatch 3.1.5 and
  9.0.9; the advisory's affected range is `>=7.0.0 <11.0.1`, so 9.0.9 is the
  affected installed version and 3.1.5 is outside that range. Both paths are
  under `devDependencies` only. The advisory is below the configured high
  threshold; no ignore or suppression was added.
- `bun dedupe --check` and `bun prune --check`: passed with no changes needed.
- `uv run ruff check apps/api/src/`, `uv run ruff format --check apps/api/src/`,
  `uv run ty check apps/api/src/`, and `ast-grep scan apps/api/src/`: passed repo-wide.
- `openspec validate add-retrieval-feedback-console --type change --strict`,
  YAML parsing for 2 change contract files and 6 workflow files, and JSON
  parsing for `apps/docs/openapi.json` (OpenAPI 3.1.0): passed. Scoped
  `git diff --check` passed for the changed retrieval-feedback backend and
  OpenAPI paths. `codegraph sync .` reported no changes, and `codegraph status .`
  reported the index up to date (1,514 files, 25,318 nodes, 68,271 edges).
  Strict validation alone does not close task 6.5 while the change is
  incomplete.

## API and evaluation evidence review (task 6.2)

**Reviewed:** 2026-11-28. The focused in-process test run recorded below now
provides dated pass evidence for its listed modules. There is still no
database-backed run output or CI artifact tying the integration claims to the
current working-tree implementation. `SESSION-HANDOFF.md` has no prior
feedback-console backend run record. The manual walkthrough below also remains
unrun. Task 6.2 therefore stays open.

| Acceptance clause | Implementation and test source | Existing durable verification record | Assessment / smallest missing proof |
|---|---|---|---|
| Tenant isolation | `apps/api/src/app/features/documents/application/retrieval/{feedback,queue}.py`; `apps/api/src/app/features/documents/adapters/inbound/http/router.py`; `tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py` | The 2026-11-28 focused unit run below passed the queue HTTP module. | Missing database-backed live-membership and cross-tenant queue/cursor acceptance against the current implementation. |
| Legacy reads / backfill | `apps/api/src/alembic/versions/0036_retrieval_feedback_projection.py`; `apps/api/src/app/features/documents/adapters/outbound/postgres/retrieval_feedback_reconciliation.py`; `tests/integration/features/documents/test_retrieval_feedback_projection.py` | `tasks.md` 1.2 lists an integration command and claimed outcome, but no durable run result exists. | Missing an integration result with audit capture/review and projection identity, including repeated reconciliation. |
| Capture retries | `apps/api/src/app/features/documents/application/retrieval/feedback.py`; `apps/api/src/app/features/documents/adapters/inbound/http/feedback_capture_context.py`; `tests/unit/features/documents/test_retrieval_feedback_idempotency.py` | The 2026-11-28 focused unit run below passed the idempotency module. | Database-backed retry/race persistence evidence remains missing; the recorded unit result only covers its in-process module. |
| Review races | `apps/api/src/app/features/documents/application/retrieval/feedback.py`; `apps/api/src/app/features/documents/adapters/outbound/postgres/retrieval_feedback_models.py`; `tests/integration/features/documents/test_retrieval_feedback_projection.py` | `tasks.md` 2.2 lists an integration command and claimed outcome, but no dated result or CI log is attached. | Missing a database-backed race result showing one immutable winner and a conflict for the loser. |
| Queue ordering and filtering | `apps/api/src/app/features/documents/application/retrieval/queue.py`; `tests/unit/features/documents/test_retrieval_feedback_queue_query.py` | The 2026-11-28 focused unit run below passed the query module. | Missing the disposable-schema integration result; in-process tests do not establish persisted ordering under real concurrent changes. |
| Content redaction | `apps/api/src/app/features/documents/adapters/inbound/http/dto.py`; `apps/api/src/app/features/documents/adapters/inbound/http/router.py`; `apps/api/src/app/features/documents/application/retrieval/feedback.py`; `tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py` | The 2026-11-28 focused unit run below passed the queue HTTP module; static source review checks allowlisted request/fact fields. | Missing a recorded runtime telemetry check proving query, answer, and evidence content are absent from emitted logs as well as queue responses. |
| Frozen candidate export | `apps/api/src/app/capabilities/ai/evaluation/retrieval_feedback.py`; `tests/unit/capabilities/ai/evaluation/test_retrieval_feedback_refresh.py` | The 2026-11-28 focused unit run below passed the export module. | No generated acceptance artifact/hash is recorded; current source-set immutability, deterministic case IDs, and pending-SME behavior have unit pass evidence only. |
| Manual scripted operator behavior | `docs/runbooks/retrieval-feedback-console.md`; the walkthrough below | The runbook describes the operator procedure. The walkthrough below explicitly says not run; no dated outcome record exists. | Missing a dated walkthrough record with environment/fixture identifiers redacted and outcomes for the operator-visible parts of these clauses. |

The smallest closure package is a dated evidence record linking the exact
existing backend/evaluation run outputs (or CI artifacts) to the current
implementation for the clauses above, plus the scripted walkthrough outcome
record. Do not infer a pass from source presence, a test file, or a checked
task checkbox.

## Same-origin and console source review (task 5.3)

**Reviewed:** 2026-11-28. Source inspection confirms the following current
implementation paths:

- Feedback mutations include `require_retrieval_feedback_console_origin`;
  that dependency requires a parseable exact `Origin` match and a non-empty
  `X-Agent-Console` custom marker while the feedback flag is enabled. The
  browser request helper sends that marker with cookie credentials.
- Queue reads check the live authorization context for `LegalRole.REVIEWER`
  and query with its server-derived tenant ID. Review submission similarly
  receives the live document authorization dependency. Client tenant values
  are not accepted as authority.
- `tenant:changed`, `auth:logout`, `auth:expired`, and `auth:forbidden` handlers
  invalidate pending async work and clear in-memory results, capture keys,
  queue, selection, and decision drafts. Logout/expiry redirects to login.
- Queue and capture status feedback uses programmatic `status`/`alert` roles
  and polite live regions; forms use labels and native keyboard-operable
  controls.
- Queue/review logs carry operation, outcome, item count or signal ID only;
  the inspected event fields do not include query, answer, or evidence text.

This is source evidence, not a live reviewer-role/CSRF attack test, telemetry
sink inspection, or keyboard/assistive browser walkthrough. Those runtime
checks could not be performed because no browser provider was available;
task 5.3 remains open pending that walkthrough and actual telemetry evidence.

## Manual browser walkthrough

The first 2026-11-28 entry below is the original "not run" record and is
superseded by the live T3 Preview walkthrough at the end of this document.

**Status:** not run on 2026-11-28. The CUA browser provider reported that no
browser is available (`getBrowser` and the in-app browser both unavailable), so
there was no browser session in which to perform or observe this walkthrough.
No live provider/client data was used. A local Vite server and a synthetic-only
API fixture proxy were started to prepare the walkthrough, but no browser could
connect; both processes and the temporary proxy script were stopped/removed.

The required operator-visible outcomes therefore remain unverified: capture,
uncertain retry, queue paging/filtering, promotion/rejection, reviewer conflict,
keyboard/assistive navigation, tenant switch, and flag-off behavior. Do not
infer these outcomes from this static source review or from the unit tests below.

Run against an enabled, authenticated environment with two authorized served
search results and the feedback feature enabled:

1. Search for a query and confirm each displayed result has accept/reject
   controls and an open-citation interaction.
2. Accept one result; confirm one signal appears in the tenant queue and the
   browser request contains only `capture_token`, `kind`, and
   `idempotency_key`.
3. Reject a second result and open a citation; confirm each action resolves to
   that result's chunk/document IDs and does not transmit result text.
4. Interrupt a capture response after the server commits; retry and confirm the
   same idempotency key returns the original signal.
5. Alter a token, wait beyond 30 minutes, use it under another user/tenant, and
   revoke access to its document; confirm each capture is rejected.
6. Turn the feature flag off; confirm the route/context controls disappear and
   an already-issued context is refused.

Record environment, date, outcomes, and redacted signal IDs here after the
manual walkthrough. Do not record query, answer, or evidence text.

## Current acceptance execution record

**Date:** 2026-11-28. **Test files changed:** none.

### Backend and evaluation

- Command: `ENVIRONMENT=test DEBUG=false uv run pytest -q tests/unit/features/audit/test_feedback_queue_persistence.py tests/unit/features/documents/test_retrieval_feedback_idempotency.py tests/unit/features/documents/test_retrieval_feedback_queue_query.py tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py tests/unit/capabilities/ai/evaluation/test_retrieval_feedback_refresh.py tests/unit/test_retrieval_feedback_console_flag.py tests/unit/test_console_static_mount.py tests/unit/test_agent_console_flag.py` — **21 passed**, one pre-existing Pydantic deprecation warning.
- Existing integration command covered `test_retrieval_feedback_projection.py` and `test_retrieval_feedback_console.py` in the isolated development schema `rf_test_20261128_b2d5e8`. The projection file's legacy reconciliation and reviewer-race cases passed. The console integration case stopped at an assertion that expected three rows from a request with page size two. No test file was edited. The live API pagination check below verified two rows on each of two pages with four unique IDs and total ordering.
- Migration/backfill was exercised in disposable schema `rf_test_20261128_a1c9e7`, initialized at revision `0035` with two uniquely tagged legacy capture facts and two terminal facts. Migration `0036` produced 2 queue rows and 2 terminal rows; legacy idempotency fields remained null. Reconciliation scanned 4 facts on each pass; the second pass changed zero queue or terminal values. The schema was disposable and is removed after acceptance.
- Frozen-export coverage is included in the 21 passing unit tests. The export projection tests assert promotion-only inputs, stable IDs/digest, unchanged frozen source, and `pending-sme` classification.

### Loopback API and security

- The API ran on loopback with the actual documents router, feedback service, queue query, signed capture-context code, and disposable PostgreSQL schema. Search and authorization providers were deterministic local fixtures for tenants `rf_browser_A` and `rf_browser_B`; no external corpus or real user credentials were used.
- Mutation outcomes: missing Origin, mismatched Origin, and missing `X-Agent-Console` each returned **403**; valid same-origin plus marker returned **200**. Same-key retry returned the original signal ID; changed-kind reuse returned **409**. Reusing tenant A's context under tenant B was refused, tenant B's queue was empty, and tenant B's review of tenant A's signal returned **404**.
- Queue checks returned **2 + 2** items across cursor pages, with four unique signals in `(captured_at, signal_id)` order. Kind filtering returned only matching rows. Queue response fields excluded answer/evidence/content, and the fixture body sentinel was absent.
- Flag-off was checked in a second loopback process: `/console/retrieval-feedback` and `/api/v2/search/feedback/queue` returned **404**; `/console/` remained available.
- Telemetry check initially found the SQLAlchemy INFO bridge emitting bound audit parameters, including query text. `apps/api/src/app/platform/observability/logging.py` now holds `sqlalchemy.engine` and `sqlalchemy.pool` at WARNING while retaining warnings/errors. After restart, the query and result-body sentinels were absent from the server log; queue outcome and item-count telemetry remained present. Targeted Ruff, format, and Ty checks for that file passed.

### Browser status and known test limitations

- A manual browser walkthrough was **not run**. The CUA browser inventory returned no browser provider or tabs. Firefox and Playwright binaries exist locally, but this acceptance request requires manual browser interaction and prohibits substituting automated browser tests; no browser automation was used.
- Keyboard/focus behavior, assistive-state announcements, tenant-switch event handling, and browser-visible uncertain-retry/conflict states remain unverified. Task 5.3 and task 6.3 remain open.
- `test_retrieval_feedback_console_rollback.py` could not serve as rollback evidence because its setup references `router.limit_retrieval_feedback`, an attribute absent from the imported `APIRouter`. The flag-off loopback checks above exercised the actual static and queue routes instead.

### Database cleanup record

- The managed development server refused creation of a custom database name, so acceptance used the documented disposable-schema fallback. Two schemas created by this run (`rf_test_20261128_a1c9e7` and `rf_test_20261128_b2d5e8`) were dropped. A final catalog check found neither schema.
- During the first migration setup attempt, Alembic resolved its version table and unqualified DDL to shared `public` despite the attempted search-path configuration. The starting marker was `0035`; `0036` and the unrelated working-tree `0037` migration briefly advanced it. The migration-created feedback projection tables and `0037` chat-session columns/index/constraint were removed, the six original enum labels were restored, and `public.alembic_version` was returned to `0035`. The immutable `public.audit_logs` table was only read by the migration backfill and was not changed. Final checks found no public feedback projection tables, no `0037` columns, the original enum labels, and marker `0035`.
- The initial database creation attempt failed with the managed service's allowed-database-name restriction before creating a database. No shared search-path setting was changed.

### Reviewer persona and authorization probe (2026-11-29)

- The guarded named-persona flow was extended to support `reviewer` as an
  ordinary platform `user`. Provisioning requires `ENVIRONMENT=development` or
  `test` and `--i-understand-dev-only`; its verification sequence followed the
  runbook (registration, development-only verification-hash seed, production
  `/auth/verify-email`, login). The generated password and cookies remain only
  in the mode-0600 `.testing-credentials.json` registry.
- The grant uses the existing SQL `TenantMembershipRepository` role setter and
  assigns only `LegalRole.REVIEWER` in the persona's personal tenant. It does
  not grant platform admin or corpus-admin authority. The write is idempotent;
  if registry persistence fails after the grant, rollback uses the captured
  membership revision and does not overwrite a concurrent later role change.
- Using `ensure_test_session()` against a separate loopback API on port 5101
  with the console flag enabled produced: reviewer queue **200**, viewer queue
  **403**, and cross-tenant queue **403**. The response bodies were not stored
  in this record. The older port-5000 process had the flag off and returned 404;
  it was left untouched and was not used for the enabled authorization probe.
- The T3 preview opened a separate incognito tab at the console route. The
  static console loaded, its queue request returned **401** without browser
  authentication, and the client navigated to `/login`; that path returned
  **404** from this API. No search capture, reviewer decision, keyboard journey,
  assistive-technology announcement, tenant switch, or flag-off browser journey
  was performed. The tab and port-5101 API process were closed afterward.
- Tasks 5.3 and 6.3 remain open. The earlier source review remains evidence of
  implementation structure only; this live authorization probe does not prove
  content-redacted telemetry at the sink or browser-observed accessibility and
  tenant-memory behavior. This probe record is superseded by the later manual
  walkthrough below; the persona provisioning and live 403/200 outcomes remain
  current.

### Manual browser acceptance (2026-11-29)

- Ran the enabled console on a separate loopback API at port 5101 using the
  development/test-only reviewer persona and exact synthetic fixtures. Search
  returned two served results scoped to the reviewer's personal tenant. The
  capture action was exercised by keyboard focus and Enter. A synthetic lost
  response after server commit showed the retry state; retry succeeded and the
  persisted capture reused the same idempotency key. Both served-result kinds
  were captured and appeared in the reviewer queue.
- Added 49 deterministic pending queue rows tied only to those two synthetic
  document/chunk IDs. The queue rendered 50 items on its first page and one on
  the next; keyboard Enter on “Load next page” loaded the second page. Filtering
  to Accepted returned the accepted capture. Filtering to Rejected returned
  rejected captures. A promotion through the typed form removed the pending
  accepted signal; a rejection through the typed form removed the pending
  rejected signal. The database subsequently showed both browser-captured
  signals as reviewed.
- A separate conflicting review request returned **409
  `DOCUMENT_CONFLICT`**. The first terminal rejection remained stored. A
  conflicting promotion was also submitted from the open console form and the
  queue refreshed, but no persistent visible conflict message was observed
  after refresh. Record the API first-writer result as observed and leave the
  operator-visible conflict message clause open.
- Keyboard behavior observed: Tab reached the result feedback control; Enter
  submitted feedback; Enter advanced queue paging. Snapshot accessibility
  output exposed labelled search/filter fields, labelled review inputs, named
  buttons, and status text. No connected screen reader was available, so this
  record does not claim screen-reader announcement evidence.
- Dispatching the console's `tenant:changed` event cleared the displayed
  served results, search input, and current queue rows before the queue reload.
  This confirms the registered context-change handler's in-memory clearing;
  there is no tenant picker on this console page, so a full account/tenant
  selector journey was not observed. The live authorization probes separately
  retained reviewer queue **200**, viewer queue **403**, and cross-tenant queue
  **403**.
- On the existing flag-off loopback API at port 5000, the browser opened
  `/console/retrieval-feedback` and received **404** (`Console asset not found`).
  The listener was not restarted or modified.
- Checked the captured enabled-server log buffer for the synthetic query and
  result-body sentinel strings; both were absent. This is runtime evidence for
  those server log events only, not a claim about every external telemetry
  sink. Same-origin rejection of missing/mismatched Origin or a missing custom
  marker remains supported by existing source and loopback evidence, but was
  not repeated through browser mutation attempts in this walkthrough.
- Cleanup removed the exact acceptance rows: 4 terminal reviews, 51 queue
  entries, 55 retrieval-feedback audit rows, 2 chunks, and 2 documents; a
  follow-up query found zero rows for each fixture ID set. The private
  mode-0600 fixture manifest was deleted. The reviewer identity and minimum
  reviewer grant remain in `.testing-credentials.json` for repeatable runs.
  No graph, Redis, or object-store fixtures were created. The helper/API
  processes and all three walkthrough tabs were closed.
- Tasks 5.3 and 6.3 remain open: no screen-reader evidence, real tenant-picker
  switch, or persistent UI-visible first-writer conflict notice was observed.
  The live browser and authorization evidence above supersedes the earlier
  “not run” status, but does not satisfy every clause.

### Conflict alert implementation follow-up (2026-11-29)

- The 409 review path now stores conflict state independently from the queue's
  transient error/status message. It renders a content-free `role="alert"`
  with assertive live semantics, moves keyboard focus to the alert, and offers
  explicit dismissal. The alert remains through queue reconciliation and clears
  on authorized-context reset or a subsequently successful decision.
- Console checks after this change: `bun run check`, `bun run lint`,
  `bun run format:check`, and `bun run build` passed. These are source/build
  checks only; browser-visible focus, persistence, and announcement behavior
  have not been observed, so tasks 5.3 and 6.3 remain open.

### Content-redacted telemetry sink checks (2026-11-29)

- Added a reducer-level console test for conflict persistence across queue
  refresh and clearing only on dismissal, successful decision, or identity
  change. Added a focused API telemetry test that submits unique query/answer/
  evidence sentinels in reviewer free text and captures the actual Loguru
  review event; the output includes the signal ID and operation/outcome fields
  and excludes every sentinel.
- In the active development settings snapshot, `OTEL_ENABLED` is false and no
  Sentry DSN is configured. The retrieval-feedback code adds no metrics or
  trace attributes; therefore the currently configured runtime has no metrics,
  span, OTEL-log exporter, or error-reporting sink to receive these payloads.
  No paid or production telemetry endpoint was contacted. This is not runtime
  evidence for environments that enable OTEL exporters.
- The immutable retrieval-feedback capture audit fact intentionally contains
  the captured query (and served identifiers) because the reviewer queue
  projects those values from that business record. That domain audit payload
  is durable application data, not a telemetry sink; asserting that it omits
  query markers would contradict the current capture/review contract. A future
  requirement to redact durable audit facts needs a separate storage design
  that preserves reviewer access to the captured query.
- The shared membership-authoritative selector is now mounted above the
  retrieval-feedback route, and the route consumes the shared tenant identity
  context. Its real authorized membership switch remains unobserved because
  the T3 preview is still unavailable.
- A further exception-path review found that SQLAlchemy exception strings and
  attached tracebacks could include bound query values when immutable audit
  persistence failed. The audit Postgres adapter now logs only operation,
  entity type, and exception class (without attaching the exception); returned
  infrastructure details use the exception class too. Retrieval queue/review
  SQL failures follow the same rule. A regression test injects a unique
  database-parameter sentinel and asserts it is absent from the actual
  Loguru event and failure details while `error_type=IntegrityError` remains.
- The active HTTP telemetry path was checked as well: request logs contain the
  URL, method, and response status, while retrieval search content is sent in
  the POST body; queue GET parameters are bounded filters/cursors. The custom
  ASGI span name is derived from the normalized route path. In the current
  development settings OTEL is disabled, so no metric, trace, or OTEL-log
  exporter receives events. Sentry/error reporting is unconfigured. No feedback
  metric instruments carry content-bearing attributes.
- Tests/checks: `bun test src/reviewConflict.test.ts` (2 passed),
  `ENVIRONMENT=test DEBUG=false uv run pytest
  tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py -q`
  and `tests/unit/features/audit/test_repository_rollback_regression.py -q`
  (8 passed), console build, scoped Ruff, Ty, and `git diff --check` passed.
  Console typecheck/lint are currently blocked by a syntax error at line 39 in
  the concurrent `TenantSelector.test.tsx`; that file was not modified here.
  Browser accessibility and actual screen-reader evidence remain open with
  the browser walkthrough. The configured OTEL exporters are inactive in this
  development snapshot; enabled-exporter runtime evidence remains uncollected.

## Manual browser walkthrough — T3 Preview (2026-11-29 UTC)

**Environment.** An enabled API ran on loopback port 5101 with the real
lifespan, cookie authentication, live SQL tenant membership, real feedback
capture/review/queue and audit projection. Only the structured served-result
source was replaced by a deterministic local fixture; two served results named
`rf_browser_result_one` and `rf_browser_result_two` were issued from synthetic
document/chunk IDs in the reviewer's tenants. A second, unchanged API ran on
port 5102 with the flag off. Vite dev servers on 5174 (enabled) and 5175
(flag-off) proxied to those APIs. T3 Preview opened a dedicated agent-owned tab
with `reuseExistingTab=false`. The reviewer identity was obtained only through
`ensure_test_session("reviewer")`; the private `/__acceptance/session` bridge set
a single HttpOnly/Secure/SameSite=Lax `access_token` cookie in the browser. No
credential value is recorded here. The query and result-body strings below are
synthetic sentinels, not captured answer or evidence text.

**Capture, uncertain retry, and citation (keyboard).** The Workspace combobox
was focused with the keyboard and ArrowDown/Enter selected the personal
membership; the queue then loaded 49 pending signals. The search input was
typed into and submitted with Enter, returning two results with Accept, Reject,
and “Open cited result” controls. Accept on the first result was activated with
Enter and reported “Feedback recorded.” For the second result a one-shot
in-page fetch wrapper called the real mutation and then discarded its response,
simulating a lost answer after server commit; the UI showed “The response is
uncertain. Retry safely with the same action key.” and a “Retry rejected”
button. After restoring normal fetch, Enter on that retry reported “Feedback
recorded.” The citation summary was activated with Enter and reported one
`citation_clicked` signal. Server-side queue counts afterward were
`accepted=26`, `rejected=25`, `citation_clicked=1` (49 seeded plus three browser
captures). The retried signal has exactly one capture audit fact and one queue
row carrying an idempotency key and request fingerprint, confirming that the
retry reused the action key instead of appending a second signal.

**Paging and filters (keyboard).** After Refresh queue via Enter, the first
page rendered 50 of 52 pending items with “Load next page”; Enter loaded two
more, for 52 rendered items and 52 unique signal IDs with no further page
control. ArrowDown on Signal kind plus Enter on Apply filters rendered 26 items
all labelled `accepted`; ArrowUp plus Apply rendered 25 items all labelled
`rejected`.

**Typed decisions and first-writer conflict.** A pending rejected signal was
opened with Enter, its reason typed, and Enter on Confirm produced an immutable
receipt (`reject · rejected`) and removed the item from pending. A pending
accepted signal was opened the same way; Decision changed to promote by
ArrowDown, expected chunk/document IDs, reviewer notes, and reason were typed,
and Enter on Confirm produced `promote · promoted` and removed the item from
pending. For a third signal, a competing reviewer decision was submitted
through the authenticated API first (200). Enter on the already-open console
Confirm then returned **409 `DOCUMENT_CONFLICT`**; the stored first decision was
unchanged. The conflict alert was programmatically exposed as
`role="alert"`, `aria-live="assertive"`, `aria-atomic="true"`, `tabIndex=-1`, and
**received keyboard focus** on an `activeElement` check. It survived a full
Refresh queue cycle and was dismissed with Enter on “Dismiss conflict message”.
A separate mutation sent with a mismatched `Origin` returned **403**, consistent
with the same-origin marker requirement.

**Real membership tenant switching and memory clearing.** With two real SQL
memberships listed by the shared selector, ArrowDown/Enter switched from the
personal workspace to the synthetic team workspace while two served results, a
non-empty search box, 49 queue rows, and an open decision draft were present.
After the switch: workspace status named the new tenant, served results 2→0,
search text 46→0 characters, draft closed, and queue 49→0 with “No signals match
the selected filters.” ArrowUp/Enter switched back and the personal queue
reloaded to 49 rows. This exercises the real membership selector rather than a
synthetic `tenant:changed` dispatch.

**Flag off.** On port 5102 with `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=false`,
`GET /console/retrieval-feedback` and the authenticated queue request each
returned **404**, while the existing capture route remained present (it
answered a deliberately invalid token with 422 and required no console CSRF
marker). In the browser on port 5175 the console shell loaded from Vite, but
after workspace selection the queue alert read “Retrieval feedback review is
disabled on this server.”, the disabled notice appeared, and the queue was
empty. `/console/` was 404 in this environment because `AGENT_CONSOLE_ENABLED`
is false there; that gate is independent of the retrieval flag.

**Telemetry boundary.** After the full journey, the enabled server log buffer
was searched for four unique sentinels (the query text, the served result body,
the competing reviewer reason, and the promotion reason). Each appeared **0**
times, while 63 `retrieval_feedback` operation log records remained present.
This is runtime evidence for the emitted Loguru events; the active development
settings have OTEL disabled and no configured error-reporting DSN, so no
external exporter was exercised. The durable capture audit fact intentionally
still contains the captured query because the reviewer queue projects that
authorized business field; it is not a telemetry sink.

**Accessibility claim boundary.** The accessibility tree exposed labelled
Workspace/Status/Signal-kind/captured-date controls, labelled decision inputs,
named buttons, `role="status"` queue feedback, and the `role="alert"` conflict
state; keyboard Tab/Arrow/Enter operation was observed for every decision step.
This verifies programmatic exposure and keyboard operability. It is **not** a
screen-reader announcement result.

**Screen-reader observation boundary.** No live screen-reader announcement was
observed: Orca 50.3 is installed but no screen reader was running,
`AT_SPI_BUS_ADDRESS` was unset, and the T3 Preview browser is a remote tab with
no local AT-SPI bridge. This is an evidence boundary, not an unmet acceptance
clause. Task 5.3 asks for a keyboard/accessibility walkthrough, task 6.3 asks
for keyboard use, and the scenario's explicit outcome is that controls work by
keyboard and pending, success, conflict, and error states are programmatically
exposed. The walkthrough records keyboard operation and those states in the
accessibility tree. The artifacts do not require a live spoken announcement.

**Session-expiry note.** One intermediate tenant switch produced a 401 and a
redirect to `/login`; the API logged `Token has expired`. This was an expired
test access token, not an authorization defect. The secure bridge refreshed the
reviewer session and both tenant-switch directions then succeeded as recorded
above.

**Cleanup.** Exact fixture IDs were removed: 52 retrieval-feedback audit facts
(49 seeded plus 3 browser captures), 52 signal IDs from queue and terminal
projections (including 3 immutable decisions), 6 documents, 6 chunks, and the
synthetic team tenant plus its reviewer membership. A follow-up query returned
zero rows for every ID set. The private mode-0600 manifest was deleted. Both
API processes, both Vite processes, the temporary Vite configs, and the agent's
Preview tab were closed. The reviewer persona and its minimum reviewer grant
remain in `.testing-credentials.json` for repeatable runs. No graph, Redis, or
object-store fixtures were created. No automated browser or component test was
added.

## Earlier focused backend/evaluation evidence (2026-11-28; superseded below)

Ran the existing focused unit modules (no test files were changed):

```text
uv run pytest \
  tests/unit/features/documents/test_retrieval_feedback_queue_query.py \
  tests/unit/features/documents/test_retrieval_feedback_idempotency.py \
  tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py \
  tests/unit/capabilities/ai/evaluation/test_retrieval_feedback_refresh.py \
  tests/unit/test_retrieval_feedback_console_flag.py \
  tests/unit/test_console_static_mount.py -q
19 passed, 1 warning in 30.71s
```

This is direct pass evidence for the in-process queue/cursor, capture retry,
queue HTTP DTO/authorization, frozen evaluation projection, feature-flag, and
static-mount behaviors covered by those modules. It is not database-backed
evidence for legacy backfill/reconciliation or concurrent first-writer-wins.

At the time of this earlier record, the focused PostgreSQL acceptance tests had
not been run and no schema had been created. That statement is superseded by
the current acceptance execution and cleanup record above, which documents the
later disposable-schema run and the restored public migration state.
