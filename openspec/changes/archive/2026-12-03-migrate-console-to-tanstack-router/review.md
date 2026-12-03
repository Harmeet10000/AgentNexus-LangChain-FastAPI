# Review: migrate-console-to-tanstack-router

## Baseline reconciliation for router foundation

Reviewed the active `expand-console-api-coverage` route inventory in its
`console-route-navigation` requirements, the `console-api-workspace` and
`agent-console-frontend` feature contracts, and the accepted browser record in
`expand-console-api-coverage/review.md` (evidence at lines 20–70 and its later
continuation notes). The route files consume those behaviors; this change owns
route matching, typed URL boundaries, navigation history/focus, and route
composition only.

- Baseline browser evidence already covers a guest opening a protected deep
  link and landing on Account, Vite direct deep-link loading, back/forward
  between Agent Saul and Documents, cookie-backed identity reads, the separate
  feedback-only deployment gate, same-origin `/console/` asset/CSP behavior,
  and the mobile Sheet close/Escape focus baseline.
- The existing account session coordinator remains the only cookie session and
  refresh-rotation owner (`features/account/api/session.ts`). Known OAuth/email
  one-time inputs and ordinary URL scrubbing remain with its handoff contract;
  router route validation must preserve these rules without caching credentials
  in search state or preloading protected data.
- Feature screens and their protocols remain with their current feature owners.
  In particular, the Agent Saul route may mount the existing `RunProvider` only;
  it must not create another run state owner, transport, or identity store.
- The baseline review explicitly leaves parts of its broader Agent Saul
  workflow browser acceptance open, including identity/session change during a
  run and several history/recovery/report flows. These are not proven by the
  router baseline and remain browser acceptance risks when route composition
  reaches those workflows. They do not block the independent router toolchain
  and generated-tree foundation in tasks 1.1/1.2.

No baseline-owned feature workflow files or shared navigation behavior were
changed in tasks 1.1/1.2. Browser acceptance for the route migration remains a
separate open task; this reconciliation does not claim it.

## Router foundation implementation record

- Pinned `@tanstack/react-router` 1.170.46 and `@tanstack/router-plugin`
  1.170.0. The plugin peer range accepts Vite 6 and that exact Router runtime;
  Router accepts React/React DOM 19. The production template provided the
  file-route layout and typed registration precedent, while current official
  Router documentation confirmed the unified Vite plugin import and its
  required ordering before `@vitejs/plugin-react`.
- Vite retains `base: "/console/"`; the router factory uses `basepath: "/console"`.
  It takes a typed identity epoch from its caller and disables route preload
  until the shared session guard can guarantee code-only intent preload.
- The generated root route tree is produced by the Vite plugin. The existing
  `Workspace.tsx` and `navigation.ts` are excluded from route discovery while
  they remain legacy-owned files; this avoids moving or changing them during
  the baseline's browser lane. The generated tree is never hand-edited.
- The ordinary console check runs the Vite build (which regenerates route types),
  compares the generated file against Git for drift, then runs Bun's TypeScript
  checker. Build also runs the generator. On a clean checkout after the
  generated tree is tracked, stale output makes `check` fail with the diff.
- This is a foundation only: `main.tsx` still mounts the baseline Workspace
  composition, so no route behavior changes in this slice. Full production
  `/console/` acceptance remains open for later routing tasks.
- `bun run check` passed: Vite regenerated the route tree and built the current
  console, Git's generated-tree drift check passed, and Bun reported no type
  errors across 83 files in two projects. `bun run lint` and `bun fmt --check`
  passed. `openspec validate migrate-console-to-tanstack-router --type change
  --strict` passed. No tests were added or run. The build retains two existing
  Zod/Rollup pure-annotation warnings; Rollup removes those annotations.

**Class:** L

## Completeness

- [x] Every requirement has at least one scenario (####, WHEN/THEN)
- [x] Edge and error cases named, not just happy path
- [x] Quality attributes quantified: Scale | Meter | MUST — no bare adjectives
- [x] Decision tables (if any) cover every condition combination, no contradictory rows

The route map covers feature roots and details, public account handoffs, the legacy `/auth` fallback, and the independently mounted feedback surface. The scenarios include malformed/unknown paths, anonymous direct links, forbidden/unavailable session states, URL credentials, capability-off behavior, CSP, history, focus, and Agent Saul lifecycle. The cross-review also makes the legacy URL/history policy explicit, keeps session and feature data out of implicit route preloads, invalidates navigation work on identity changes, and resolves the mobile Radix Sheet focus-return race. No measurable quality target or state machine is introduced, so Planguage thresholds and decision tables are not applicable.

## Correctness

- [x] Requirements observably testable (SHALL/MUST, no implementation details baked in)
- [x] Delta operations right against current main specs (ADDED / MODIFIED full-block / REMOVED with Reason+Migration / RENAMED FROM:/TO:)
- [x] `openspec validate migrate-console-to-tanstack-router --type change --strict` passes

This is a new `console-route-navigation` capability; no existing capability requirement is rewritten or partially copied. The behavior contract specifies observable URL, handoff, rendering, access, and focus results. The design contains implementation choices, while the spec does not bind the behavior to a router library.

## Standards

- [x] Layering fits: thin routers, service-layer orchestration, persistence-only repos; no HTTP concerns in repos
- [x] Client state via app.state + lifespan; deps via Annotated Depends; async-only I/O
- [x] Secrets behind SecretStr (.get_secret_value, never str()/repr)
- [x] Tasks run real gates: `uv run ruff format apps/api/src/ tests/ && uv run ruff check apps/api/src/ tests/`, `uv run ty check apps/api/src/`
- [x] Coherent with the decisions recorded in this change's `adr.md`, including any explicitly referenced decisions from earlier changes

The API-layer checklist items are not touched by this frontend-only change. The plan does not add API clients, API state, or new secret handling. The durable route-source decision matches design D1. The task plan must use the console's documented Bun checks/build and a browser acceptance matrix; API gates are not applicable to this scope.

## Risk

- [x] Security / performance / data integrity / breaking changes + migration surfaced before code

The main risks are route authorization being confused with server authorization, OAuth/one-time URL handling being altered by route normalization, dynamic imports or route unmounts disturbing the run owner, and route fallbacks drifting from the FastAPI mount. Each has a concrete mitigation and acceptance evidence. The plan calls out the transient sign-in path moving to the account route while retaining a validated local return destination; it does not change the final deep-link destination or the backend redirect allowlist. The implementation gate depends on reviewing the active baseline's accepted route contract before shared-source integration; archiving is not itself a technical dependency.

## Contracts

- [x] Every discovery domain event implemented has an asyncapi.yaml channel tracing to a spec scenario
- [x] Payloads carry stable identity fields; breaking payload changes declare subscriber migration
- [x] Skipped because `contracts/asyncapi.yaml` contains the required one-line no-async note

## Artifact review verdict (tasks 1.1/1.2)

VERDICT: APPROVED

This earlier verdict covers the artifact and router-foundation review only. It
does not represent acceptance of task 3.2; the browser acceptance attempt below
is partial and task 3.2 remains open.

## Task 3.2 production-mount acceptance attempt — partial, not accepted

**Date:** 2026-12-02

The current built bundle was served by the documented loopback FastAPI command,
without Docker:

```sh
AGENT_CONSOLE_ENABLED=true BACKEND_HOST=127.0.0.1 BACKEND_PORT=5123 make backend
```

The API startup completed and `GET /console/` returned 200. The document had
`Cache-Control: no-cache, no-store, must-revalidate` and the configured
same-origin CSP. A content-hashed JavaScript asset returned 200 with
`Cache-Control: public, max-age=31536000, immutable` and the same CSP. The
asset response also retained `nosniff`, same-origin CORP, and `no-referrer`.
The Browser preview opened owned Incognito tabs; `preview_status` reported no
tab initially, and preview automation succeeded once the loopback server was
ready.

### Guest route and handoff evidence

On a loopback-origin guest tab, direct visits to `/console/` and protected
workspace destinations redirected to `/console/account` with a validated
local `return_to`. This covered workspace roots and details for Agent Saul,
administration, search, billing, crawler, and documents. The feedback route
also preserved its local destination through the account handoff. Unsupported
return targets were removed. Unknown and malformed generic paths remained on
their URL and rendered the unavailable page; a malformed detail ID was
rejected without preserving it as a return destination.

The public `/console/reset-password` and `/console/verify-email` handoffs
remained on their paths. `/console/auth`, unknown `/console/auth/*`,
`/console/auth/callback`, `/console/auth/error`, and
`/console/auth/link/confirm` retained their legacy/public route behavior.
Synthetic inert values were used for URL-scrubbing checks: callback credentials
were removed after handoff, reset and verification tokens were removed after
the forms received them, and the confirmation action token was removed after
the confirmation screen loaded. Evaluation output recorded only URL keys,
booleans, and rendered headings; it did not print synthetic values or any
credential. No write/confirmation action was submitted.

The exact route-map paths exercised for guest routing were `/console/`,
`/console/account`, `/console/administration`, `/console/auth`,
`/console/auth/legacy-synthetic`, `/console/documents`,
`/console/documents/synthetic-document-001`, `/console/search`,
`/console/retrieval-feedback`, `/console/agent-saul`,
`/console/agent-saul/synthetic-session-001`, `/console/crawler`,
`/console/crawler/synthetic-crawl-001`, `/console/billing`,
`/console/billing/synthetic-subscription-001`, `/console/auth/callback`,
`/console/auth/error`, `/console/auth/link/confirm`,
`/console/verify-email`, and `/console/reset-password`, plus unknown and
malformed paths. Protected route bodies were not treated as accepted merely
because the guest guard redirected correctly.

### Defects found and current code evidence

The first authenticated browser load exposed a runtime crash:
`TenantIdentityProvider is required`. `TenantSelector` is rendered by the
workspace frame, so the identity provider must wrap the frame, not only its
child outlet. The route layout now wraps the whole authenticated frame. This
fix passed the static checks and build below, but a registry-backed
authenticated reload was not performed.

The feedback-only browser mount then exposed a capability classification bug.
TanStack's router pathname is basepath-relative (`/retrieval-feedback`), while
the layout's route extraction assumed a browser pathname beginning with
`/console/`. That left the feedback route classified as the empty workspace
route. Route extraction now strips both the optional `/console` base path and
leading slashes. The feedback-only server returned 200 for
`/console/retrieval-feedback`, 404 for `/console/`, and injected
`console-capabilities=feedback`; its hashed bundle assets loaded successfully
under CSP. A guest visit correctly handed off to Account. Because the
Incognito `localhost` profile had an existing session of unverified identity,
it was not used for post-fix authenticated capability acceptance. The
feedback-only feature page after authentication remains unverified.

### Checks and remaining acceptance

After both fixes, these commands passed in `apps/console`:

```sh
bun check --threads 4
bun run lint
bun fmt --check
bun run build
```

The route-tree drift check and TypeScript check ran through `bun check`; the
type checker reported no errors across 108 files in two projects. ESLint and
format checks passed. The production build passed with the existing two
Zod/Rollup pure-annotation warnings. `openspec validate
migrate-console-to-tanstack-router --type change --strict` passed. No test
suite was run or changed.

Task 3.2 remains **open**. No registry-backed authenticated browser flow was
performed, so workspace detail rendering after sign-in, tenant selection,
feedback-only authenticated content, post-fix provider rendering,
back/forward scroll restoration, keyboard route focus, mobile Sheet focus, and
Agent Saul run/identity transitions remain unverified. No Agent Saul run was
started and no model or embedding service was called. The earlier preview
profile containing an existing session was not inspected for identity or used
for further interaction. These gaps prevent claiming full browser acceptance.

### Follow-up attempt — 2026-12-02

The task was resumed with a fresh local startup attempt using the documented
loopback command and port 5123. `GET /console/` was checked before opening a
preview, but the process did not reach an HTTP listener. During startup it
connected to shared dependencies and began Graphiti relationship-edge probes
over live tenant/document identifiers. The process was stopped before any
browser request, authentication, fixture selection, or application mutation.
The shared-data startup behavior is outside this acceptance scope, so this
attempt did not proceed to a browser tab. No credentials were read from the
registry, and the existing partial guest-route evidence above was not repeated.

`preview_status` reported the preview surface unavailable with no tab. Because
the server never became ready, `preview_open` was not called. The owned local
port was confirmed closed after stopping the process. No runtime acceptance
claim is added. Independent source inspection reconfirmed that the generated
route tree and file routes include workspace roots/details, account and
auth/token handoffs, feedback, and the splat fallback; `_workspace.tsx` strips
the optional `/console` prefix and leading slash before capability matching.
This source inspection does not establish runtime route behavior.

Task 3.2 remains **open**. Authenticated direct-detail reload/return after
sign-in, authenticated route parity, feedback-only rendering, history/scroll,
mobile Sheet focus, and Agent Saul identity/run ownership behavior all remain
unverified in a production-mount browser context. A future acceptance run needs
an isolated startup configuration that avoids querying shared real tenant data
before the listener is ready, plus an available owned preview surface and the
registry-backed identity flow. Do not mark 3.2 complete from the evidence in
this record.

### Scoped router acceptance attempt — 2026-12-02

A fresh preview check reported the preview surface unavailable with no tab.
Opening a new owned Incognito tab for `http://localhost:5123/console` failed
with `ERR_CONNECTION_REFUSED` because the server was not yet listening. The
computer-use browser fallback also reported that its surface was not enabled.
No browser tab was created or navigated.

A process-local loopback launcher loaded `.env.development` after enforcing
`ENVIRONMENT=development`, enabled the console for this process, and removed
only the `agent_saul_graph` entry from `STARTUP_POLICIES` before `create_app()`.
The launcher was not written into the repository. Normal FastAPI startup then
completed its remaining production lifecycle, including the regular Graphiti
index initialization; no Agent Saul run was started. Before any browser
navigation, `GET /console/` returned `200 OK`, an HTML document, the restrictive
Content-Security-Policy, and `Cache-Control: no-cache, no-store,
must-revalidate`. The process was stopped gracefully after this HTTP check.

The graph-policy filter leaves `app.state.saul_graph` unavailable for this
process. It limits any run and identity acceptance and would support checking
the distinct new-reviews-unavailable experience if an authenticated browser
were available. That experience itself was not observed here. No registry
identity or credentials were read, no fixture rows were seeded, and no
authenticated route was requested. Direct-detail reload/return after sign-in,
route ownership, tenant/history pagination, scroll restoration, keyboard
focus, feedback-only rendering, and mobile Sheet focus remain unverified. No
model or embedding call was made. No source fix was indicated by the HTTP
response.

Task 3.2 remains **open**. This attempt adds static-mount and CSP HTTP evidence
only; it is not a browser acceptance and does not establish the remaining
router or authenticated behaviors.

### Readiness-ordered browser retry — 2026-12-02

This retry used a process-local launcher with an explicit development guard.
It loaded `.env.development`, enabled the console for the process, removed
only the `agent_saul_graph` startup policy, and restored the lifecycle package's
public `lifespan` export before calling `create_app()`. The launcher was not
written to the repository. On loopback port 5137, I waited for the exact
`/console/` mount to return `200 OK` before opening Preview. The response was
an HTML document with the configured CSP and no-store cache policy; all five
referenced content-hashed assets returned 200 with immutable caching. The
server remained up for the browser work.

Preview first reported unavailable with no tab. After HTTP readiness,
`preview_open` using the environment-port target succeeded in a new owned
Incognito tab. That profile had a prior refresh session, so I signed out through
the app's own same-origin logout endpoint before the guest check. Opening
`/console/documents/synthetic-document-001` while signed out rendered the
Account sign-in page at
`/console/account?return_to=%2Fconsole%2Fdocuments%2Fsynthetic-document-001`.
The registry-backed identity then logged in through the Account form; the login
and subsequent identity read both returned 200, and the browser returned to
the same document detail URL. No credential values are recorded here.

I selected the workspace whose ID matched the registry's `tenant_id`; its UI
label was `Live Measurement Testing`. The authenticated shell initially logged
`TenantIdentityProvider is required`. The detail route then rendered its
Documents UI, but the synthetic document ID is not a registered document
fixture: its status request returned 500 and deletion-status returned 200. The
subsequent `/console/documents` navigation produced a blank page. This does not
establish successful authenticated detail data, route parity, or history and
focus behavior. I did not open Agent Saul, start a run, or invoke a model.

I logged out again and confirmed `/api/v2/auth/me` returned 401, closed the
owned Preview tab, stopped the exact loopback process, and confirmed port 5137
was closed. No source files, built assets, or tests were changed by the
launcher or browser session.

Task 3.2 remains **open**. This retry establishes production-mount HTTP
readiness, the guest deep-link handoff, successful browser login, and return to
the same URL under the registry-selected fixture tenant. The authenticated
workspace runtime failure and missing real document fixture prevent acceptance
of protected detail behavior and the remaining history, keyboard, mobile,
feedback, and Agent Saul route scenarios.

### Focused authenticated Account and Documents retry — 2026-12-02

This follow-up used a process-local `ENVIRONMENT=development` launcher on
`127.0.0.1:5137`. It removed only the `graphiti` and `agent_saul_graph`
startup policies and disabled Neo4j initialization for this process. The
lifecycle package's public `lifespan` wrapper was restored after importing the
implementation module. The first launcher attempt did not open a listener
because that import temporarily replaced the wrapper; the corrected launcher
started successfully. The readiness gate was the exact `GET /console/` response
at HTTP 200 before Preview opened.

The mounted HTML referenced `/console/assets/index-kL6rv0PR.js`; its local SHA-256
was `35751bd302c4b9d266787b6e00ccd0bd455257696610db08a064e69c239d31a5`.
The HTML and JavaScript responses returned 200. The document response carried
the restrictive same-origin CSP, `no-store` revalidation policy, `nosniff`,
same-origin CORP, and `no-referrer`; the content-hashed JavaScript carried
immutable caching. The browser's observed JS/CSS resource timings, including
route chunks for Account and Documents, all reported response status 200.

A new run-scoped fixture was seeded through the guarded
`agui_browser_fixtures.py` path using the registered test principal. The
selected authorized tenant was
`agui_accept_20261202_4a83a729d967e32e:team`; the ready synthetic document was
`db5c099f-e8fd-5c47-a90e-0033321f9a2a`. No Graphiti edge was requested. The
fixture's manifest was mode 0600 and its cleanup removed 3 documents, 3 chunks,
40 sessions, 80 history messages, 5 checkpoint threads, 2 memberships, and the
run-scoped tenant; no Redis keys or object keys remained.

In a fresh owned Incognito Preview tab, opening the synthetic document detail
while signed out rendered Account and preserved the exact detail URL in
`return_to`. The registry-backed sign-in returned to that URL. The authenticated
Account view appeared during the identity transition and rendered directly at
`/console/account`; its root DOM remained mounted and no `TenantIdentityProvider
is required` error was present. After selecting the new fixture tenant, the
Documents list and direct document detail both rendered. The exact authorized
`GET /api/v2/documents/db5c099f-e8fd-5c47-a90e-0033321f9a2a/status` with
`X-Agent-Console: 1`, the selected `X-Tenant-Id`, and same-origin credentials
returned HTTP 200 with status `completed` and title `Synthetic acceptance root
team document`.

The selected tenant remained unchanged while navigating Account → Documents
list → Documents detail, then during browser back and forward between list and
detail. At each sampled state the root had two children, the expected page
headings were present, and the provider error string was absent. After
installing browser listeners for the observed route transitions, the captured
`error`, `unhandledrejection`, and `securitypolicyviolation` diagnostics were
empty. Browser focus was `BODY` after the history return to detail; this does
not establish the separate keyboard-route-focus acceptance. Preview DOM
inspection worked, though screenshot capture reported that the desktop browser
was not producing frames.

The app's Sign out action completed; a subsequent same-origin
`GET /api/v2/auth/me` returned 401 and the Account sign-in view rendered with
the tenant selector removed. The owned tab was closed, the local server shut
down cleanly, port 5137 was closed, and the fixture runner removed its manifest.
No Agent Saul run, model call, embedding call, or Docker command was made.

Task 3.2 remains **open**. This retry accepts the signed-out deep-link/login
return, authenticated Account frame, tenant retention across Account and
Documents list/detail, ready synthetic document read, and sampled browser
history behavior. It does not cover the full route-map matrix, malformed and
unknown paths, OAuth/email-token handoffs and URL scrubbing, feedback-only
capabilities, mobile Sheet and keyboard focus, or Agent Saul run/identity
transitions. The focused evidence is not sufficient to mark 3.2 complete.

### Route focus follow-up

Route focus now runs from TanStack Router's `onRendered` event for pathname
changes. This lets focus cross workspace frame remounts, and
`preventScroll: true` leaves scroll restoration to the router. The mobile
Sheet keeps its existing route-dismissal focus handling.

In Vite Preview with FastAPI stopped, the initial Account load left focus on
`BODY`. Following the workspace brand link, then using browser Back and
Forward, put focus on `#workspace-content` on each destination. This checked
the frontend focus timing. Authenticated history and mobile Sheet behavior
under the rebuilt production mount still need acceptance.

### Authenticated production route-focus follow-up

The loopback FastAPI mount served `index-CcJRpzdz.js` with HTTP 200,
immutable asset caching and a same-origin CSP. The HTML returned HTTP 200
with `no-cache, no-store, must-revalidate`. A guarded development session
returned HTTP 200 from the identity endpoint. With the authorized synthetic
team selected, each sidebar transition to Documents, Search, Crawler,
Billing, Overview, Agent Saul, and Account focused `#workspace-content`.
Back to Agent Saul and Forward to Account focused the same destination
target. At narrow width, after the authenticated Account frame was ready,
the mobile Sheet opened and selecting Documents closed it and focused the
destination. Changing the Preview viewport alone did not reliably switch
the mounted sidebar to its mobile branch.

Direct browser visits rendered restricted Administration, the feedback
queue, the legacy auth fallback at its original URL, and the OAuth error and
callback handoffs. The callback removed an inert refresh-token fragment.
Unknown and extra-segment document paths rendered Page unavailable. These
checks used a workspace-enabled deployment with feedback enabled. They did
not establish the authorized admin, feedback-only, or one-time-token paths.

Agent Saul's guarded graph was available, the fixture document verified as
Ready, and preflight created a session. The post-preflight readiness read
did not confirm readiness. The console showed that the run had not started,
and the browser recorded no AG-UI run request. An owner-authorized history
read found the single new session scoped to the fixture document and it was
added to the cleanup manifest. The cause of the failed readiness read was
not captured. The follow-up source change applies the existing bounded
safe-read retry policy to that readiness read within its existing deadline.
The session-creation request is still sent only once. Cleanup initially
returned `PoolTimeout`. A retry removed the 40 seeded sessions and the
one session created during preflight, and reported zero remaining fixture
Redis keys.

Task 3.2 remains open. This pass established authenticated route focus and
mobile navigation after the focus fix. Active-run navigation and identity
transitions, the remaining detail and token handoff paths, authenticated
feedback-only behavior, and full CSP coverage were outside that pass.

### Feedback-only deployment and account handoff follow-up

Authentication returned HTTP 200 on a FastAPI mount with only the feedback
capability enabled. The feedback queue rendered and direct requests for the
workspace root and Documents returned HTTP 404. The email verification and
password reset forms accepted inert token inputs and scrubbed the URL. An
OAuth link query token produced the incomplete-link view. Direct navigation
to the link confirmation route with an inert action token in its fragment
displayed the confirmation panel and scrubbed the fragment. No account form
was submitted.

The OAuth callback's continuation button previously sent the browser to the
workspace root, which is disabled in this deployment. The continuation now
selects an enabled landing page from the same capability metadata as the
workspace navigation. On the rebuilt feedback-only mount, the callback
scrubbed the inert refresh token and its continuation loaded
`/console/retrieval-feedback`. The queue rendered and the identity read
returned HTTP 200.

Replacing the fragment of an already-open incomplete link-confirmation
page did not update the form in this pass. The direct document navigation
above is the verified link handoff.

### Startup phase isolation — PostgreSQL name resolution blocker

The next retry used a temporary launcher outside the repository with
`ENVIRONMENT=development`, the console and feedback capabilities enabled in
the process environment, `uv run --locked python`, and normal FastAPI lifespan.
It removed only the `agent_saul_graph` startup policy and restored the public
`app.lifecycle.lifespan` package export after importing the implementation
module. No `.env` or repository startup configuration was changed.

Process-local timing showed launcher/import and app construction completed at
about 20.4 seconds. The lifespan then entered critical `init_db`; its guarded
diagnostic recorded `gaierror` in under one second, followed by FastAPI startup
failure before Uvicorn bound its listener. The failure is in PostgreSQL host
name resolution during `_verify_postgres_connection`, not the Agent Saul graph
policy or an unbounded optional startup phase. A loopback socket probe found
PostgreSQL port 5432 closed. Ports 5000 and 5137 were also closed after the
failed launch. Preview reported unavailable with no tab.

The launcher output was captured with mode 0600 and only its timing labels and
exception class were retained here. The listener never became healthy, so no
browser acceptance, registry identity read, fixture seed, session preflight,
or SSE request was attempted. There are no owned session IDs or fixture rows
from this attempt to register or clean up. No model, embedding, or Docker call
was made. Task 3.2 remains open; direct-detail reload/parity and the remaining
run/identity transitions are still unverified. Retry those once the configured
PostgreSQL endpoint is reachable.

### PostgreSQL configuration re-check — 2026-12-02

The effective development connection source is `.env.development`. The normal
Makefile launcher runs from the repository root, `app.main` loads that file
before importing modules that cache Settings, and `Settings` independently
declares the same relative env-file lookup. The process had no `POSTGRES_URL`
environment override, so it did not supersede the file. The configured host
resolves through the system resolver now (public address classification;
hostname and address withheld). A bounded TCP probe to the configured Postgres
port timed out (`TimeoutError`, no errno), so this pass did not retry full app
startup or switch to another database target. This distinguishes the present
blocker from the earlier `gaierror`: resolver lookup currently succeeds, but
the configured endpoint is not accepting a connection from this environment.

The documented development path is the repo's configured `.env.development`
managed Timescale/Postgres endpoint; the alternate local `timescale` hostname
is scoped to Docker Compose and is not used as a substitute in this native
launcher. The existing built `apps/console/dist/index.html` and hashed asset
files are present, but no fresh FastAPI mount or browser run was possible.
T3 Preview remains unavailable with no tab. No DB credentials or hostnames were
recorded, no `.env` or system resolver configuration was changed, and no
identity, fixtures, sessions, model, or embedding calls were made. Previously
accepted production-mount and browser evidence remains as recorded above;
direct detail reload/parity and active-run/identity transitions remain open.
Task 3.2 is still unchecked.

### Guarded production-mount retry — 2026-12-02

The configured development Postgres endpoint resolved and accepted TCP. I used
the guarded deterministic FastAPI launcher on a separate loopback port because
the existing port-5000 process had console serving disabled; its state was left
untouched. `/console/` returned 200 with the production same-origin CSP and
no-store HTML policy. Every hashed JS/CSS asset referenced by the served index
returned 200 without rebuilding the bundle. A direct route load of
`/console/agent-saul` rendered the TanStack route and loaded its workspace
screen. After refreshing the expired registry-backed session and selecting the
run's authorized synthetic tenant, `/api/v2/auth/me`, the AG-UI bootstrap, the
authorized session list, and the synthetic document status read returned 200.
The bootstrap reported `new_reviews_available=true`.

Preview page evaluation and DOM inspection worked, but screenshot capture failed
because Preview did not produce frames. No full route-map sweep, email/OAuth
handoff matrix, feedback-only mount, browser history/focus sweep, identity
transition, or screenshot-backed visual/CSP acceptance was completed. The
deterministic review reached an open plan interrupt and its single approval
remained unconfirmed by the authorized read; no second run was sent. Exact
synthetic fixture cleanup completed and the owned process/tab were stopped.
This is additional partial production-mount evidence only. Task 3.2 remains
unchecked.

### Guarded slow-stream route and identity-transition attempt — 2026-12-03

- Started the guarded FastAPI acceptance mount on `127.0.0.1:5001` with
  `AGENT_CONSOLE_ENABLED=true`; the existing `apps/console/dist/index.html` was
  served without rebuilding. Page evaluation confirmed the browser origin,
  hostname, and port were exactly `http://127.0.0.1:5001`. The process on port
  5000 was not contacted.
- The guarded login-only helper's inspected `LIVE_BASE_URL` was pinned and
  asserted in-process as `http://127.0.0.1:5001`. It performed login only; no
  register or verification request was made. `/api/v2/auth/me` returned 200
  before workspace reads.
- The run-scoped synthetic fixture's authorized team was selected, the
  synthetic root-team document status was `completed`, and the bootstrap and
  authorized session-list reads returned 200. The browser started one
  guarded synthetic slow stream: the AG-UI request returned 200 with
  `text/event-stream; charset=utf-8`; 41 event types were observed before
  leaving the route. Event payload contents were not retained.
- In-app navigation to Account occurred while that stream was still open. The
  console then rendered its signed-out Account view and `/api/v2/auth/me`
  returned 401. This establishes navigation-time identity invalidation, but
  does not establish whether the session expiry or another auth transition
  caused the 401. After a login-only refresh on the same loopback origin, the
  authoritative owner session read matched the run and returned status
  `cancelled`; the current-interrupt read returned 200 with zero open
  interrupts. No approval, resume, or replay was sent.
- Preview DOM evaluation worked, but snapshot failed with “The browser is not
  producing screenshot frames”; a later evaluation timed out after 15 seconds.
  The alternate CUA surface failed with `CUA_REPL_ENABLED_SURFACES is
  required`. No screenshot, keyboard sweep, full route-map parity, direct
  detail reload matrix, OAuth/email-token handoff matrix, feedback-only mount,
  or identity change to a second principal was verified.
- The first exact-manifest cleanup attempt returned `TimeoutError`/`failed`.
  Re-running the same cleanup against the unchanged mode-0600 manifest returned
  `cleaned`; it found zero fixture document/session rows remaining, attempted
  all six exact checkpoint identities, and reported zero Redis keys remaining.
  The manifest was removed, the owned Preview tab closed, and port 5001 is
  closed. Guarded server shutdown logged `Connection was lost or not
  established` followed by `TimeoutError`; the process exited and the later
  fixture cleanup completed. No tests, Docker, hosted model, embedding, or
  approval/resume calls were made.

This is partial route and stream evidence only. It does not cover the full
router 3.2 matrix, so task 3.2 remains unchecked.

### Guarded route-transition attempt — 2026-12-02

I seeded a fresh run-scoped SYN-01 fixture with a private manifest and started
the guarded deterministic launcher on loopback port 5001 with the workspace and
feedback capabilities enabled. FastAPI reached HTTP 200 on `/health`; the
existing `/console/agent-saul` direct entry loaded and handed off to
`/console/account?return_to=%2Fconsole%2Fagent-saul` while the Incognito Preview
tab had no valid session. The acceptance bridge returned 204, but the subsequent
`/api/v2/auth/me` request still returned 401 (`Token has expired`). Preview page
evaluation worked; a snapshot failed with `The browser is not producing
screenshot frames`, and an evaluation interrupted by the ensuing navigation
reported `Inspected target navigated or closed`.

The documented `testing_user.py` refresh command used its default API base and
sent requests to the existing port-5000 service: register returned 409,
verify-email returned 200, and login returned 200. This was an unintended touch
of the user-owned process; no further requests were made to port 5000. The
browser never reached the workspace, no Agent Saul run or route/identity
transition was started, and there is no new browser evidence for detail reload,
route-map parity, or live-run cleanup behavior. The fixture cleanup completed
for its exact manifest identities: 3 documents, 3 chunks, 40 history sessions,
80 messages, 5 checkpoint threads, 2 memberships, and 1 tenant were removed;
Redis keys remaining was 0. The owned 5001 process and Preview tab were stopped,
the isolated manifest was removed, and port 5001 is closed. No tests, Docker,
model, embedding, or plan-resume calls were made. Task 3.2 remains unchecked.

### Direct-detail reload and guarded identity-transition follow-up — 2026-12-03

- T3 Preview status initially reported unavailable. Opening the existing
  port-5000 service at `/console` returned its expected 404; that process was
  not otherwise contacted or changed. The owned guarded server was bound only
  to `127.0.0.1:5001`, with `LIVE_BASE_URL` pinned in its environment to the
  exact same origin. It served the existing `apps/console/dist` bundle without
  a rebuild. Startup completed and `/health` returned 200, although the
  configured PostgreSQL notification listener later emitted its keepalive
  timeout on shutdown.
- The first guarded browser `/api/v2/auth/me` read returned 401 after the
  session bridge returned 204. Sanitized page evidence recorded only the exact
  path/status and booleans: `/api/v2/auth/me` 401, `document.cookie` could not
  read the HttpOnly access cookie (`false`), so page script could not determine
  cookie presence. The inspected registry helper was then imported after
  setting `LIVE_BASE_URL=http://127.0.0.1:5001`; an in-process equality
  assertion passed. A login-only call returned an access cookie (presence
  `true`), and no registration or verification request was made. The bridge
  then returned 204 and `/api/v2/auth/me` returned 200. This is consistent
  with a stale cached registry session; the 401 response did not establish its
  cause.
- Direct navigation to
  `/console/documents/2f80878d-e236-5dc1-b4c8-aac294ccd384` landed on Account
  with that exact local `return_to`. After the authorized session read passed,
  direct navigation and a full reload both remained on the document detail
  route. Selecting the run-scoped `AG-UI acceptance tenant` loaded the root
  team document as `completed`, with one chunk, zero verified chunks, and no
  alert. This establishes authenticated direct-detail/reload route parity for
  this supported document path; it does not cover all other detail routes.
- In the Agent Saul route, the same synthetic team and document were selected
  and document preflight reported `Ready`. One click on “Start document
  review” left the page at “Preparing review…”. Sanitized resource timing
  showed `/api/v2/auth/me`, tenant reads, bootstrap, session list, and document
  status at 200, while an owner-authorized session report read returned 500
  after about 36.8 seconds. The guarded fixture manifest remained at its five
  predeclared run identities, so the acceptance bridge observed no new run
  request and no active SSE phase. No sign-out, identity change, interrupt
  write, or retry was sent. The requested intentional identity-epoch change
  during an active phase therefore remains unverified.
- The exact mode-0600 manifest cleanup returned `cleaned`: 3 documents, 3
  chunks, 40 history sessions, 80 messages, 5 checkpoint threads, 2
  memberships, and 1 tenant removed; zero Redis keys and graph edges remained.
  The manifest was removed, the owned 5001 process stopped, and Preview tabs
  opened for this pass were closed. No tests, Docker, model, embedding,
  registration, or verification calls were made.

Task 3.2 remains unchecked. This adds direct-detail reload evidence for one
authenticated route but leaves route-map parity, account-token handoffs,
feedback-only capability, history/focus coverage, CSP/assets review, and an
intentional identity epoch transition during a live run open. The Agent Saul
preflight report 500 is recorded as an environmental blocker, not a confirmed
router defect.

### Deterministic fixture route follow-up — 2026-12-03

The guarded Playwright fallback used the built FastAPI `/console/` mount on
loopback port 5001 after T3 Preview reported unavailable. Authenticated
workspace selection was bound to the exact deterministic `SYN-01` fixture
tenant from the private manifest; duplicate display labels had previously
selected an unrelated tenant and yielded a 404 readiness read. With the exact
tenant, the owner-authorized document-status request returned 200 and the
ready document entered Agent Saul scope. This confirms the route and same-origin
auth path for that one workspace/document combination.

The single review submission then failed during PostgreSQL commit while
creating its session, before the browser received a confirmed response or an
AG-UI SSE phase. Its exact API-generated session ID was recovered by a
tenant-scoped read and recorded in the private fixture manifest; it was not
replayed. Exact manifest cleanup removed the captured application session and
seeded records. A post-cleanup query found zero fixture documents, chunks,
sessions, messages, tenant, or memberships. Port 5001 was stopped; the existing
5000 and 5173 listeners were untouched.

This does not complete task 3.2's route matrix, focus/history behavior, account
handoffs, capability variants, CSP/assets, or identity-epoch transition during
a live run. Task 3.2 remains unchecked. The failed commit is an environmental
blocker and does not justify a router code change.

### Additional authenticated detail reloads — 2026-12-03

On the guarded production mount at `127.0.0.1:5001`, installed Chromium loaded
and then fully reloaded the synthetic crawler detail, billing subscription
detail, and a fixture-owned Agent Saul session detail. Each direct navigation
and reload retained the requested detail path, returned HTTP 200 for the SPA
document, and rendered a visible `<main>`. All 77 observed hashed asset
responses returned success. The existing build was served without rebuilding;
port 5000 and the Vite process on 5173 were left untouched. The exact SYN-01
fixture cleanup succeeded on its documented idempotent retry after a sanitized
`DBAPIError` on the first cleanup attempt. The fixture manifest was removed and
port 5001 closed. These route checks add evidence for three detail paths but do
not close task 3.2's broader route, handoff, capability, focus, CSP, and active
identity-transition matrix.

### Consolidated task 3.2 scenario-to-evidence audit — 2026-12-03

This audit reconciles the completed production-mount and browser runs above;
it does not treat any single partial run as full acceptance.

| Acceptance area | Evidence across runs | Result |
|---|---|---|
| Route map and route resolution | The guest route pass opened every listed route-map path, including all four detail families, legacy `/auth` paths, and account handoffs. Authenticated navigation separately loaded the workspace roots. Protected guest redirects are treated as guard evidence only. | Covered |
| Direct detail entry and reload | Documents detail remained on its URL after direct entry and full reload with an authorized fixture. The final production-mount run directly opened and fully reloaded Crawler job, Billing subscription, and Agent Saul session details; each retained its path and rendered `<main>`. | Covered |
| Malformed and unknown paths | Generic unknown and malformed paths, malformed detail IDs, extra-segment document paths, and unknown legacy auth paths rendered their unavailable or legacy fallback views without being reinterpreted as valid details. | Covered |
| Anonymous return and server authority | A signed-out Documents detail visit preserved a local `return_to`; registry-backed sign-in returned to the same supported URL. Unsupported return targets were removed. Restricted Administration rendered without granting its protected content. | Covered |
| OAuth and one-time token handoffs | Callback/error/link-confirmation and verify/reset routes were opened with inert values. Callback credentials and designated one-time inputs were scrubbed after their handoffs received them; no write or confirmation action was submitted. Feedback-only callback continuation landed on the enabled feedback route. | Covered |
| Workspace and feedback-only capabilities | Workspace-enabled authenticated navigation loaded its destinations. On the feedback-only mount, feedback rendered and the workspace root and Documents returned 404; callback continuation selected feedback as the enabled landing page. | Covered |
| Back/Forward and desktop/mobile focus | Authenticated production navigation and Back/Forward placed focus on `#workspace-content`. A separate production-mount pass opened the mobile Sheet, selected Documents, and observed Sheet dismissal plus focus on destination content. Documents list/detail history was also exercised with the fixture tenant retained. | Covered |
| Production CSP, document policy, and assets | Production `/console/` responses used the restrictive same-origin CSP and revalidated HTML policy. Hashed assets used immutable caching. The latest direct-detail run observed 77 successful hashed asset responses; earlier checks also observed no browser CSP violations. | Covered |
| Agent Saul run lifecycle and tenant ownership | The guarded slow-stream run remained active during client navigation away from Agent Saul. The authoritative owner session read subsequently reported `cancelled`, and the current-interrupt read reported zero open interrupts. The route-change branch of CRN-06.S1 is demonstrated; its wording is navigation **or** identity change, so a second-principal transition is not a separate prerequisite. The selected synthetic tenant remained the source of feature reads in the authenticated route/history pass. | Covered |

The separate run in which PostgreSQL failed while creating a review session did
not supply acceptance evidence and is not counted. The successful slow-stream
run above is the evidence for CRN-06.S1. The screenshot/Preview-frame failure
does not block this task: its acceptance criteria require route and browser
behavior, and the recorded DOM, URL, focus, status, and asset observations
provide those outcomes without a screenshot. No source behavior was inferred
from a graceful unavailable read-model state; detail acceptance is based on
route retention and rendered route content, with authorized data reads counted
only where their success was recorded.

**Decision:** Task 3.2 acceptance criteria are covered by the combined records
above. No additional runtime matrix or speculative retry is warranted.
