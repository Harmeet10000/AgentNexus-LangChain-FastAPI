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
- `uv run ruff check src/`, `uv run ruff format --check src/`,
  `uv run ty check src/`, and `ast-grep scan src/`: passed repo-wide.
- `openspec validate add-retrieval-feedback-console --type change --strict`,
  YAML parsing for 2 change contract files and 6 workflow files, and JSON
  parsing for `docs-site/openapi.json` (OpenAPI 3.1.0): passed. Scoped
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
| Tenant isolation | `src/app/features/documents/application/retrieval/{feedback,queue}.py`; `src/app/features/documents/adapters/inbound/http/router.py`; `tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py` | The 2026-11-28 focused unit run below passed the queue HTTP module. | Missing database-backed live-membership and cross-tenant queue/cursor acceptance against the current implementation. |
| Legacy reads / backfill | `src/alembic/versions/0036_retrieval_feedback_projection.py`; `src/app/features/documents/adapters/outbound/postgres/retrieval_feedback_reconciliation.py`; `tests/integration/features/documents/test_retrieval_feedback_projection.py` | `tasks.md` 1.2 lists an integration command and claimed outcome, but no durable run result exists. | Missing an integration result with audit capture/review and projection identity, including repeated reconciliation. |
| Capture retries | `src/app/features/documents/application/retrieval/feedback.py`; `src/app/features/documents/adapters/inbound/http/feedback_capture_context.py`; `tests/unit/features/documents/test_retrieval_feedback_idempotency.py` | The 2026-11-28 focused unit run below passed the idempotency module. | Database-backed retry/race persistence evidence remains missing; the recorded unit result only covers its in-process module. |
| Review races | `src/app/features/documents/application/retrieval/feedback.py`; `src/app/features/documents/adapters/outbound/postgres/retrieval_feedback_models.py`; `tests/integration/features/documents/test_retrieval_feedback_projection.py` | `tasks.md` 2.2 lists an integration command and claimed outcome, but no dated result or CI log is attached. | Missing a database-backed race result showing one immutable winner and a conflict for the loser. |
| Queue ordering and filtering | `src/app/features/documents/application/retrieval/queue.py`; `tests/unit/features/documents/test_retrieval_feedback_queue_query.py` | The 2026-11-28 focused unit run below passed the query module. | Missing the disposable-schema integration result; in-process tests do not establish persisted ordering under real concurrent changes. |
| Content redaction | `src/app/features/documents/adapters/inbound/http/dto.py`; `src/app/features/documents/adapters/inbound/http/router.py`; `src/app/features/documents/application/retrieval/feedback.py`; `tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py` | The 2026-11-28 focused unit run below passed the queue HTTP module; static source review checks allowlisted request/fact fields. | Missing a recorded runtime telemetry check proving query, answer, and evidence content are absent from emitted logs as well as queue responses. |
| Frozen candidate export | `src/app/capabilities/ai/evaluation/retrieval_feedback.py`; `tests/unit/capabilities/ai/evaluation/test_retrieval_feedback_refresh.py` | The 2026-11-28 focused unit run below passed the export module. | No generated acceptance artifact/hash is recorded; current source-set immutability, deterministic case IDs, and pending-SME behavior have unit pass evidence only. |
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
- Telemetry check initially found the SQLAlchemy INFO bridge emitting bound audit parameters, including query text. `src/app/platform/observability/logging.py` now holds `sqlalchemy.engine` and `sqlalchemy.pool` at WARNING while retaining warnings/errors. After restart, the query and result-body sentinels were absent from the server log; queue outcome and item-count telemetry remained present. Targeted Ruff, format, and Ty checks for that file passed.

### Browser status and known test limitations

- A manual browser walkthrough was **not run**. The CUA browser inventory returned no browser provider or tabs. Firefox and Playwright binaries exist locally, but this acceptance request requires manual browser interaction and prohibits substituting automated browser tests; no browser automation was used.
- Keyboard/focus behavior, assistive-state announcements, tenant-switch event handling, and browser-visible uncertain-retry/conflict states remain unverified. Task 5.3 and task 6.3 remain open.
- `test_retrieval_feedback_console_rollback.py` could not serve as rollback evidence because its setup references `router.limit_retrieval_feedback`, an attribute absent from the imported `APIRouter`. The flag-off loopback checks above exercised the actual static and queue routes instead.

### Database cleanup record

- The managed development server refused creation of a custom database name, so acceptance used the documented disposable-schema fallback. Two schemas created by this run (`rf_test_20261128_a1c9e7` and `rf_test_20261128_b2d5e8`) were dropped. A final catalog check found neither schema.
- During the first migration setup attempt, Alembic resolved its version table and unqualified DDL to shared `public` despite the attempted search-path configuration. The starting marker was `0035`; `0036` and the unrelated working-tree `0037` migration briefly advanced it. The migration-created feedback projection tables and `0037` chat-session columns/index/constraint were removed, the six original enum labels were restored, and `public.alembic_version` was returned to `0035`. The immutable `public.audit_logs` table was only read by the migration backfill and was not changed. Final checks found no public feedback projection tables, no `0037` columns, the original enum labels, and marker `0035`.
- The initial database creation attempt failed with the managed service's allowed-database-name restriction before creating a database. No shared search-path setting was changed.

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
