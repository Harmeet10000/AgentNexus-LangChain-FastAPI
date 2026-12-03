# Review: Harden Agent Saul review resilience acceptance

**Class:** S

## Completeness
- [x] No new requirements are claimed; all six cases are mapped to the active change.
- [x] Remaining browser-only observations and backend projection limits are explicit.

## Correctness
- [x] The follow-up adds acceptance evidence only and does not alter behavior or duplicate the active delta.
- [x] `openspec validate harden-agent-saul-review-resilience --type change --strict` — passed after the task scope was narrowed to conditional evidence gaps.

## Standards
- [x] No application code or API changes are proposed.
- [x] Ambiguous outcomes do not replay writes; unavailable facts remain unavailable; no sensitive content is persisted.
- [x] Acceptance uses the existing guarded browser lane, responsive layout, focus, and reduced-motion behavior.

## Risk
- [x] Browser fixture limitations are recorded; no live user data or guessed provenance is required.
- [x] Existing tasks 3.4 and 3.5 remain intact and in control of their active lanes.

## Contracts
- [x] No async interfaces are added or changed; `contracts/asyncapi.yaml` contains the required no-async note.

## VERDICT

APPROVED

## Follow-up task 1.1 execution note — 2026-12-03

The required `expand-console-api-coverage` browser tasks 3.4 and 3.5 remain
unchecked. This continuation established only one synthetic stream cancellation
and an empty authoritative current-interrupt read; it did not exercise a
citation reopen after source/authorization change or a stale first tab after a
different tab resolved its interrupt. The router/Agent Saul acceptance record
also documents the unavailable Preview frame channel and the failed alternate
browser surface. Task 1.1 remains pending; no interrupt write or replay was
attempted and no user-data cause was inferred.

### Guarded direct-detail and active-phase follow-up — 2026-12-03

The related guarded browser pass confirmed one authenticated document detail
route after direct navigation and full reload. It did not reach an active
Agent Saul phase: the UI remained in “Preparing review…” after an
owner-authorized session report read returned HTTP 500, and the acceptance
manifest recorded no new run. No identity transition or interrupt action was
attempted. Task 1.1 remains pending because there is still no citation-reopen
or cross-tab interrupt-resolution evidence; the environmental report failure
does not support changing application behavior.

### Dependency and fixture-lane status — 2026-12-03

The deterministic fixture blocker is resolved in the guarded fixture tooling:
the seed now uses the registered `SYN-01` corpus identity, validates its
artifact hash and synthetic-owned metadata, and fails closed on pre-existing
manifests or exact row collisions. The Playwright continuation reached the
ready document and authorized workspace, but session creation failed while
the PostgreSQL request dependency committed. The server returned no confirmed
session response and no SSE phase; the exact session discovered in the isolated
run tenant was recorded and cleaned without replay.

Because `expand-console-api-coverage` tasks 3.4 and 3.5 remain incomplete,
task 1.1's dependency is still unsatisfied. Neither uncovered assertion was
attempted: no citation reopen after source/authorization change and no stale
first-tab read after a second tab resolves an interrupt. Task 1.1 remains
pending; no review decision was submitted or replayed.

### Session-create transaction ownership correction — 2026-12-03

Source tracing locates the earlier lost session-create response at the
transcript repository's `session.begin()` commit path, not in FastAPI's shared
`get_postgres_db` request dependency. The create handler first performs
owner-scoped document/readiness preflight and then invokes
`PostgresTranscriptRepository.ensure_session()`, which owns its own session and
transaction. The prior browser record omitted the sanitized SQL exception
class and SQLSTATE; the later guarded mount separately emitted PostgreSQL
notification keepalive `TimeoutError`s, which are evidence of a current backend
path timeout but not proof of the original transaction's cause. No commit or
rollback semantics were changed. The redundant explicit rollback after the
transaction context unwinds is noted for a separately supported code finding;
without the original SQL exception evidence it is not attributed as the cause.

The browser continuation added authenticated direct-load/reload checks for
crawler, billing, and Agent Saul detail routes only. It did not create a new
session, enter SSE, reopen a citation after authorization/source change, or
observe cross-tab interrupt resolution. Task 1.1 remains pending its original
two uncovered assertions and stable backend acceptance.

### Dependency check — 2026-12-03

`expand-console-api-coverage` still has tasks 3.4 and 3.5 unchecked, and its
new scenario-to-evidence inventory records no browser completion for 4.2–4.6.
The active review record also has no citation reopen after a source/authority
change and no stale-first-tab observation after a second tab resolves an
interrupt. Task 1.1 remains deferred as specified; none of its conditional
observations or the dependent 3.4/3.5 journeys were repeated. The shared API
reported PostgreSQL unhealthy and a bounded health read timed out, so the
required stable backend lane is not available for authorized observation.

At the user's direction, this follow-up was closed with one of two tasks
complete. Task 1.1 remains open. Its acceptance audit depends on the
unfinished console browser acceptance and still needs evidence for any
uncovered citation-reopen and cross-tab resolution scenarios. This change
contains no delta specs.
