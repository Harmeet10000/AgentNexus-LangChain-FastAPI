# Runbook: retrieval feedback console rollout and rollback

## Operating boundary

The audit facts are authoritative and immutable. `retrieval_feedback_queue` is
a narrow, rebuildable read index; it does not own query content, reviewer
reasons, or provenance. Migration `0036_retrieval_feedback_projection` creates
the index and performs the deterministic legacy backfill. Its compatibility
rule retains each capture's original `signal_id`, tenant, user, and audit
timestamp, leaves legacy idempotency fields null, and chooses the earliest
terminal review by `(created_at, audit_id)` when old history has conflicting
decisions.

The reviewer surface is served at `/console/retrieval-feedback` when both the
Agent console bundle and `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED` are available. The
server gates this path independently from `/console/`; the queue API remains
the authorization boundary and derives the tenant from live membership. The
existing `POST /search/feedback` and `POST /search/feedback/review` routes
remain available while the feedback console flag is off. When the flag is on,
cookie-authenticated feedback mutations require an exact same-origin `Origin`
and the `X-Agent-Console` marker.

The Agent Saul transcript is not a source of retrieval identity. Do not capture
from transcript text or invent identifiers. The dedicated retrieval feedback
console has a search-and-capture section that calls the authorized documents
search API; the server issues a result-specific context from that structured
response. Keep those controls outside Agent Saul run, interrupt, and resume
state. The queue and decision form remain reviewer-authorized surfaces on the
same route.

## Rollout procedure

1. **Use a non-production rehearsal first.** Point the migration and acceptance
   test at a uniquely named disposable schema in a non-production database.
   Never use `public` or a shared application schema for this rehearsal. Do not
   print a database URL or credentials in logs or handoff output.
2. **Apply the additive migration.** Upgrade through revision `0036` before
   deploying code that expects the queue tables. Do not run its downgrade as a
   rollback procedure.
3. **Check the backfill and reconcile.** The migration backfills legacy facts
   once. Run `reconcile_retrieval_feedback_projection(session)` after migration
   and after any detected projection inconsistency. It is idempotent: it
   replays immutable audit captures and terminal decisions into the queue and
   terminal-review tables without replacing an existing terminal winner.
   Compare capture/review counts in the audit facts with queue/terminal index
   counts for the rehearsal tenant; investigate missing tenant/kind metadata
   rather than inventing values. Re-run reconciliation and confirm a second
   run makes no semantic changes.
4. **Keep exposure disabled until the reviewer UI is ready.**
   `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED` defaults to `false`. With it off,
   `/console/retrieval-feedback` and the queue API return `404`; ordinary
   `/console/` availability continues to follow `AGENT_CONSOLE_ENABLED`.
5. **Preserve the retrieval decisions already in force.** Contextual preambles
   remain DEFAULT OFF (`DOCUMENTS_CONTEXTUAL_PREAMBLE_ENABLED=false`); section
   hydration remains DEFAULT ON (`DOCUMENTS_SECTION_HYDRATION_ENABLED=true`).
   Feedback rollout and rollback must not change either value.

## Rollback drill

Perform this drill in the disposable non-production schema before rollout and
after any change to the feature gate:

1. Set `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=false` and restart/reload the API
   process so it reads the disabled setting.
2. Request `GET /console/retrieval-feedback` and
   `GET /api/v2/search/feedback/queue`; expect `404` for both. Confirm the
   Agent workspace still follows its independent `AGENT_CONSOLE_ENABLED` gate.
3. Capture a feedback signal through `POST /search/feedback`, then submit one
   reviewer decision through `POST /search/feedback/review`. Confirm both
   existing endpoints retain their current response behavior.
4. Read the audit facts and queue/terminal projection directly in the
   disposable schema. Confirm capture content and the immutable decision are
   still present after flag-off. Re-run reconciliation and confirm the index
   remains consistent. Do not delete or rewrite audit rows.
5. Confirm the two retrieval defaults still have the values above. Do not run
   the migration downgrade or drop either feedback table/index during rollback.

Rollback is exposure control: turn the flag off and unmount any newly added
queue/static surfaces. Keep migration `0036`, the queue index, and all audit
facts in place so re-enabling can use the same projection and provenance.

## Evaluation refresh workflow

There is no HTTP mutation route for evaluation refresh. The implementation is a
pure projection: the audit Postgres adapter's
`load_retrieval_feedback_audit_snapshot(session)` reads one statement snapshot,
then `build_retrieval_feedback_refresh_export(...)` returns a frozen, versioned
candidate artifact. An operator integration must load the
checked-in golden set, choose a unique export version, call those two functions
within the approved evaluation command context, serialize the export to a
reviewed artifact path, and inspect `source_snapshot_sha256`,
`promoted_case_ids`, and `candidate_set.version` before running evaluation.
Never overwrite the checked-in source golden set, auto-promote an export to a
production gate, or mark `legal_sme_entailment` complete. No command wrapper is
currently provided, so this refresh remains a code-level operator workflow.

## Acceptance-test schema lifecycle

The integration tests use `RETRIEVAL_FEEDBACK_TEST_SCHEMA` as PostgreSQL's
`search_path` and require migration `0036`. Set it only to a uniquely named
schema in a confirmed non-production database. The tests refuse an absent or
unsafe target before opening a connection. Provision and upgrade the schema
with the repository's existing database/Alembic setup, run the focused tests,
then drop only that uniquely named disposable schema. Verify its absence from
`information_schema.schemata`; never clean up `public` or another shared
schema. The tests do not provision Docker services or alter application rows.
