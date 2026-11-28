# Phase 9 rollout and kill rehearsal record

Date: 2026-11-28. Scope: local synthetic/unit fixtures plus uniquely named,
disposable schemas on the configured development Timescale/Postgres target. No
client data, public/alembic/shared schema rows, Neo4j graph, or deployed pilot
was touched.

## 9.2 — migration rehearsal: initial probe blocked; later partial, still open

The initial host-native probe found no local PostgreSQL listener on port 5432.
Connections to `127.0.0.1:7687` and `127.0.0.1:7474` were refused. At that
point, no remote target was assumed safe and no schema or graph namespace was
created. Later review confirmed the configured Timescale endpoint is the
development target and allowed a uniquely named schema rehearsal; see the 9.2
continuation below. The graph clause and runtime dual-read cutover remain open.

## 9.3 — prerequisites observed, activation boundary unresolved

The recorded V8/V9 decisions are in `phase0-verification-records.md` §§V8–V9;
I1/I2 and I4 implementation/evaluation evidence is recorded in tasks 4.1–4.7
and `evals/reports/ingestion_fidelity_i4_offline.json` (25/25 deterministic
rows; live provider run remains explicitly pending). On this turn, the existing
synthetic fidelity-warning, ingestion-truth, gold-set, state-hydration, and
deletion suites passed: **68 passed**. The warning-visibility suite exercises
typed warning reasons before Saul's analysis dispatch.

This proves the component gates, not that the Phase 3 rollout is confined to a
confirmed synthetic/dev deployment. No deployment target was available to
verify. Keep 9.3 open until that activation scope is demonstrated and the
production/example defaults are confirmed fail-closed for the rollout path.

## 9.2 — continuation: isolated Postgres migration and legacy checkpoint

The configured settings resolved to `ENVIRONMENT=development` and the
development Timescale host. The configured `POSTGRES_URL` was not used; the
connection was built from the development host/database fields without logging
credential values. All DDL and fixture rows were confined to generated schemas
with no access to `public` or the shared Alembic version table.

The real upgrade function from
`src/alembic/versions/0029_tenant_ownership_and_legal_memberships.py` was run
against representative old `documents` / `chunks` tables in
`harden_p2_synth_112f5fc584b945e09b7d2de14256db55`. Synthetic pre-migration
counts: 2 documents, 3 chunks, 0 tenants, and 0 memberships. Post-migration
counts: 2 documents, 3 chunks, 2 personal tenants, and 2 memberships. The
documents were assigned to `personal:alice` and `personal:bob`; their 1 and 2
chunks, respectively, inherited the matching tenant. Both documents had the
same synthetic content hash, as permitted by the old per-user uniqueness rule.
The new `(tenant_id, content_hash)` unique constraint existed, the old
`(user_id, content_hash)` constraint was absent, and a third same-hash row in a
different tenant was accepted. The deterministic digest of the two migrated
rows (document id, tenant id, synthetic hash, chunk count) was
`a3ac1173243eecf4970e44d1f8e976f53fb615b1b62c873d291dd3a94c141312`.

A separate schema,
`harden_cp_synth_9579f5c50ed94f23bdaae4a34a24d97c`, exercised the real
`AsyncPostgresSaver`: it saved a synthetic version-7 checkpoint, read it back
by its thread configuration, then passed the restored legacy channel values
through `hydrate_state`. The old `doc_id` became `allowed_doc_ids`, user scope
was preserved, and schema version advanced to 8. Restored synthetic state
SHA-256: `5861035693e94a724b48f2326373078e47f551987ab65125320e88d8d283379b`.
The existing tenant/dedup, state-hydration, and two-tenant authorization tests
also passed. A preliminary schema
`harden_p2_synth_f719f92baaac47a3afebf0d406d28180` was created only for fixture
setup, then its temporary harness failed to locate the migration file; its
`finally` cleanup dropped it and verified absence.

After the successful probes, all three exact schema names above were checked
absent. Temporary harness scripts were removed. No Redis keys were created.
`neo4j` was not installed and no listener existed on 7474/7687; no Docker or
remote graph endpoint was used. The probes establish migration/backfill,
constraint, checkpoint save/read, and old-state hydration behavior. They do not
establish a live application dual-read differential or the staged one-write
cutover against the same tenant rows, so 9.2 remains open.

The focused evidence runs on this continuation were: **78 passed** across
fidelity warning visibility, ingestion fidelity, document dedup, tenant/state
readiness, upload validation, I4 gold-set, and two-contract identity tests; and
**38 passed** across two-tenant legal isolation, extraction service budgets,
and retrieval stage budgets. No test files were changed. The test-tree status
fingerprint before these runs was
`6ef5f8aaf29f5e46d402a40159354309f608253d385e03d4c1dd8fe09f186878`.

## 9.3 — Phase 3 synthetic decision and activation hold

V8 confirms multi-contract boundary detection and per-boundary metadata
handling; V9 records OCR/fidelity signals and explicitly unavailable metrics.
I1/I2 fixtures and the real application `EvidenceService.get_ingestion_state`
warning-visibility path are covered by the tests above. The warning suite
asserts typed reasons and `completed_with_warnings` before the state is
available to Saul's analysis path. This verifies the service boundary with
synthetic repository data; it is not a live provider ingestion or a deployed
Saul run.

I4's offline report gate remains **25/25 rows passed**, with OCR confidence,
OCR source coverage, and tokenizer-based chunk plausibility explicitly
unavailable. Its queued/live run remains `pending` because of the recorded
Gemini free-tier quota exhaustion. This pre-owner-correction snapshot treated
the development `MAX_UPLOAD_SIZE=52,428,800` (50 MiB) as a conflict with task
2.4's earlier 10 MiB/25 MiB language. The owner later clarified the scoped
50 MiB development decision; see “Owner decision — Phase 3 size scope and
activation seam” below. The bounded upload check now passes at that 50 MiB
boundary, but it does not produce live OCR/provider evidence or certify a full
50 MiB parse/extraction run.

Decision at that point: hold Phase 3 pilot/deployment activation and keep
acceptance at the synthetic/development evidence boundary. No
`.env.development` edit, process activation flag, provider call, or deployment
transition had been made. The current settings then exposed no dedicated Phase
3 ingestion activation flag; the separate memory-persistence flag was not an
ingestion rollout control. The activation seam and 9.8 recertification were
completed later in this continuation as recorded below. Therefore the enabled
worker persistence/event prerequisite and activation/rollback observation were
still open at that point; 9.3 remains open after the later flag-off proof.


## 9.7 — partial local rollback-path exercise

Ran existing synthetic coverage for document status, state hydration, retrieval
service, and Graphiti-fusion flag behavior as part of the suite below. The
legacy checkpoint hydrator and the default graph-fusion-off retrieval path are
exercised by those tests. They do not establish preservation of tenant,
provenance, and audit records across a full feature-flag rollback, and no
deployed/synthetic staging flag transition was performed. Keep 9.7 open.

Continuation on 2026-11-28 attempted a temporary service harness with the
development Postgres target isolated to a unique schema and the configured
development Redis target scoped to an exact generated thread-lock key. The
production dependency import failed at `DocumentDeletionGraphIdentity` with a
SQLAlchemy `ConstraintColumnNotFoundError` for its missing
`graph_edge_element_id` constraint column. A follow-up harness used the real
service, repository/UOW classes, schema-isolated checkpointer, and Redis client
directly. Its command session detached before final output was captured, so
graph start and cancellation assertions are unobserved. After the process
exited, cleanup found its generated schema (six tables, including four
checkpoint tables; schema hash `8b09f2b9dc6b`), dropped that exact schema, and
verified absence; the schema-derived exact Redis key was absent. No flag transition, queued-status read,
legacy WebSocket run, checkpoint hydration/retrieval exercise, or preservation
comparison occurred. This does not close 9.7.

## 9.8 — synthetic stop decision

Ran this existing local synthetic suite, without changing test files:

```text
uv run pytest -q \
  tests/unit/features/documents/langgraph_layer/test_graphiti_fusion_branch.py \
  tests/unit/features/agent_saul/test_state_hydration.py \
  tests/unit/features/documents/test_document_status_machinery.py \
  tests/unit/features/documents/test_ingestion_terminal_events.py \
  tests/unit/features/documents/test_tenant_scope.py \
  tests/unit/features/agent_saul/graph/test_grounding_gate_matrix.py \
  tests/unit/features/agent_saul/application/test_resume_authorization.py \
  tests/unit/features/documents/retrieval/test_retrieval_service.py
```

Result: **106 passed, 6 failed**. All six failures are synthetic resume
authorization/revocation scenarios. They stop in `AgentSaulService._send_error`
with `AttributeError: 'AgentSaulService' object has no attribute
'_resume_attempt'` before the expected typed authorization response is
projected. The tests do not show an unauthorized resume succeeding; they do
show the revocation-control path is not currently green, so the control cannot
be accepted as proven. No external data or service was touched.

**Decision:** stop/roll back the pilot to its last known-good, non-pilot
configuration and keep any relevant rollout flags off until the resume error
path is corrected and the full revocation suite is green. No real-client data
was exposed or used. This is a conservative kill decision from a local
synthetic control failure, not a claim that production rollback was executed.

## Verification run on this checkout

- Focused fidelity/deletion/state suite: **68 passed** in 37.57s.
- Wider rollback/security suite above: **106 passed, 6 failed** in 32.30s;
  failures are detailed under 9.8.
- `uv run ruff format --check src/ tests/`: passed, 1,238 files formatted.
- `uv run ty check src/`: passed.
- `ast-grep scan src/`: passed.
- `openspec validate harden-agent-saul-evidence-pipeline --strict`: passed.
- `uv run ruff check src/ tests/`: failed with 12 lint findings, all located in
  test files; the shared test tree already had unrelated dirty files and no
  test file was edited in this work.
- Full `uv run pytest`: collection stopped before test execution with two
  errors: duplicate `test_metrics` module import (module/file mismatch) and a
  `test_run_projection.py` `InterruptOpened` fixture missing required fields.
  No test files were changed in this work.

## 9.6 — deletion lifecycle implementation continuation

Source implementation on 2026-11-28 adds nullable `documents.deleted_at` /
`documents.purge_after` and `chunks.deleted_at` markers in migration 0038.
Normal document capability, status, search, evidence hydration, and statute
reads now exclude marked rows. Soft delete marks the parent and chunks in one
tenant-scoped transaction, invalidates exact Graphiti version/contract groups,
and purges regenerable cache/idempotency state. Corpus-admin recovery is guarded
by the live HTTP authorization dependency and application context; it reactivates
the exact graph identities and source/chunk rows without restoring caches or
idempotency data. A bounded daily worker performs hard purge and content-free
tombstone expiry. Migration downgrade refuses while any soft-deleted content is
retained, so removing visibility markers cannot silently resurrect it.

Acceptance evidence: synthetic service orchestration passed a temporary script
outside the repository for soft hide, graph deactivate/reactivate, disposable
cache/idempotency state, and recovery idempotency. The two approval flags were
checked in all four combinations; process-only synthetic acceptance opened the
development gate only when both were true. Tenant/chunk/retrieval suites passed
34/34. Full static gates passed: Ruff, Ty, and `ast-grep scan src/`; strict
OpenSpec validation passed. No test files were changed by this continuation.

Expanded acceptance on 2026-11-28 used `/tmp/harden_deletion_lifecycle_acceptance.py`
(outside the repository; removed after verification). It exercised the 30-day
deadline, both-gate matrix, tenant-hidden recovery failures, corpus-admin
recovery, stable Graphiti relationship UUID persistence and exact-edge
reactivation, no cache/idempotency restoration, the expiry task's scheduled
registration, and a transient cache failure followed by a successful bounded
retry. The Graphiti driver was synthetic; no Neo4j endpoint was used, so this
is adapter behavior evidence and not a live graph rollout claim.

Migration 0038 was exercised against the explicitly configured development
Timescale endpoint inside unique schema
`harden_del_synth_3235563adc73464a8f3a59ab25501843`. Only synthetic `documents`
and `chunks` rows were created there. The actual migration DDL, marker trigger
for existing and newly inserted chunks, 30-day marker visibility, downgrade
refusal with retained content and with graph identities, and safe downgrade
after clearing lifecycle markers were verified. The schema was dropped, and a
separate catalog query verified its absence. A read-only public-schema check
before and after still reported Alembic revision `0035` and confirmed that all
0038 columns, both indexes, the trigger, trigger function, and graph-identity
table were absent; therefore there were no 0038 public-schema rows to inspect
or remove. The authorized downgrade condition was not met and no public-schema
write or revision transition occurred.

The mapped `DocumentDeletionGraphIdentity` initially exposed a stale
`graph_edge_element_id` constraint name after the lifecycle model changed. It
now uses `graph_edge_uuid` consistently in the ORM and migration. Import,
metadata-constraint inspection, and offline PostgreSQL migration DDL rendering
pass. The source implementation also filters soft-deleted canonical chunks in
the direct Saul content-source adapter; its existing source suite passed 23/23.

The final focused regression run including the Saul content-source suite was
**69 passed, 5 failed** across chunk allowlist, read predicates,
precedent/two-tenant isolation, deletion machinery, migration-chain, and Saul
source filtering. The Saul content-source tests passed **23/23** within this
run. Four deletion failures are existing fakes that do not implement the new
soft-delete lifecycle port; one migration-chain assertion expects the
pre-existing head `0037` instead of the new `0038`. Test-tree status was
snapshotted before and after execution and was identical (34 pre-existing
modified/untracked/deleted test-path entries); no test file was changed.

Remaining acceptance: no explicitly development-only Neo4j namespace was used
for live graph rehearsal.

### Review-driven repair status (2026-11-28)

After review found four ordinary-flow gaps, task 9.6 was reopened. The source now
persists a Postgres lifecycle state/stage/actor with the initial visibility
commit, checkpoints external deletion stages, retries bounded `deleting` rows
from the existing maintenance task, and excludes incomplete states from expiry
purge. Graphiti publication and recovery activation use a Postgres row lock;
recovery restores canonical visibility before graph activation. Same-tenant
hash lookup now detects a recovery-window document before object storage, and
any failed document insert attempts object cleanup. The existing knowledge
ingestion suite passes 11/11 after the fence was added. Full synthetic
concurrency/retry acceptance for all four sequences has not yet been performed;
the 9.6 checkbox therefore remains open. The legacy deletion machinery tests
still use the pre-soft-delete fake repository, and the migration-chain test
still expects 0037; neither test tree was changed.

Verification after the repair: `ruff check src/`, `ty check src/`,
`ast-grep scan src/`, strict OpenSpec validation, and `git diff --check` pass.
The knowledge-stack ingestion suite passes **11/11**. The deletion machinery
suite remains **10 passed / 4 failed** because four tests call the pre-soft-
delete fake that has no `soft_delete_document` lifecycle method. The migration
chain suite remains **2 passed / 1 failed** because its existing assertion
hard-codes head `0037` while migration 0038 is present. The test-tree status
snapshot before and after verification is identical. No all-four-sequence
synthetic acceptance script or live development graph rehearsal has been run;
these are required before 9.6 can be checked.
The old deletion test suite asserts the superseded immediate hard-delete
contract and finished 10 passed / 4 failed because its fake repository lacks
the new lifecycle port. The existing migration-chain test still hard-codes
0037 and therefore fails against the new 0038 head; test edits are prohibited
for this task. Full pytest collection is still blocked by the pre-existing
duplicate `test_metrics` module and incomplete `InterruptOpened` fixture.

Execution incident and cleanup check: an `alembic history --verbose`
invocation unexpectedly initialized the configured remote PostgreSQL target and
logged that migrations completed. After the owner explicitly authorized a
narrow inspection/revert, a read-only check verified `ENVIRONMENT=development`,
the configured Timescale PostgreSQL target, active schema `public`, revision
`0035`, no 0038 marker columns, and no 0038 index. Since the revision was not
exactly `0038` and no 0038 artifacts existed, the authorized downgrade condition
was not met; no remote write or downgrade was performed. A second read-only
verification returned the same revision and object state. The Alembic revision
before the initial command was not captured, so no claim is made about earlier
revision state. No deletion task ran and Neo4j was not touched.

## Follow-up — 2026-11-28 resume regression and schema isolation

- The six existing focused resume/revocation cases now pass: **8 passed** in
  `tests/unit/features/agent_saul/application/test_resume_authorization.py`.
  `_send_error` no longer requires mutable `_resume_attempt` state to recognize
  typed resume refusals; authorization revision, reviewer role, self-review,
  and expiry checks still run before a resume command is constructed.
- The configured development Postgres target accepted a unique disposable
  schema. LangGraph `AsyncPostgresSaver.setup()` ran with libpq
  `options=-c search_path=<schema>`; the only created tables were
  `checkpoint_blobs`, `checkpoint_migrations`, `checkpoint_writes`, and
  `checkpoints`. The existing opt-in checkpointer round-trip ran inside that
  schema: **2 passed**. The schema was dropped and its absence verified.
- This proves checkpointer schema isolation and checkpoint round-trip only. No
  database-backed AG-UI abort lifecycle, persisted cancelled session, lease
  release, rollback preservation, reauthorized Saul resume after cancellation,
  or bounded slow-consumer drill was run. AG-UI 3.12, 3.16, 8.5, and harden
  9.7 remain open; their complete acceptance clauses are not evidenced here.
- A repository-wide pytest `--import-mode=importlib` was evaluated and reverted:
  it avoids the duplicate `test_metrics` import but breaks five existing
  validation tests that import helpers from `conftest` by name. The
  `InterruptOpened` event's `interrupt_id`, `response_schema`, and `metadata`
  remain required because they are protocol identity/schema fields, not
  backward-compatible optional data. Full pytest collection therefore remains
  blocked by the two original collection problems.
- Verification after the correction: `ruff check src/`, targeted Ruff format
  check, `ty check src/`, `ast-grep scan src/`, both strict OpenSpec validations,
  and CodeGraph sync passed. Default `uv run pytest -q` still stops at the
  duplicate module and missing `InterruptOpened` fields. The attempted AG-UI
  run-contract module is not a usable acceptance gate in this checkout: its
  request fixtures omit required `runId`, and its slow-consumer fixture omits
  the required sink `run_id`; it reported **16 failed, 9 passed**. No test file
  was edited, and the test-tree status matches the pre-work baseline.

## Follow-up — 2026-11-28 database-backed component probe

The development Postgres target was reachable using its configured host and
credential fields; the `POSTGRES_URL` field itself was stale, so the temporary
probe constructed a driver URL from the same settings without logging any
connection data. In a generated `agui_accept_*` schema it created only the
Agent Saul `chat_sessions` table, inserted a synthetic session, and called the
real `make_transcript_cancellation_uow_factory` / Postgres cancellation
writer. The status committed as `cancelled`, the checkpoint id and timestamp
were unchanged, the SQL session remained in its caller-owned transaction until
the UOW committed, and the schema was dropped and its absence verified.

This was a writer-level database probe only. No `AgentSaulService` phase,
LangGraph checkpointer, HTTP/SSE lifecycle, or real Redis lock was exercised.
The configured Redis target is outside the approved Postgres-only acceptance
scope, and this host has no local `redis-server`; a fake lock would invalidate
the requested lease proof. Accordingly AG-UI 3.12, 3.16, 8.5, and harden 9.7
remain open. No Docker, test-file edit, test-tree change, client data, or
deployment flag transition was used.

## 9.7 and AG-UI service-level retry after import repair (2026-11-28)

The user-authorized continuation permitted the development Redis URL only for
the generated exact thread-lock key. The repaired production imports now load,
and the resume-authorization regression passed 8/8. A temporary harness created
a unique disposable Postgres schema and the two transcript tables under
SQLAlchemy schema translation, then attempted the real LangGraph checkpointer
with that schema in `search_path`. Its psycopg pool timed out during
initialization, before checkpointer setup and before the service run began.
Therefore no AG-UI abort/overflow/resume, live authorization callback,
flag-off legacy WebSocket run, legacy checkpoint/retrieval read, or
tenant/provenance/audit preservation result was observed.

The harness dropped its exact schema and checked its absence. Its cleanup
deleted and checked only the exact generated Redis key; the lock was never
acquired. No Redis scan/flush, Docker, provider call, test-file change, or
feature-flag transition occurred. The former statement that the configured
Redis endpoint was outside the approved scope is superseded by this explicit
exact-key authorization. A separate probe acquired/released a real
`ThreadLock` with a unique synthetic id and verified that exact key absent;
service-owned cancellation release remains unproven. Keep 9.7 and AG-UI 3.12,
3.16, and 8.5 open.

## Psycopg isolation and service cancellation retry (2026-11-28)

The configured psycopg/libpq path was retested without service code against
unique temporary schemas. The URL already used the plain `postgresql` scheme
and `sslmode=require`; it had no asyncpg `ssl` query argument to normalize.
Direct connect, scoped `search_path`, a bounded one-connection pool, saver
setup, and checkpoint put/get/list passed. The production checkpointer helper
and its opt-in integration round-trip also passed (2 tests). A sanitized server
capacity query observed 2 connections for the configured role with a reported
global limit of 105, so connection exhaustion was not indicated. Saver setup
remained close to the production 10-second pool-open budget. The earlier pool
timeout is treated as a transient startup/timeout edge; no production URL
normalizer or source edit was warranted.

A follow-on synthetic `AgentSaulService` run used the production saver,
Postgres transcript repository and cancellation UOW, and real Redis thread
lock. Mid-run cancellation persisted `cancelled`; the lease was held while the
node ran, then the exact lock key was absent. Transcript checkpoint columns and
LangGraph checkpoint id/timestamp remained unchanged across the cancellation
UOW. Its unique schema was dropped and checked absent. No flag transition,
abort-before-start, reauthorized resume, slow-consumer overflow, legacy
WebSocket/checkpoint/retrieval drill, queued read-only status check, or
tenant/provenance/audit preservation assertion ran. Accordingly AG-UI 3.12,
3.16, 8.5 and harden 9.7 remain open.

## 9.7 request-boundary continuation (2026-11-28)

The related AG-UI continuation exercised abort after `RUN_STARTED` but before
the SSE producer task was created, using a fresh disposable schema, the real
checkpointer/service preflight/transcript repository/UOW, and an exact Redis
lock key. It observed no session or checkpoint mutation and no acquired lease,
then verified schema/key cleanup. This request-boundary result does not
exercise flag-on/flag-off rollback, legacy WebSocket completion, queued
read-only status, old-checkpoint hydration/read graph, the legacy retrieval
adapter, or before/after tenant, provenance, audit, and checkpoint comparisons.
Keep task 9.7 open.

## Owner decision — Phase 3 size scope and activation seam (2026-11-28)

The owner corrected the earlier 10 MiB task note for the personal-MVP development scope. The effective `.env.development` value is 52,428,800 bytes (50 MiB), and it remains unchanged. `.env.example` and the general/repository/production `Settings.MAX_UPLOAD_SIZE` default remain 10,485,760 bytes (10 MiB). The settings validator allows up to 67,108,864 bytes (64 MiB). Earlier task prose calling 25 MiB the hard ceiling is stale/inaccurate relative to the current validator. Extraction page/time/model/token/Celery budgets remain independent of the upload cap.

Added `DOCUMENTS_PHASE3_INGESTION_ENABLED`, default false in `Settings` and `.env.example`. The `.env.development` effective value is false by default. When disabled, the registered task returns the document to queued status before worker-resource setup, and Saul refuses warning-bearing ingestion. The setting was enabled only in process-scoped gate runs; no persistent development or production setting was changed.

A bounded synthetic measurement exercised `read_bounded_upload` at the approved 50 MiB development cap. Exactly 52,428,800 synthetic zero bytes were accepted after a bounded 52,428,801-byte read; SHA-256 was `8565a714dca840f8652c5bae9249ab05f5fb5a4f9f13fbe23304b10f68252da2`, elapsed 0.148 seconds. At 52,428,801 bytes the upload was rejected as `FILE_TOO_LARGE`, also after a maximum 52,428,801-byte read (0.030 seconds). This measures the upload boundary only; it does not benchmark full 50 MiB parsing, OCR, extraction, provider cost, or Graphiti publication.

With `ENVIRONMENT=test` and process-scoped `DOCUMENTS_PHASE3_INGESTION_ENABLED=true`, the focused resume/tenant/terminal/readiness/fidelity/I4/extraction suite passed **169/169** (one upstream Graphiti Pydantic deprecation warning). The separate upload-validation and extraction/retrieval-budget group passed **23/23** (same warning). This recertified the relevant 9.8 local controls after the earlier six resume errors; no unauthorized resume or cross-tenant read was observed. `uv run ruff check` and `uv run ruff format --check` passed for the three touched source modules; `ast-grep scan src/` and strict OpenSpec validation passed. `uv run ty check src/` returned 16 diagnostics confined to the concurrent deletion-lifecycle files `src/app/features/documents/adapters/outbound/postgres/deletion_repository.py` and `src/app/features/documents/application/commands/delete_document.py`; no Phase 3 source file was reported. The current test-tree status matches the initial pre-work listing; this continuation created, edited, renamed, or deleted no test file.

### 9.2 — runtime tenant cutover and graph namespace move

The consolidated runtime rehearsal used the explicitly approved development Postgres/Timescale target in unique schema `harden_cutover_17b9b7072de6465a815b8947b68eee54`. Synthetic users were `synth-user-a-bf668377e0e04a59b4006ad2a3a75698` and `synth-user-b-bf668377e0e04a59b4006ad2a3a75698`; their personal tenant IDs were `personal:synth-user-a-bf668377e0e04a59b4006ad2a3a75698` and `personal:synth-user-b-bf668377e0e04a59b4006ad2a3a75698`. Document IDs were `f9444b4a-5acc-4c6d-9397-a31acb4e4855` and `d1241037-a709-4cc0-9719-d8f08f6304ef`. No document content was printed.

Before cutover, the legacy compatibility lookup `get_document_by_user_hash` and tenant-aware `get_document_by_id` returned equivalent authorized data for both rows (2/2). The cross-tenant lookup was denied (1/1). A same-tenant duplicate hash was rejected/deduplicated. The one-write phase used the tenant-aware repository identity for both writes. Final counts: documents=2, chunks=3, personal tenants=2, memberships=2, tenantless documents=0. The migrated-row identity SHA-256 was `5bf7d9c19ec639411a0cdf03e47dab36f17a055eca62d7ab53e2930e0595f694`.

The same synthetic document IDs were exercised against development Neo4j Aura using exact identity-scoped Cypher. Legacy group IDs were the document IDs themselves. Canonical groups were:

- Document `f9444b4a-5acc-4c6d-9397-a31acb4e4855`: `tenant_706572736f6e616c3a73796e74682d757365722d612d6266363638333737653065303461353962343030366164326133613735363938_document_66393434346234612d356163632d346336642d393339372d613331616362346534383535_version_1_contract_30`
- Document `d1241037-a709-4cc0-9719-d8f08f6304ef`: `tenant_706572736f6e616c3a73796e74682d757365722d622d6266363638333737653065303461353962343030366164326133613735363938_document_64313234313033372d613730392d346363302d393731392d643866303866363330346566_version_1_contract_30`

For the first group, exact episode/entity/edge UUIDs were `88c18500-3b9a-43e0-9da3-2c817e66e02d`, `d066a4ec-e158-46e3-aaae-7c17de1e335c`, and `68e59e19-154e-4ba4-9959-c5080edbc41d`. For the second they were `1a533ecd-ebf8-4f28-9a97-e55c5b9dd090`, `f8a0b7b0-3807-40d5-bf7a-052a71c60859`, and `663fcaa7-d6f3-4922-8dab-b2ecbd51647f`. Each legacy group had 2 nodes/1 edge before the move; each canonical group had 2 nodes/1 edge after, with 0 old-group nodes after cutover. Exact tracked nodes and edges were deleted; exact cleanup verification found both synthetic group pairs empty. No broad graph match/delete was used.

Checkpoint thread `synth-thread-bf668377e0e04a59b4006ad2a3a75698` round-tripped through `AsyncPostgresSaver`: saved state version 7 was read and hydrated to version 8; tenant scope was retained and `allowed_doc_ids` retained document `f9444b4a-5acc-4c6d-9397-a31acb4e4855`. State SHA-256 was `aca494bd1b8d817e2915fe79e9838779b14e2b06f3e9b2534fd8fd8333ef07ee`.

The exact disposable schema was dropped and catalog-checked absent. Only the listed synthetic Neo4j node/edge identities were removed, and absence was verified. This is a development synthetic cutover rehearsal, not a production deployment claim.

### 9.3 — queued-worker activation remains open

The registered Celery task signature was exercised via eager/in-process `.apply` with its default-off flag. The current run used task ID `b2aeba47-d790-4641-a430-a1c3cdb1c40d`, synthetic document ID `d6a0c4ff-f911-4919-bcbd-9140e14c7cec`, and tenant `personal:synth-phase3-rollback-e496d1276b904974a9df7cd9803dfc32`; task state was `SUCCESS`, with result `status=queued` and reason `phase3_ingestion_disabled`. The early return happened before worker resources, Redis idempotency keys, Postgres rows, or graph writes were touched, so no cleanup was required. After the 169-test recertification passed, a process-only development settings check observed `DOCUMENTS_PHASE3_INGESTION_ENABLED=true` while retaining the 50 MiB development cap; the subsequent default-off task run proved the flag closes back to queued status. No `.env.development` mutation was made.

The enabled task path was not invoked: after the flag check, the registered task proceeds to the application worker-resource factory and its Postgres/Redis/Graphiti dependencies. A complete host-worker fixture with all dependencies pinned to a disposable schema, exact Redis keys, and the synthetic graph namespace was not established. Therefore this run did not prove persisted warning reasons, visibility before Saul analysis, or an ingestion terminal event for a completed/warning-bearing document. There was no safe broker-backed task run and no enabled eager worker execution against isolated full resources. Keep 9.3 open, keep the flag default false, and do not claim the queued-ingestion acceptance complete.

### 9.6 — final acceptance attempt (2026-11-28; still open)

The source-level deterministic replay harness `/tmp/deletion_resume_harness.py` passed checkpoint-failure replay for graph invalidation, cache purge, idempotency purge, tombstone recording, and completion. Each replay resumed from the first incomplete stage; completed stages were skipped, graph edge identity collection ran once, and completion retries made no external calls. This harness uses synthetic adapters and does not establish persistence or live lifecycle behavior.

A live development Neo4j Aura run used the real `DriverGraphitiEpisodeRemover` against two cryptographically unique tenant/document/version/contract groups. It observed two exact relationship UUIDs, marked both nodes and edges inactive, reactivated both exact identities, purged the two nodes and edges, and verified zero matching artifacts afterward. Counts were 2 nodes, 2 edges, and 2 stable edge identities; the temporary harness recorded only truncated SHA-256 identity fingerprints in its result, and exact cleanup was verified. No broad graph match or delete was used. This establishes the Graphiti adapter's exact group behavior, not the delete/recovery service's Postgres-serialized race behavior.

Read-only Postgres access through the application's normalized connection URL and read-only Aura/Redis connectivity checks succeeded. No Postgres schema or row, Redis key, or object-storage object was created during this attempt. The actual migration 0039 isolated-schema rehearsal recorded above remains the migration evidence. This attempt therefore did not exercise the current repositories or maintenance task against a disposable Postgres lifecycle schema.

Verification: `ruff check src/`, `ty check src/`, `ast-grep scan src/`, and strict OpenSpec validation passed. The replay-focused existing deletion suite reported 8 passed / 6 failed because its legacy tombstone fake has no `latest()` method. The selected ingestion/dedup/Saul-source/two-tenant suite reported 51 passed / 3 failed; those three failures stop in legacy `SimpleDocument` fakes missing the new `deleted_at` attribute. Test-tree status was identical before and after these runs; no test files were changed.

The remaining full acceptance is not established: real repository/service/maintenance execution in an isolated Postgres schema, cross-read invisibility with durable stage data, late-ingestion/delete serialization, failure and checkpoint replay after every stage using real persistence, authorized recovery and its failure compensation, re-upload storage/conflict cleanup, expiry/hard-purge/tombstone-retention execution, and both approval-gate/model-callability proof remain open. Keep 9.6 unchecked and keep real-client and deployment rollout gated.

## 9.3 enabled registered worker-path acceptance (2026-11-28)

The actual registered Celery signature `tasks.documents_ingest` was invoked by
host-native eager `.apply()` with `DOCUMENTS_PHASE3_INGESTION_ENABLED` set only
inside the rehearsal process. The worker used a unique disposable Postgres
schema, a synthetic tenant/document, and an in-memory object store. The 7,272
fixture bytes have SHA-256
`fdcb927a1b83d627b7cbef39c7f7342129b63d92558dbf6a4e5fec7881bed311`. The
approved development upload cap remained 52,428,800 bytes; the independent
50 MiB and cap+1 bounded-read evidence is recorded above. This small fixture
does not benchmark parsing a full-cap document.

The run executed the real registered task wrapper, worker capability owner and
persistent task loop, ingestion graph, `process_document_ingestion`, Postgres
ingestion repository, status transition, and outbox writer. Resources were
bound to the disposable schema and an exact generated task idempotency key. The
document followed the generic path, so its ingestion graph had no Graphiti
service and performed no Neo4j read or write. A local deterministic embedding
function returned 768-dimensional vectors. The optional context-summary model
was a local fake that failed with
`synthetic_context_provider_unavailable`; LangExtract was absent. No external
paid model or object-storage call occurred.

The registered task returned `completed_with_warnings`, with 24 chunks and 24
persisted `CONTEXT_SUMMARY_FAILED` warning entries. The document row persisted
the same quality-warning reason in metadata, the typed extraction state
`knowledge_extraction_failure=unconfigured`, `extraction_incomplete=true`, and
the terminal warning status. Agent Saul's real Postgres content source returned
`completed_with_warnings`, warning count 24, and the warning reason before
preflight translation; flag-on preflight admitted the explicit warning-bearing
state, while flag-off translation held it with warning details. A foreign
tenant's readiness check failed closed.

This rehearsal exposed and fixed two ordinary persistence/readiness gaps
without test edits. The status query aggregates arrays per chunk, while the
readiness adapter expected a flat warning array; it now flattens the returned
JSON shape. The ingestion completion write now stores its computed quality
warning reasons in document metadata as well as chunk rows. Both repairs were
rerun through the registered task acceptance.

Exactly one `tasks.documents_ingest_terminal` outbox row was committed for
document `e44e5225-0253-445b-bb8f-faaf260cbb1d`, event id
`99640c5e-1cc8-5808-9abd-c97ca2abcdbb`, with status
`completed_with_warnings` and the Celery task identity. The row's final status
and outbox fact were read after the worker transaction committed. The
`documents.ingestion.completed_with_warnings_total` metric was emitted once
with safe attributes `surface=ingest_task` and `document_class=generic`.
Persisted extraction-budget use was 0 model calls, 0 input/output tokens, and
$0 estimated cost against configured maxima of 256 calls, 200,000 input tokens,
100,000 output tokens, and $10 per document. The configured wall-clock budget
was 900 seconds. Fidelity reported 24/24 chunks plausible, 48/48 sections
preserved, and OCR unavailable for this text fixture.

The default-off task branch ran before ingestion and returned
`queued`/`phase3_ingestion_disabled`. After the successful worker run, the same
registered task was called flag-off again; it returned queued without changing
the durable `completed_with_warnings` state. Only the exact Redis task key was
checked/deleted and verified absent. The unique schema was dropped and its
catalog absence checked. The synthetic document, chunks, and terminal event
therefore left no Postgres rows. No graph identities were created because this
generic fixture followed the Graphiti-disabled path; no graph namespace was
mutated or available for cross-tenant leakage.

Safe acceptance identifiers: document
`e44e5225-0253-445b-bb8f-faaf260cbb1d`, tenant
`personal:synth-phase3-7e836f4c55664c759999`, task
`50a4c702-7ff5-4f30-999d-2c62c5386dc3`, and outbox event
`99640c5e-1cc8-5808-9abd-c97ca2abcdbb`. Test-tree status matched its captured
pre-acceptance snapshot; no test file was changed.

Final verification after both source repairs: `ruff check src/`, targeted
`ruff format --check`, `ty check src/`, `ast-grep scan src/`, strict OpenSpec
validation, and `git diff --check` all passed. The existing Saul readiness and
document-source suites passed **29/29** under `ENVIRONMENT=test` with the
process-scoped Phase 3 flag enabled. `git status --short -- tests/` compared
byte-for-byte with the pre-acceptance snapshot. CodeGraph sync reported already
up to date. Temporary harness and log files were removed after the evidence was
captured.

### Final integrated Postgres/Aura acceptance (2026-11-28)

The final 9.6 acceptance used temporary harnesses and logs under `/tmp`; no
test file was added or changed. Every database run created a cryptographically
unique schema, asserted `current_schema()` plus ORM schema translation before
touching lifecycle tables, and applied the real 0038 and 0039 migration DDL to
that schema. The primary integration schema
`harden_d96_86d28815932949fa854c` was dropped and its catalog absence verified.
The registered maintenance-task boundary ran separately with schema
`harden_d96_task_7393cf7a70c5491c`; the actual registered Celery task returned
`{"status":"swept","purged":0}` and that schema was also dropped and checked
absent.

The harness used the current SQLAlchemy models and real
`PostgresDocumentDeletionRepository`, `DocumentRepository`,
`PostgresDocumentIngestionRepository`, `DocumentDeletionService`,
`PostgresDocumentContentSource`, `DocumentCommandService`, deletion audit and
tombstone adapters, and maintenance helper. A committed soft delete made the
canonical document, its four chunks, document listing, chunk reads, and Saul
source lookup immediately invisible. The exact graph artifacts became
inactive and the content-free tombstone was written. The live Aura Graphiti
adapter independently passed exact group/edge collection, deactivate,
reactivate, hard purge, and absence checks for the synthetic document/version/
contract identities.

The late-ingestion fence was exercised with real competing Postgres
transactions and row locks. In the writer-first ordering, the writer committed
two chunks and two graph edges before the deletion lock; deletion then
inventoried and inactivated both. In the deletion-first ordering, the locked
deleted row caused the writer to refuse the publication. The final invariant
in each ordering was zero active graph artifacts for the deleted document.

The persisted external-stage replay path injected a successful graph side
effect followed by a database checkpoint failure. The durable row remained
`deleting/canonical_visibility_committed` with four exact graph identities;
the graph was inactive and the checkpoint retry reused those identities. The
recorded recovery counter advanced 0 → 1 → 2 as maintenance resumed the first
incomplete stage, finishing at `deleted/deletion_complete`. Failure injections
also covered cache failure, deadline expiry, database recovery failure, and
activation failure. None exposed active graph data behind a deleted canonical
row. When a closed Neo4j driver raised a raw `DriverError` outside the
adapter's typed exception boundary, Postgres stayed visible in a resumable
`recovering` state and the graph stayed inactive; an admin retry restored the
exact graph successfully. The driver exception type is an adapter-boundary
limitation, but the durable compensation/reconciliation invariant held.

Recovery authorization rejected a non-admin and a wrong-tenant caller. An
authorized recovery restored the source, four chunks, and versions 1–2 before
graph activation, then returned `already_recovered` on repetition. Cache and
idempotency records were not restored. The four approval-setting combinations
passed their expected allow/deny outcomes, and the current 10-entry model
registry contained no callable delete/recover tool. The real registered
`documents.deletion_expiry_sweep` task was invoked; its scoped wrapper reached
the maintenance helper and returned the expected empty-sweep result.

The upload cases used the current command service and repository path. A
same-tenant hash matching a soft-deleted row failed before storage was called;
the same synthetic payload for another tenant was accepted. A post-storage
unique-key race caused cleanup of the newly uploaded exact object. Expiry
selected only completed deleted rows, reconciled a transitional row, purged
exact graph/object artifacts, and was idempotent on repetition (the second
purge returned zero). Two documents were hard-purged in the primary synthetic
maintenance run; five content-free tombstones were removed only after their
retention policy elapsed. Cache and idempotency entries were removed by exact
identity, never by a broad Redis scan.

Because configured R2 and Redis providers were reachable, a second schema
`harden_d96_r2_946d606604fa492a` repeated the upload and expiry boundary against
the real `StorageService`/R2 bucket and real Redis client. R2 access verification
passed. The deleted-hash duplicate did not call `PutObject`, the cross-tenant
upload succeeded, maintenance removed its exact expired object, and the
post-storage conflict object's exact key was absent after service cleanup.
Redis used four synthetic allowlisted lifecycle keys plus one unrelated
synthetic cache sentinel. The real maintenance adapters removed only the
allowlisted keys, retained the sentinel, and returned zero on repeat purge; the
schema was dropped and absence verified. The bounded Redis boundary exposed
only the known synthetic key set to the helper and rejected any attempted
delete/member operation outside that set. This adds provider-backed evidence
without introducing a key scan or touching unrelated tenant data.

The primary safe checkpoint timeline recorded a graph-stage hash prefix
`301accd6a417`; the final R2 upload probe recorded payload-hash prefix
`78c9acbf4c6a`. These are synthetic evidence identifiers, not content. Counts
at the replay checkpoint were four persisted graph identities, four hidden
chunks, and recovery counter 0; after retries the state was complete with
counter 2. In the late-writer case the inventory contained two chunks and two
edges. All exact schemas and Aura identities from these probes were removed and
absence verified. An earlier exploratory repeat was stopped before its
acceptance assertions completed; its finally block verified its two Aura
contexts absent and its isolated schema
`harden_d96_60bb0d5feed24664ac9e` absent. It is not counted as a passing run.

Static and strict checks passed: `uv run ruff check src/`,
`uv run ruff format --check src/`, `uv run ty check src/`, `ast-grep scan src/`,
`openspec validate harden-agent-saul-evidence-pipeline --strict`, and
`git diff --check`. The focused existing suites reported 66 passed and 9
failures. The six deletion machinery failures are legacy `_FakeTombstones`
fixtures without the newly required `.latest()` method; the three dedup
failures are legacy `SimpleDocument` fixtures without `deleted_at`. No test
file was changed, per the acceptance constraint. A before/after test-tree
snapshot comparison was byte-identical. These fixture failures are recorded
as verification limitations rather than lifecycle acceptance failures; the
real repositories and services passed the equivalent integrated paths above.

Synthetic lifecycle acceptance for 9.6 is complete. Legal/security approval,
real-client data, deployment rollout, and production readiness remain gated;
no production or real-client data was used.

## 9.7 complete guarded rollback acceptance (2026-11-28)

The guarded development-only rollout utility completed its rollback and legacy
compatibility scenarios in a cryptographically unique PostgreSQL schema with
exact Redis lock identities. The run rebuilt the application with the console
flag enabled and disabled. With the flag disabled, all seven console and AG-UI
HTTP surfaces returned 404, while the legacy WebSocket transport completed its
projection and released its lease. The only durable mutations were the new
synthetic WebSocket session, transcript messages, and checkpoints expected from
that completed run; the pre-existing synthetic rows remained unchanged.

The schema-scoped hardening probe read and hydrated a version-7 checkpoint into
the current state, exercised the legacy retrieval adapter against its exact
synthetic chunk, and observed the queued document as `not_ready`. Service
preflight refused that queued document without mutating it. Before/after hashes
and counts preserved the synthetic tenant sessions, transcript provenance,
audit fact, chunk provenance, queued-document row, checkpoint migrations, and
checkpoint writes. Only the deliberately created synthetic checkpoint and its
blob were added by the compatibility read.

Every scenario reported success. Cleanup closed the checkpointer, ORM engine,
Redis client, and SSE sink; all scenario leases were released; the exact Redis
key and disposable PostgreSQL schema were verified absent. The acceptance used
synthetic development data only and did not authorize a production rollout or
real-client data.
