# LIVE Measurement Run — Runbook

Everything needed to resume the live measurement run without re-deriving anything.
Last updated: 2026-11-09.

## Stack start (canonical commands)

| Process | Command | Notes |
|---|---|---|
| API | `cd /home/harmeet/Desktop/Projects/langchain-fastapi-production && nohup make backend BACKEND_HOST=127.0.0.1 > /tmp/uvicorn.log 2>&1 &` | `make backend` starts local Uvicorn; override `BACKEND_HOST` to bind only to localhost. Boot takes **6–7 min** (heavy import graph + cloud connects). Log: `/tmp/uvicorn.log`. |
| Worker | `cd /home/harmeet/Desktop/Projects/langchain-fastapi-production && nohup make celery > /tmp/celery_worker.log 2>&1 &` | `make celery` = `uv run worker --role default --loglevel=info`. Do NOT pass `--concurrency` (the worker entrypoint owns it — duplicate flag errors). Log: `/tmp/celery_worker.log`. |
| Beat (optional) | `make celery-beat` | Not needed for ingestion. |

Verify readiness: `curl http://127.0.0.1:5000/health` → **200** (it is `/health`, NOT
`/api/v1/health` — that 404s). The app serves requests before the log shows readiness.

## Credentials

- File: `.testing-credentials.json` (**gitignored**) — email, password, user_id,
  cookies for the testing principal `testing@live-measurement.dev`
  (user_id `6af208ec501517bb55b81c8b`, tenant `personal:<user_id>`).
- Regenerate: boot the API, then `uv run python tools/operations/live_measurement/testing_user.py`
  (idempotent; register tolerates 409/429; verification is seeded via Mongo
  `verification_token_hash` then flipped through the real `/auth/verify-email`).
- Provision approved named personas only with an explicit dev/test guard, for
  example `ENVIRONMENT=development uv run python
  tools/operations/live_measurement/testing_user.py --persona viewer
  --i-understand-dev-only` and the same command with `--persona cross_tenant`.
  Both are ordinary verified `UserRole.USER` accounts: `viewer` is a test label
  for the non-admin user contract, and `cross_tenant` is a second personal
  tenant used to verify isolation. The `reviewer` persona is also an ordinary
  verified `UserRole.USER`; the guarded flow grants only
  `LegalRole.REVIEWER` to its personal-tenant SQL membership using the existing
  membership role setter. The grant is idempotent, and partial registry-write
  failure rolls back only that revision's grant. The generated password,
  identity, cookies, and expiry stay in the mode-0600
  `.testing-credentials.json`; call `ensure_test_session("viewer")`,
  `ensure_test_session("cross_tenant")`, or `ensure_test_session("reviewer")`
  before authenticated drivers.

## Rate limits (live API)

- register 3/60s · login 5/60s · **document upload 3/300s** — the ingest driver
  (`tools/operations/live_measurement/ingest_corpus.py`) bypasses the HTTP limiter by calling
  the production `DocumentCommandService.upload_document` in-process (still enqueues
  the real Celery task on CloudAMQP).

## Configuration changes made for the run (data-informed)

- `.env.development` `MAX_UPLOAD_SIZE=52428800` (50 MiB) — SRC-04 is 37 MB; the
  harden-2.4 10 MiB limit predated corpus measurement. This is the 2.4 feedback loop.

## Known gotchas

- **Transient Timescale LISTEN timeout kills the app**: the outbox/revocation
  LISTEN keepalive (`SELECT 1`, 1.0s budget) timed out once → graceful full
  shutdown at ~12 min uptime. Restart and proceed promptly; do not leave the API
  idle. (Resilience finding — record against harden.)
- `ruff format` sweeps reformat concurrent sessions' in-flight files — avoid
  tree-wide format; format touched files only.
- Golden chunk ids are a **corpus convention** (`SRC-04:p3:c01` — page-text blocks
  per `evals/golden/legal_retrieval_v2.CHUNKING.md`), NOT production chunk ids.
  Live scoring maps retrieved chunks → convention ids by text containment.
- Ingestion skip list: SRC-05/SRC-06 (originals intentionally not in-repo; zero
  golden rows reference them).
- Mapping file: `.live-ingestion-mapping.json` (source_id → doc_id/status) —
  written by the ingest driver, read by the scoring runner.

## Run artifacts

- Ingest driver: `tools/operations/live_measurement/ingest_corpus.py`
- Testing user: `tools/operations/live_measurement/testing_user.py`
- Reports land in `evals/reports/live_*.json`

## AG-UI browser acceptance fixtures

`tools/operations/live_measurement/agui_browser_fixtures.py` is the guarded
fixture seam for browser acceptance on the local development/test database.
It refuses to run outside `ENVIRONMENT=development` or `ENVIRONMENT=test`,
and also requires `--i-understand-dev-only`. The seed is one transaction and
uses only user/tenant IDs from `.testing-credentials.json`; it creates the
fixed `agui_accept_syn_01_v1` synthetic team tenant, ready document/chunk
evidence using the registered `SYN-01` source ID, and bounded transcript
history. Before seeding, it verifies that `SYN-01` is registered in
`fixtures.deterministic_source_ids`, that the acquisition record marks it
synthetic-owned, and that the source artifact hash still matches. Stable row
IDs derive from this source identity and fixture labels. Reuse the namespace
only after exact cleanup: seeding refuses an existing manifest or existing
derived row identities and does not resume or clean a collision. Its private
mode-0600 manifest records exact fixture IDs before commit. It does not call
hosted models or create object-store or vector-provider identities by default.
The optional `--include-graphiti-edge --graphiti-target development` path adds
one typed `DEFINES` episode to the root team document's canonical tenant,
document, version, and contract group. It requires both the explicit target
selection and the configured `ENVIRONMENT=development`, checks the deterministic
episode UUID is absent, and writes with Graphiti's `EpisodicNode.save` primitive
without extraction or embeddings. The private manifest binds cleanup to a
fingerprint of the configured Neo4j URI/database and records the exact UUID,
group ID, and source metadata before writing.

Seed with `ENVIRONMENT=development uv run python
tools/operations/live_measurement/agui_browser_fixtures.py seed
--i-understand-dev-only`; clean with the same command and `cleanup`. Keep the
manifest path returned by the runner until cleanup succeeds. Cleanup deletes
only the manifest's rows, exact thread checkpoint IDs, and exact Redis lease
keys. For a Graphiti-enabled seed, pass `--graphiti-target development` to
cleanup; it deletes and verifies absence of only the manifest's exact episode
UUID plus group and source metadata predicates. Preserve the original database
baseline and the mode-0600 identity registry.

For browser streaming, `tools/operations/live_measurement/agui_browser_server.py`
is a separate guarded local launcher. It wraps the normal FastAPI lifespan and
replaces only the in-memory Agent Saul graph with the deterministic acceptance
graph; HTTP auth, document scope/readiness, transcript persistence, checkpoint,
Redis lease, and SSE remain on production paths. It has no production setting
or endpoint and refuses to launch without the same explicit dev-only
acknowledgment.

The guarded ASGI bridge records each successful API-generated session
`thread_id` in the same private manifest before forwarding the response to the
browser. If a session request loses its response during commit, first perform a
read-only query scoped to the exact fixture tenant and principal, identify one
unambiguous newly created session, then add that exact API-generated or
authoritatively recovered ID with `ENVIRONMENT=development uv run python
tools/operations/live_measurement/agui_browser_fixtures.py track-session
--i-understand-dev-only --manifest /tmp/agui_browser_fixture_manifest.json
--session-id <uuid>`. Do not guess an ID or track a user session. Exact cleanup
includes these application-created session IDs even when no run or SSE phase
began.

## Flags (all default-off in apps/api/src/app/config/settings.py — restore after runs)

- `DOCUMENTS_CONTEXTUAL_PREAMBLE_ENABLED` (G2)
- `DOCUMENTS_SECTION_HYDRATION_ENABLED` (G5)
- `DOCUMENTS_GRAPHITI_FUSION_ENABLED` (G4)

## Ingestion facts (learned 2026-11-10)

- **TWO workers are required**: `make celery` (default queue) AND `make celery-ingestion`
  (the ingestion dispatches to `CELERY_INGESTION_QUEUE` — the default worker never sees it).
- `DocumentUploadResponse.doc_id` IS the document row id (both the fresh and the
  duplicate path return `document.id`; fresh uploads answer `task_id=None` because the
  command service queues before any extraction runs). The old "job id / hash remap"
  claim was wrong (Greptile wave-3 finding): `.live-ingestion-mapping.json` maps
  source_id → doc_id directly and needs NO manual hash remapping step.
- The object key is `<sha256>.<ext>` — friendly filenames are not preserved.
- Statuses: received → processing → parsed → stored_postgres → completed(_with_warnings)/failed.

## Ingestion failure finding (2026-11-11)

12/15 corpus documents terminally FAILED at extraction (`extraction_incomplete: true`),
sources: SRC-03/04/07/13/14/15/16 + SYN-01..05 (mixed formats AND sizes — the tiny .txt
SYN fixtures failed too, so this is systematic, not size-related). Succeeded: SRC-01,
SRC-02, SRC-12. Diagnosability gap: NO tracebacks in either worker's log — the
extraction failures left no worker-log trace, only the document status flag. A harden
task should make extraction failures persist a typed reason on the document record.
Retry hypothesis (unconfirmed): Gemini rate limits during the 15-doc burst; Celery
autoretry exhausted. Rerun the driver when resuming (content-hash duplicates skip).

## ROOT CAUSE of the 12/15 ingestion failures (2026-11-10)

**Gemini free-tier daily embedding quota exhausted** — 1000 embed-content
requests/day on `gemini-embedding-2`; the 15-document ingestion burst + Celery
autoretries burned it. Quota resets ~12h from first 429 (2026-11-10 ~09:00 UTC).

**Resume procedure (zero code changes needed):**
1. Ensure API + `make celery` + `make celery-ingestion` are running (RUNBOOK top).
2. `uv run python tools/operations/live_measurement/ingest_corpus.py` — idempotent; each
   artifact now commits BEFORE its mapping entry is written, and already-mapped
   sources skip only on a successful terminal status (failed/parked documents
   report `retry-needed` — re-drive them with
   `tools/operations/live_measurement/reingest_failed_inprocess.py`, which now also
   includes terminal `failed` rows).
3. `uv run python tools/operations/live_measurement/live_score.py` — branch modes via
   `LIVE_BRANCH`: `bm25` / `trigram` / `vector` / `bm25_rerank` / `vector_rerank`
   dispatch exactly the requested branch (a text-only run makes no hosted
   rerank or embedding calls); `LIVE_BRANCH=comparison` (default) runs the
   full three-pass report.
4. G2 comparisons per the task plan. NOTE: this runner measures single search
   legs, NOT the served LangGraph path — `DOCUMENTS_GRAPHITI_FUSION_ENABLED`
   (G4) and `DOCUMENTS_SECTION_HYDRATION_ENABLED` (G5) cannot affect it, so
   the G4/G5 comparisons need the served path, not this script (the reports
   record this scope explicitly).

Provider note: switching embeddings to OpenAI is NOT viable without a schema
change — `chunks.embedding` is vector(768) and no OpenAI model emits 768 dims;
mixed-provider vectors are meaningless. The quota reset is the path.

## OOM root cause (2026-11-11, user-confirmed)

The worker/driver deaths were the **kernel OOM killer under memory pressure**
(7.5 GiB machine; swap hit 5 GiB). The in-process driver runs Docling on the
37 MB SRC-04 inside its own process — peak RSS is several GB. Mitigations for
the driver run: stop uvicorn and the default worker first (the in-process path
needs neither); run the driver alone. Production note: the worker profiles
already carry --max-memory-per-child (child recycling); the API-side idle
LISTEN shutdown after the Postgres drop was the same pressure event.

## Subagent tooling directive (standing)

Every subagent working in this repo MUST use CodeGraph for symbol, concept, and
relationship searches; use `rg` for literal-string discovery and `ast-grep` for
structural patterns. Include this directive in every subagent prompt:
"Use CodeGraph for symbol/concept/relationship searches, rg for literal-string
discovery, and ast-grep for structural patterns."
