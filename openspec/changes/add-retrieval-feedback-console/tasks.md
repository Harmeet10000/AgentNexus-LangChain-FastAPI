# Tasks: add-retrieval-feedback-console

## 1. Persistence and legacy compatibility

- [x] 1.1 Add the narrow tenant-scoped feedback queue/idempotency persistence fields and constraints, with a total-order index for `(tenant_id, captured_at, signal_id)` and uniqueness for one terminal review per signal.
      Implements: `retrieval-feedback-loop` / Pending feedback is queryable; Concurrent reviewer decisions preserve the first decision · Channel: none (synchronous persistence)
      verify: `uv run pytest tests/unit/features/audit/test_feedback_queue_persistence.py -q` — tenant, ordering, and unique-decision constraints pass
- [x] 1.2 Backfill queue state from legacy capture/review audit facts using existing signal IDs, tenant metadata, and audit timestamps; leave missing legacy idempotency keys unset and add deterministic reconciliation.
      Implements: `retrieval-feedback-loop` / Legacy captures remain discoverable; `FeedbackSignalCaptured` becomes visible; `FeedbackReviewRecorded` removes the signal · Channel: none (synchronous audit facts)
      verify: `uv run pytest tests/integration/features/documents/test_retrieval_feedback_projection.py -m integration -q` — migration backfill and repeated reconciliation preserve audit identity without projecting capture content

## 2. Capture idempotency and immutable review

- [x] 2.1 Extend capture DTO/service behavior with optional scoped idempotency keys and request fingerprints; same-key/same-payload retries return the original signal and mismatched reuse conflicts.
      Implements: `retrieval-feedback-loop` / A capture retry reuses its idempotency key; `retrieval-feedback-console` / Capture response is interrupted
      verify: `uv run pytest tests/unit/features/documents/test_retrieval_feedback_idempotency.py -q` — replay returns one signal and changed-payload reuse conflicts
- [x] 2.2 Make promotion/rejection first-writer-wins at the persistence transaction boundary, always retain reviewer reason/provenance, and preserve duplicate-decision conflict behavior.
      Implements: `retrieval-feedback-loop` / Concurrent reviewer decisions preserve the first decision; A review decision records its actor and reason; `retrieval-feedback-console` / Another reviewer wins a concurrent decision
      verify: `uv run pytest tests/integration/features/documents/test_retrieval_feedback_projection.py -m integration -q` — concurrent decisions commit exactly one immutable winner

## 3. Tenant queue read model and HTTP surface

- [x] 3.1 Implement the bounded queue query with filters applied before keyset pagination, UTC-normalized date ranges, total order `(captured_at, signal_id)`, filter/tenant-bound versioned cursors, and a maximum page size of 100.
      Implements: `retrieval-feedback-loop` / Queue filters and cursors remain deterministic; A cursor cannot widen tenant or filter scope; `retrieval-feedback-console` / Reviewer refreshes during concurrent queue changes
      verify: `uv run pytest tests/unit/features/documents/test_retrieval_feedback_queue_query.py -q` — stable cursor pages, filters, page bound, and cursor mismatch cases pass
- [x] 3.2 Add the reviewer-authorized queue HTTP route and strict DTOs; derive tenant from live authorization, return only allowed capture fields, enforce per-tenant rate limits, and keep reviewer decisions compatible. Capture now requires signed served-result context.
      Implements: `retrieval-feedback-loop` / A reviewer lists pending signals within the selected tenant; `retrieval-feedback-console` / Reviewer browses a pending queue; Unauthenticated or non-reviewer access is denied
      verify: `uv run pytest tests/unit/features/documents/api/test_retrieval_feedback_queue_http.py tests/unit/features/documents/test_retrieval_feedback_queue_query.py tests/unit/features/documents/test_retrieval_feedback_idempotency.py -q` — envelope, authorization, DTO bounds, cursor scope, and content boundary pass
- [x] 3.3 Add `RETRIEVAL_FEEDBACK_CONSOLE_ENABLED` defaulting false and gate the new queue/status route, static route, result-context issuance, and context capture; reviewer decisions remain available to current callers.
      Implements: `retrieval-feedback-console` / Feature flag is off
      verify: `uv run pytest tests/unit/test_retrieval_feedback_console_flag.py -q` — flag-off hides new surfaces and preserves existing feedback routes

## 4. Evaluation refresh projection

- [x] 4.1 Add an explicit versioned refresh/export entry point that projects valid promoted facts into a new frozen golden-set input, deduplicates stable case IDs, and leaves the checked-in source set and production gates unchanged.
      Implements: `retrieval-feedback-loop` / `PromotedFeedbackProjected` adds a deterministic candidate; Rejected and unreviewed signals do not enter the evaluation input; An engineer-promoted case remains pending legal SME review
      verify: `uv run pytest tests/unit/capabilities/ai/evaluation/test_retrieval_feedback_refresh.py -q` — only promotions appear, source set is unchanged, provenance is stable, and legal SME status remains pending

## 5. Same-origin console workflow

- [x] 5.1 Add accept/reject/citation-clicked controls to authorized search results with a server-issued, expiring result context, one stable idempotency key per action, in-flight single-submit behavior, and explicit success/retryable/terminal states.
      Implements: `retrieval-feedback-console` / User captures an answer signal; User records citation interaction; Capture response is interrupted
      verify: Implemented path: search response issues tenant/user-bound HMAC context from exact served IDs; capture resolves only signed fields and rechecks live authorization; console retries reuse the action key. Manual browser walkthrough remains tracked in 6.3.
- [x] 5.2 Add the retrieval reviewer route in the existing console shell with status/kind/date filters, bounded cursor paging, content-bounded item detail, typed promotion/rejection forms, required reason capture, and explicit conflict handling.
      Implements: `retrieval-feedback-console` / Reviewer browses a pending queue; Reviewer promotes a pending signal; Reviewer rejects a pending signal; Another reviewer wins a concurrent decision
      verify: Record a manual scripted walkthrough: queue and typed decisions preserve selection and surface success/conflict correctly.
- [x] 5.3 Enforce same-origin Origin plus the existing console custom CSRF marker on mutations, show routes only to live reviewers, clear in-memory tenant data on logout/switch, and add keyboard/assistive states with content-redacted telemetry.
      Implements: `retrieval-feedback-console` / Cross-origin mutation lacks valid CSRF proof; Client attempts cross-tenant access; Reviewer uses the console with keyboard and assistive technology; Redacted telemetry records a queue or decision outcome
      verify: Preserve existing backend security evidence; record a manual keyboard/accessibility walkthrough and verify telemetry contains no feedback content.
      status: accepted on 2026-11-29 (UTC). Live reviewer/viewer/cross-tenant probes (200/403/403) and missing/mismatched-origin 403 evidence retained; browser walkthrough observed keyboard operation, programmatic `status`/`alert`/focus states, real-membership tenant memory clearing, and zero query/answer/evidence sentinels in emitted logs. The accessibility tree verifies programmatic exposure, not a live screen reader; the exact unsatisfied screen-reader clause is recorded in `static-acceptance.md`.
- [x] 5.4 Keep feedback routes and console state independent from Agent Saul run, transcript, interrupt, and resume state; prove the UI submits decisions solely by `signal_id`.
      Implements: `retrieval-feedback-console` / Retrieval review is independent of Agent Saul interrupts
      verify: Record a manual boundary walkthrough confirming feedback interactions require no AG-UI IDs or Agent Saul commands.

## 6. Rollout and acceptance gates

- [x] 6.1 Add operational documentation and a rollback drill covering migration/backfill reconciliation, feature flag off, retained audit facts, and unchanged contextual-preamble/section-hydration defaults.
      Implements: `retrieval-feedback-console` / Feature flag is off; `retrieval-feedback-loop` / Rejected and unreviewed signals do not enter the evaluation input
      verify: `uv run pytest tests/integration/features/documents/test_retrieval_feedback_console_rollback.py -q` — flag-off removes new surface, preserves existing routes/data, and does not change retrieval defaults
- [x] 6.2 Record API/evaluation acceptance evidence for tenant isolation, legacy reads, capture retries, review races, queue ordering and filtering, content redaction, and frozen candidate export, using existing backend evidence and a manual scripted walkthrough; do not add tests.
      Implements: all `retrieval-feedback-loop` queue/capture/review/evaluation requirements
      verify: Existing backend acceptance evidence is reviewed and the documented manual walkthrough record covers any remaining operator-visible behavior.
- [x] 6.3 Record the manual browser acceptance walkthrough for capture, retry after uncertain response, queue paging/filtering, promotion/rejection, reviewer conflict, keyboard use, tenant switch, and flag-off behavior; do not create automated browser or component tests.
      Implements: all `retrieval-feedback-console` requirements
      verify: A dated walkthrough record captures the operator journeys and outcomes against deterministic fixture data.
      status: accepted on 2026-11-29 (UTC). Dated T3 Preview record in `static-acceptance.md` covers capture, lost-response retry with same key, citation, 50+2 paging, Accepted/Rejected filters, typed promotion/rejection receipts, first-writer 409 with persistent focused/dismissible alert, keyboard-only decisions, real membership switching with in-memory clearing, flag-off 404/disabled notice, and content-free telemetry. No automated browser or component test was added; exact fixtures were cleaned up.
- [x] 6.4 Run static implementation gates for changed backend/frontend surfaces and review existing backend test evidence; do not run a test command for this task.
      Implements: all requirements
      verify: `uv run ruff check apps/api/src/ && uv run ty check apps/api/src/ && ast-grep scan apps/api/src/`; frontend uses `bun check --threads 4`, `bun run lint`, `bun fmt --check`, `bun run build`, `bun audit --audit-level=high`, `bun dedupe --check`, and `bun prune --check`. Existing backend test evidence is preserved as historical evidence, not rerun here. Bun 1.4.4 has no native `bun lint` command, so ESLint remains pinned for that gate.
      status: accepted on 2026-11-28. Repo-wide Ruff, formatting, Ty, and ast-grep gates passed; all Bun 1.4.4 gates passed; strict OpenSpec validation, YAML/OpenAPI parsing, scoped diff hygiene, and CodeGraph freshness passed. Existing backend test evidence remains historical and no test command was run. The single moderate dev-only minimatch advisory remains below the configured high audit threshold and is documented in `static-acceptance.md`.
- [x] 6.5 Validate the complete change strictly before archive.
      Implements: all requirements and scenarios
      verify: `openspec validate add-retrieval-feedback-console --type change --strict` — all deltas pass, exit 0

## Task Dependency Graph

- **Wave 1 — persistence foundation:** 1.1
- **Wave 2 — compatibility and atomic writes:** 1.2, 2.1, 2.2
- **Wave 3 — independent queue, flag, and evaluation work:** 3.1, 3.3, 4.1
- **Wave 4 — queue HTTP surface:** 3.2
- **Wave 5 — capture and reviewer UI:** 5.1, 5.2
- **Wave 6 — cross-cutting UI security and separation gates:** 5.3, 5.4
- **Wave 7 — rollout documentation and acceptance coverage:** 6.1, 6.2, 6.3
- **Wave 8 — final code and spec gates:** 6.4, 6.5
- **Wave 9 — Bun 1.4.4 frontend toolchain:** frozen Bun install, built-in typecheck/lint/format, static build, audit/lock hygiene, and cache reproducibility gates are shared with the AG-UI console change.
