# Deletion lifecycle final acceptance — 2026-11-28

## Result

The integrated live acceptance completed successfully against a unique disposable Postgres schema and exact synthetic Neo4j Aura artifacts. The registered expiry task also completed through the real Postgres/Graphiti adapters. No source files or tests were changed during this acceptance.

Do **not** mark OpenSpec task 9.6 complete yet. The functional acceptance scenarios passed, but the focused existing pytest run has six failures in a deletion test double that lacks the new `latest()` tombstone API, and the full `uv run ty check` command reports 453 repository-wide diagnostics. Source-only type checking passes. The failing tests were not modified because the acceptance constraints prohibit test changes.

## Isolation and cleanup

- Applied migrations `0038` and `0039` in a randomly named schema. Every migration and lifecycle session asserted `current_schema()` and `current_schemas(false)` contained only that schema.
- Used only generated synthetic tenant, user, actor, document, version, content, object URIs, audit facts, graph groups, nodes, and edge UUIDs. No configured credentials were printed.
- Used real Postgres models and repositories, `DocumentDeletionService`, `DocumentCommandService`, `PostgresDocumentContentSource`, the audit tombstone adapter, the registered maintenance task, and the real `DriverGraphitiEpisodeRemover` against Aura.
- Used in-memory deterministic storage, cache, and idempotency adapters only where those provider services were not needed to prove Postgres/Graphiti lifecycle behavior.
- The harness's `finally` block dropped the disposable schema and verified it was absent. It deleted graph fixtures by exact generated node IDs and group ID and verified exact fixture absence. The final accepted run reported `schema_cleanup=verified_absent` and `graph_cleanup=exact_synthetic_ids`.
- Migration `0039` was also exercised in the previously recorded isolated upgrade/downgrade check. No shared/public/Alembic rows or existing graph groups were targeted.

## Acceptance evidence

| Scenario | Result | Evidence |
|---|---|---|
| Canonical invisibility after soft delete | Passed | Real repository document lookup, retrieval version/contract scope lookup, and Saul `ensure_document`, `fetch_text`, and `fetch_segments` returned no deleted content. Chunk `deleted_at` was set. |
| Late ingestion and deletion lock ordering | Passed | With an ingestion transaction holding the real canonical row lock, deletion waited; after the transaction published the synthetic graph artifact and committed, deletion deactivated the exact node and edge. In the deletion-first ordering, the real graph-write fence refused a later publish. |
| External-stage checkpoint failures and resume | Passed | Checkpoint failures after graph invalidation, cache purge, idempotency purge, tombstone recording, and completion were retried through the real Postgres repository. Each retry completed with the persisted graph edge identity unchanged. The four external-stage retries persisted replay count `1`; the completion-checkpoint retry persisted `0` because it repeated no external effect. |
| Recovery authorization and state restoration | Passed | Non-admin tenant and foreign-tenant admin recovery were denied. In-window admin recovery restored canonical text, the chunk-backed Saul text read and retrieval version scope, and the exact previously inactive graph node/edge. A repeated recovery returned `already_recovered`. The strengthened recovery run also verified active chunk rows/version and zero cache or idempotency purger calls across first and repeated recovery. |
| Recovery failure safety | Passed | A simulated restore transaction failure left `deleted_at` set and the graph inactive. Deadline expiry denied recovery while retaining the deleted state and inactive graph. A simulated activation failure left the row in `recovering`, with the graph inactive; the next admin retry activated the exact graph artifacts and completed recovery. |
| Duplicate upload behavior | Passed | Same-tenant soft-deleted content-hash conflict was returned before storage `put_object`. Foreign-tenant lookup returned not-found without disclosing the document ID. A real Postgres unique-key race after synthetic storage upload caused the service to delete exactly the newly uploaded object URI. |
| Expiry and tombstone maintenance | Passed | Transitional deletion was excluded from expiry candidates until reconciliation. The registered Celery maintenance task reconciled then hard-purged the exact synthetic Postgres row and Aura graph artifacts, retained the hard-purge audit tombstone, expired only the aged synthetic tombstone, and returned zero purges on repeat. The soft-delete audit row was inspected directly and contained empty changes plus only lifecycle metadata. |
| Approval gate and model callability | Passed | All four combinations of policy/legal-security approval were evaluated; only both-true opened the gate. `AgentToolBundle` exposed no delete or recovery tool fields. |

The first complete run finished all rows in this table. A follow-up run added explicit recovery assertions for restored active chunks and no cache/idempotency purger calls; those assertions passed before that run was stopped to avoid overlap with another live acceptance process. Its `finally` cleanup also verified the schema and exact graph fixtures were absent. The other stages were not rerun during that interrupted follow-up; they are supported by the completed full run.

## Static checks and existing tests

- `uv run ruff check src/`: passed.
- `uv run ty check src/`: passed.
- `ast-grep scan src/`: passed.
- `openspec validate harden-agent-saul-evidence-pipeline --strict`: passed.
- `uv run ty check`: failed with 453 diagnostics, primarily under `.ast-grep/fixtures` and `tests/`, including pre-existing unresolved fixture imports and test typing issues. No deletion source diagnostic was reported by the source-only command.
- Focused pytest over deletion machinery, Saul document source, and document status: 52 passed, 6 failed. All six failures are in `tests/unit/features/documents/test_delete_document_machinery.py`; the existing `_FakeTombstones` does not implement `latest()`, which the updated deletion service now calls. The adjacent Saul source and document status tests passed. No test file was edited.
- The repository's test tree was not modified by this acceptance.

## Remaining action before task 9.6 can be checked

Refresh the stale deletion unit fake or otherwise reconcile that test/API mismatch under an explicitly permitted test-change scope, then rerun the focused tests and the repository's chosen strict type gate. Until those checks are green, task 9.6 remains open even though the live Postgres/Graphiti lifecycle scenarios above passed.
