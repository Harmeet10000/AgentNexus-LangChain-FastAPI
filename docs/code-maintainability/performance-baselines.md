# Performance baselines and regression gate

This is the maintained home for performance evidence in this repository. It replaces the scratch material that used to sit in `tests/performance/`: `todo.md` (an 811-line mixed checklist of historical tasks) and `hidden_info.md` (a 48 KB grab-bag of security, architecture and performance notes). Their durable findings are accounted for below; the files were retired under issue #115. The original raw `EXPLAIN` captures are preserved in [performance-evidence/explain-13/](performance-evidence/explain-13/).

## Retrieval query-plan findings

These were captured with `EXPLAIN (ANALYZE, BUFFERS)` against a scratch corpus (`scratch-user-00`, roughly 44k chunks) on PostgreSQL/pgvector with `vector`, `pg_trgm` and `pg_textsearch` installed. They are historical measurements on a scratch dataset, not a production SLA.

| Operation | Execution time | Shared buffers | Plan shape and finding |
| --- | --- | --- | --- |
| `vector_search` | 120.99 ms | 27,673 hits | `Index Scan chunks_embedding_idx` feeding an `Incremental Sort`. 596 rows were removed by the `user_id` filter *after* the ANN scan, so tenant filtering is post-filter and wastes index work on shared corpora. |
| `trigram_search` | 6,207.32 ms | 6,675 hits | Bitmap index scan returned 44,556 candidates; 43,956 were removed at recheck across 6,375 heap blocks. At the recorded `similarity >= 0.1` threshold the trigram index is barely selective for phrase queries. This is the dominant latency in the hybrid stack. |
| `bm25_search__default_cost` | 22.06 ms | 25,979 hits | `Index Scan chunks_bm25_idx` + `Incremental Sort`. |
| `bm25_search__sort_off` | 21.57 ms | 25,979 hits | Same statement with `SET LOCAL enable_sort = off`. The plan is identical and the delta is about 2%; the planner already chooses incremental sort because of `ORDER BY` + `LIMIT`. Do not adopt the session GUC. |
| `legal_rrf_search` | 0.375 ms | 12 hits | The `candidate_chunks` CTE returned zero rows. A nonempty run is needed to measure fusion cost. |

The actionable consequence is that a database-backed benchmark is still owed for trigram candidate generation; it needs Postgres plus extensions and therefore cannot be part of a service-free gate. The stable, service-free proxy chosen here is the fusion core, because it is shared by every retrieval surface (document queries, the search service, the legal corpus and the evaluation harness).

## Other durable findings migrated from the scratch notes

These were mixed into the old notes alongside material that was already implemented or duplicated elsewhere. Kept because they change how we operate the retrieval stack:

- `pg_textsearch` BM25 IDF is corpus-wide. Score thresholds are not comparable as the corpus grows, even though ordinal RRF ranks stay stable. Keep relevance thresholds in configuration, never hard-coded in application paths.
- Use explicit `to_bm25query(:text, 'chunks_bm25_idx')` in raw SQLAlchemy queries. Implicit `<@>` detection is unreliable when the planner cannot see the index at parse time.
- `work_mem` is charged per sort node per query, not per connection. Worst-case RAM is `work_mem × connections × concurrent sort nodes`; keep the global value conservative and raise it with `SET LOCAL` only inside the query that needs it.
- An already-created `boto3` client is generally safe to share across threads. Treat client metadata as read-only and review custom Botocore event hooks for thread safety before sharing a client. [Boto3 threading guidance](https://docs.aws.amazon.com/boto3/latest/guide/clients.html#multithreading-or-multiprocessing-with-clients).
- MongoDB TTL indexes amortize cleanup in the storage engine; a Celery sweep competes for writes and can fall behind.
- `fastapi-limiter` is a fixed-window counter (`INCR` + `EXPIRE`), not a sliding window. Bursts can straddle a window boundary; this matters for auth endpoints.
- Strict structured-output schemas raise time to first token because the provider warms a grammar-constrained state machine. Treat `strict=True` as a latency decision, not a free correctness flag.
- RRF is a static combiner. The implementation already accepts per-leg `weights`; query-shape-dependent weighting is a tuning decision, not a reason to fork the fusion function.

Not adopted: the old note that a Redis-backed circuit breaker should fail **open** (`ALLOW`) when Redis is down. Current project policy is fail-closed for control-plane authorization checks; the historical advice contradicts audited behaviour and is recorded here only so nobody mistakes it for current guidance. Security-only notes (timing-attack mitigation, `SameSite=Lax` on OAuth state, the `sid` claim, `frozenset(Permission)` for `ADMIN`, the OWASP LLM list) were left to `SECURITY.md` and the architecture decisions rather than duplicated in a performance document.

## In-process regression baseline

### What is measured

`app.capabilities.retrieval.fusion.reciprocal_rank_fusion` — the single hybrid-search fusion implementation. It is pure, synchronous, deterministic, and imports no settings or clients, so the benchmark needs no Postgres, Redis, Neo4j or provider keys.

A companion **reference** function performs the same accumulation, sort and truncation with a plain dict and no Pydantic construction. The gate uses the ratio to reduce machine effects shared by both timings. Fusion constructs Pydantic result models, so hardware or interpreter changes can still shift the ratio. Absolute timings are recorded for diagnosis.

### Environment (recorded, not invented)

- Commit: `b72b74092fad7e9ccb6e015325c403b790f149b0`
- Python: CPython 3.12.13
- Platform: Linux 7.0.0-44-generic, `x86_64`
- Recorded: 2026-11-30T15:06:52+00:00
- Services: none; the benchmark is in-process only

### Method and exact commands

Inputs are built **before** the timed region (Pydantic row construction is 10–50x the fusion arithmetic and would swamp the signal). Each run performs 9 repeats of 400 iterations, timed with `time.perf_counter_ns`, for fusion and for the reference. The run alternates which operation goes first to reduce timing effects tied to execution order. The JSON keeps the order and both per-op timings for each repeat. The report includes the minimum, median, and p95, and the gate uses the minimum.

```bash
uv run python -m tools.operations.performance.rrf_baseline --record  # write a fresh baseline JSON
uv run python -m tools.operations.performance.rrf_baseline --check  # compare current tree to the baseline
make perf-gate                                                       # pytest-wrapped gate (selfcheck + CI)
```

The baseline is committed at [tests/performance/baseline/rrf_fusion.json](../../tests/performance/baseline/rrf_fusion.json). The harness lives at [tools/operations/performance/rrf_baseline.py](../../tools/operations/performance/rrf_baseline.py).

### Measured result and budget

| Statistic (ns/op) | Fusion | Reference |
| --- | --- | --- |
| min | 170,043.57 | 104,437.38 |
| median | 176,876.99 | 108,122.32 |
| p95 | 222,227.30 | 131,374.04 |

Recorded ratio (fusion min / reference min): **1.6282**. Budget multiplier: **4.0**, so the enforced limit is **6.5127**.

Why this budget is defensible: scheduler and GC pauses add elapsed time, so the minimum is less sensitive to those pauses; the reference ratio reduces shared timing differences between this machine and a CI runner; and 4x headroom absorbs interpreter and allocator variance while still failing the deliberate slowdown in the regression test. Median and p95 are recorded as diagnostic context, not gated, because they are the noisy tail. A ratio at or below the limit passes; anything above it fails.

### Refresh and proof

To refresh, re-run `--record` on a clean tree, commit the new JSON **and** the numbers in this document in the same change, then explain the change. Raising the multiplier to make a failing gate pass is not a refresh.

The gate is proven to fail deliberately in two ways, neither requiring a committed sabotage:

```bash
uv run python -m tools.operations.performance.rrf_baseline --check --budget-multiplier 0.01
# ratio=... limit=0.016 status=REGRESSION, exit 1
```

`tests/performance/test_rrf_baseline.py` also injects a 2000x-slowed fusion and asserts the gate fails, plus an injected clock that makes the statistics deterministic. The test file is collected by the normal `uv run pytest` run and by `make perf-gate`; `make selfcheck` and CI call that same target.

## Retired scratch files

- `tests/performance/todo.md` — historical DONE/DELAYED/ABANDONED checklist. No actionable performance work; the surviving items are tracked in the project's issue tracker or OpenSpec ledgers.
- `tests/performance/hidden_info.md` — mixed security/architecture notes. Durable operational findings were migrated above; the rest duplicated existing security and ADR material.

`tests/performance/README.md` points future contributors here so the directory no longer looks like an unmaintained test category.
