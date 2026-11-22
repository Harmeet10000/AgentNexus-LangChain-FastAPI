# DDD / Hexagonal / CQRS Refactor — Implementation Plan

Status: **v6 - source complete and fully verified**
Date: 2026-11-22
Branch: `wip/documents-deletion` at `ca002e1b`
Scope: `src/app/` feature slices + platform/capability runtime; no product behaviour change.

---

## 0. Historical baseline (measured after parking WIP)

The in-flight `documents` work was moved to `wip/documents-deletion` (commit
preserved). `main` was the reference baseline when this plan began. These
results are historical and do not verify current HEAD `ca002e1b`; current
worktree verification is recorded in sections 9.4 and 16.

| Gate | Result on clean `main` |
|---|---|
| `uv run ruff check src/` | **3 errors (pre-existing)** |
| `uv run ty check src/` | **2 diagnostics (pre-existing)** |
| `uv run pytest tests/unit --collect-only` | **2750 collected, 0 errors** |
| `uv run lint-imports` | **5 contracts KEPT** |

Pre-existing failures Phase 0 must clear:

| File:line | Rule |
|---|---|
| `src/app/ai/evaluation/assertions.py:31` | `typing-only-standard-library-import` |
| `src/app/features/documents/ingestion/legacy_service.py:245` | `no-self-use` |
| `src/app/worker/celery/app.py:10` | `typing-only-standard-library-import` |
| `src/app/features/documents/application/queries/documents.py:920` | `ty` — `Pregel.ainvoke` arg |
| `src/app/features/documents/retrieval/graph/nodes.py:476,485` | `ty` — `_identify_sources` arg |

---

## 1. Locked decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | **Ports split**: aggregate repositories in `domain/repositories.py`; external capabilities in `application/ports/` | Domain must not know what email is; it must know what a repository is |
| D2 | **Clock + IdGenerator are domain ports**; `SystemClock` is an adapter | 14 domain call sites read ambient time |
| D3 | **No `internal/` wrapper.** Private zone = `domain/`, `application/`, `adapters/`, enforced by `lint-imports` | Python has no compiler-enforced package privacy |
| D4 | **No `cmd/` tree.** Entry points = `[project.scripts]` + `entrypoints/` | Already exist: `dev`, `worker`, `beat`, `replay-outbox` |
| D5 | **Canonical `Module` descriptor lives at `app.platform.module`** (moved from the historical `app.shared.module` home in `c66b5605`). `Module(routes, consumers, schedules)` holds **immutable descriptors or zero-argument factories only**. A slice's `module.py` may import descriptor types and application DTOs at module-import time; router, Celery, scheduler, driver, and persistence imports occur **only inside the relevant factory**. Importing every `module.py` in an API-only, worker-only, and scheduler-only process must succeed without composing another surface | A routes-only variant is a half-abstraction; a "lazy" descriptor that imports Celery during API discovery is a regression |
| D6 | **`public.py`** per slice, not `api.py` | Keeps the synchronous cross-slice facade distinct from transport under `adapters/inbound/http/` |
| D7 | **`contracts/`** per slice, append-only, `_v1` suffix | Only legal cross-slice import |
| D8 | **Consumers live in the slice**; only generic lifecycle/execution stays in `platform/worker`. Every consumer move atomically updates `JOB_CATALOG[*].declaring_module`, derived `TASK_MODULES`, worker profiles, module consumer/schedule descriptors, beat composition, completeness tests, and test stubs carrying task-module strings | Moving the file without the metadata creates a silent discovery bug |
| D9 | **`billing/` is not converted** | Subdomain layout already encodes the seams |
| D10 | **`users/` is folded into `auth/`** (user decision) | `users` is an administrative projection over auth accounts |
| D11 | **`platform/` is the sole physical technical-runtime namespace.** The deferred rename landed as a commit sequence from `c66b5605` through `ca002e1b`; no tracked legacy runtime namespace remains | The historical deferral avoided two homes during parallel work; the atomic migration is now complete in source |
| D12 | **Documents ingestion and retrieval remain document-owned application/runtime concerns unless independent ownership is demonstrated.** They are no longer top-level legacy packages | Folder promotion alone does not create a bounded context |

---

## 2. Current physical tree and target feature slots

```
src/
├── alembic/                        # unchanged (env.py owned by L5)
├── database/                       # registry + seeders
└── app/
    ├── main.py                     # app factory — wiring only
    ├── server.py                   # = cmd/api
    │
    ├── entrypoints/                # = cmd/*
    │   ├── api.py  worker.py  relay.py  scheduler.py
    │
    ├── kernel/                     # PURE algebra + vocabulary, no I/O, no frameworks
    │   ├── clock.py  ids.py  errors.py  enums.py  models.py  tenancy.py
    │
    ├── platform/                   # LANDED technical plumbing — zero domain rules
    │   ├── module.py  config/  observability/  resilience/
    │   │   └── rate_limit/
    │   ├── db/                     # postgres diagnostics + database clients
    │   ├── blob/  broker/  graph/  search/  mailer/
    │   ├── http/                   # middleware, envelope, result, upload validation
    │   ├── outbox/  messaging/
    │   └── worker/                 # generic Celery lifecycle/execution/schedules
    │
    ├── capabilities/               # LANDED feature-free shared capabilities
    │   ├── ai/                     # includes LangChain/LangGraph runtime
    │   ├── extraction/
    │   └── retrieval/
    │
    └── features/
        ├── audit/
        │   ├── module.py           # MODULE = Module(routes=..., consumers=..., schedules=...); recorder binder is separate
        │   ├── public.py           # AuditAction, RecordAuditEntry DTO, AuditRecorder Protocol
        │   ├── contracts/audit_entry_recorded_v1.py
        │   ├── domain/{entities,value_objects}/ enums.py events.py services.py errors.py repositories.py
        │   ├── application/{commands,queries,jobs,ports,dto,subscribers}/
        │   ├── adapters/inbound/http/{router,dto,presenters,dependencies}.py
        │   └── adapters/outbound/postgres/{models,repository,mappers}.py
        │       └── porttest/
        ├── health/     … probes in adapters/outbound/*/probe.py
        ├── profile/    … delegates credential/session mutation to auth
        ├── auth/       … hexagonal + public.py + adapters/inbound/http/admin_users_*
        ├── documents/  … hexagonal; ingestion/retrieval remain document-owned
        ├── agent_saul/ … hexagonal; graph/ stays at slice root
        ├── crawler/    … hexagonal
        ├── search/     … hexagonal (ports first)
        └── billing/    … unchanged (D9)
```

### Slice invariants

> **Why `inbound`/`outbound`, not `in`/`out`:** `in` is a Python reserved
> keyword, so a package directory named `in` cannot appear in an import
> statement — `from app.features.x.adapters.in.http.router import router` is a
> `SyntaxError`, and every consumer would need `importlib.import_module`. The
> directories are therefore `adapters/inbound/` and `adapters/outbound/`.

1. `domain/` imports: stdlib, `pydantic`, `app.kernel`. **Nothing else.**
2. `application/` imports: `domain/`, `application/ports/`, `kernel/`, other slices' `contracts/` + `public.py`. **Never** `adapters/`, transport, or `app.platform.worker`.
3. `adapters/` imports: `domain/`, `application/`, `platform/`.
4. `adapters/inbound/` imports application contracts and translates transport,
   websocket, worker, schedule, or CLI inputs; transport DTOs never flow inward.
5. `module.py` **may** import: descriptor types (`app.platform.module`), application DTOs, and `public.py`. It **must not** import routers, Celery, scheduler, drivers, or persistence at module scope — those appear only inside factories.
6. `contracts/` imports: stdlib + `pydantic`.
7. `public.py` imports: `application/` + `domain/`.
8. **Every package `__init__.py` stays side-effect-free** — no re-exports, no composition.

### DTO taxonomy

| Kind | Lives in | May be imported by |
|---|---|---|
| HTTP request/response | `adapters/inbound/http/dto.py` | inbound HTTP routers, presenters, and dependencies; never application/domain |
| Application command/query | `application/dto/` | `public.py`, `module.py` |
| Public facade DTO | `public.py` | other slices |
| Row ↔ entity mapping | `adapters/outbound/<db>/mappers.py` | that adapter only |
| Integration event | `contracts/*_v1.py` | publishers + subscribers |

---

## 3. DRY charter (binding)

DRY is **one definition per concept**, not one function per shape.

### 3.1 Mandatory single homes

| Concept | Single home | Must never appear elsewhere |
|---|---|---|
| Result algebra | `returns.result` (external, unmodified) | no project Result type |
| Failure classification + base errors | `kernel/errors.py` | no per-feature base error class |
| HTTP envelope + rendering | `platform/http/` | no legacy `api.envelope` or `shared.result` path |
| SQL diagnostic enrichment | `platform/db/postgres/` | not in `kernel/` or a feature |
| Clock protocol | `kernel/clock.py` | no `datetime.now()` inside `domain/` |
| IDs | `kernel/ids.py` | no ad-hoc `uuid4()` in domain |
| Broker wire names | `platform/messaging/names.py` | no string literal task names |
| Broker payload schemas | `platform/messaging/payloads.py` | no slice re-declares a task payload |
| Job routing (queue, capability) | `platform/messaging/catalog.py` | no slice defines a queue name |
| Outbox table + relay | `platform/outbox/` | no slice runs its own relay |
| Celery app / signals / retry policy | `platform/worker/` | no slice constructs a `Celery()` |
| Integration event schema | `features/<pub>/contracts/<event>_v1.py` | no slice defines an event it does not publish |
| `ErrorKind` vocabulary | `kernel/errors.py` | feature `Code` enums stay feature-owned |
| `Module` descriptor | `app.platform.module` | no slice-local descriptor shape |

> The source migration is landed: `returns.result` remains the sole Result
> algebra; failure vocabulary is in `kernel/errors.py`; HTTP envelope/rendering
> is in `platform/http/`; SQL diagnostics are in `platform/db/postgres/`; and
> compatibility re-exports and legacy technical namespaces are absent.

### 3.2 Anti-duplication rules

1. **No `BaseRepository`, no `CrudService[T]`, no shared per-feature ORM base.** Shared base is `database/base.py`.
2. **Mappers are per-adapter.** Never shared across slices.
3. **No shared DTOs across slices.** Consume `contracts/` or call `public.py`.
4. **Rule of three** applies **only to incidental implementation helpers** — extraction on the third occurrence in a different slice, with no domain vocabulary.
   **Exempt (extract on first use, because ownership/compatibility demand one canonical definition):** wire schemas, integration contracts, boundary ports, clocks, ID providers, base error/failure taxonomy, generic process/loop capability-lifecycle ownership primitives.
5. **Ports are interfaces, not implementations.** The only shared code is the `porttest/` suite.
6. **`porttest/` is the one place duplication is mandatory** — every adapter subclasses it.
7. **No result-unwrapping helper that raises.** Explicit `isinstance(r, Failure)` per ADR-002.
8. **Never copy a route prefix, cron expression, or queue name.**
9. **`ConfigDict` is not shared if the semantics differ.** `frozen`, `extra`, `alias_generator` change behaviour.

### 3.3 Rejected abstractions

- `BaseEntity` with `id/created_at/updated_at` across aggregates.
- `UnitOfWork` before a second slice needs it.
- Shared `Probe` base class — share the Protocol, not the base.
- A `common/` feature package.

---

## 4. Historical phase plan

This section preserves the original landing order and rationale. Its paths are
normalized to the current tree where they describe enduring ownership. Source
implementation has moved beyond these phases; green gates were explicitly
deferred and are not implied by a completed source move.

### Phase 0 — Baseline repair

Fix the 5 pre-existing failures in §0. No structural change.
**Gate:** ruff 0, ty 0, `pytest --collect-only` 2750, `lint-imports` 5 kept.

### Phase 1 — `audit` (259 LOC)

Least coupled; `billing` imports it 29×.

```
domain/enums.py                 ← AuditAction out of models.py
domain/entities/audit_entry.py  ← pure; no SQLAlchemy
domain/repositories.py          ← Protocol AuditLogRepository
domain/errors.py                ← from exceptions.py
application/commands/record.py  ← RecordAuditEntry use case
application/queries/list.py
application/ports/recorder.py   ← Protocol AuditRecorder
application/dto/
adapters/outbound/postgres/{models,repository,mappers}.py
adapters/outbound/postgres/porttest/
adapters/inbound/http/{router,dto,presenters}.py
module.py  public.py
```

**Transaction contract (blocker fix):**

- `audit.public` exports **only** `AuditAction`, immutable `RecordAuditEntry`
  input/output DTOs, and the `AuditRecorder` application protocol. It exports
  **no SQLAlchemy model and no concrete repository**.
- L5 composes a **session-bound recorder** from `audit.module` using the billing
  transaction's existing `AsyncSession`; billing receives that recorder by injection.
- `audit.module.build_audit_recorder(session)` is a separate L5 composition
  function, **not a field of `Module`**. It imports the PostgreSQL adapter only
  inside its function body, binds the caller-owned `AsyncSession`, and never
  commits or rolls back that session.
- Characterization tests must prove: (a) audit-flush failure rolls back the primary
  billing write, and (b) no billing module imports audit persistence.
- **Do not** introduce an independently committing audit service.

**Gate:** `rg "features\.audit" src/app/features/billing` → only `audit.public` / `audit.contracts`; rollback characterization tests green.

### Phase 2 — `health` (1080 LOC)

```
application/service.py        ← orchestrates probes; no driver imports
application/ports/probes.py   ← Protocol Probe
adapters/outbound/{postgres,mongodb,redis,neo4j,celery,system}/probe.py
adapters/inbound/http/{router,dto}.py
module.py
```

- Delete `gateway.py` (6-line stub) and `events.py` (5-line stub) — reserved-stub rule.
- **Gate:** `health/service.py` imports no driver (`sqlalchemy`, `motor`, `neo4j`, `redis`, `celery`, `psutil`).

### Phase 3A — Auth public seam

- **L3 owns** `src/app/features/auth/{public.py,application/**,domain/**}` plus all affected auth tests.
- Define auth-owned public operations + DTOs for: account read, profile mutation,
  credential change, session revocation, role/status administration, impersonation.
- Extract the named operations **without changing transport or persistence**.
- `public.py` never exposes Beanie documents, repositories, adapters, or HTTP dependencies.
- **Do not** add this behaviour to the 1,771-line `AuthService`.
- **Gate:** `auth/public.py` exposes no adapter/persistence symbol; existing auth tests unchanged and green.

### Phase 3B — Fold `users` into `auth`

- Move `users/router.py` + DTOs →
  `auth/adapters/inbound/http/admin_users_{router,dto}.py`.
- Reads → `auth/application/queries/admin_users.py`.
- Mutations → `auth/application/commands/admin_accounts.py`.
- Merge repository behaviour behind auth-owned account ports/adapters.
- Merge error codes into auth-owned errors.
- Update **both** API versions; then delete `users/`.
- **Gate:** `rg "features\.users" src/` → 0; route-count/OpenAPI diff limited to the intended moves.

### Phase 3C — Auth worker ownership

- Move auth consumers to `auth/adapters/inbound/worker/tasks.py`.
- Move its periodic schedule into `auth.module`.
- Atomically update catalog/discovery (D8 checklist).
- **Gate:** worker completeness + beat composition tests green for every role.

### Phase 4 — `profile` (494 LOC)

Structurally slice-local; repoints to `auth.public` (depends on Phase 3A).

- Profile does **not** own credential/session mutation — delegates to auth use cases.
- Delete stubs `gateway.py`, `events.py`.
- **Gate:** no `features.auth.*` import other than `auth.public`.

### Phase 5 — Shared primitives + enforcement

- Delete the project Result wrapper per §3.1 and remove compatibility re-exports.
- Add contracts (§5) and ast-grep rules.
- **Gate:** ruff, ty, `lint-imports`, `ast-grep scan src/`, full pytest, `alembic check`.

### Phase 6 — `search` ports

- `application/ports/`: `SearchRepository`, `Embeddings`, `JobQueue`.
- Replace direct adapter + `api.http.dto` imports in `application/service.py`.
- Move the search consumer to `features/search/adapters/inbound/worker/tasks.py`, with
  the full D8 metadata update in the same commit.

### Phase 7+ — big slices

`auth` domain cleanup; `crawler`, `agent_saul`, and `documents` inbound worker
ownership; then the D11 platform/capabilities migration. The source work has
landed: each named feature now owns its consumers under
`adapters/inbound/worker/`, and the technical runtime lives under `platform/`.

---

## 5. Enforcement (source-landed and verified)

```toml
# Representative current contracts; enumerate slices, never use all features as
# one source module.
[[tool.importlinter.contracts]]
name = "Auth domain is framework-free"
type = "forbidden"
source_modules = ["app.features.auth.domain"]
forbidden_modules = [
  "fastapi", "starlette", "sqlalchemy", "beanie", "motor", "pymongo",
  "redis", "celery", "httpx", "aiohttp", "socket",
  "app.platform", "app.capabilities",
]

[[tool.importlinter.contracts]]
name = "Auth application does not import adapters or transport"
type = "forbidden"
source_modules = ["app.features.auth.application"]
forbidden_modules = ["app.features.auth.adapters"]

[[tool.importlinter.contracts]]
name = "Shared capabilities do not import features"
type = "forbidden"
source_modules = ["app.capabilities"]
forbidden_modules = ["app.features"]

[[tool.importlinter.contracts]]
name = "contracts are dependency-free of implementations"
type = "forbidden"
source_modules = ["app.features.*.contracts"]
forbidden_modules = ["app.features", "app.platform"]
```

Auth, Documents, Agent Saul, Audit, Search, Crawler, Health, and Profile now
have focused domain/application boundary contracts where applicable. Capability
feature-freedom is also encoded. Their presence is source-landed; no current
`lint-imports` execution is claimed. Do **not** add
`source_modules = ["app.features"]` against all feature internals: it would
forbid a slice importing its own domain. Cross-slice rules remain per consumer.

---

## 6. Historical delegation record (5 × GPT-5.6 Luna)

This table records the original work split; it is not a current ownership map.
The listed legacy paths describe where code lived when delegated. Current
technical-runtime ownership is under `app.platform`, and current feature
transport/consumer ownership is under `adapters/inbound`.

| Agent | Owns (exclusive) | Wave |
|---|---|---|
| **L5 — integration owner** | Composition roots, database registry/Alembic wiring, architecture enforcement, and the technical runtime that now lives under `src/app/platform/**`; cross-slice rewiring and Phase 0 | 1 + serial landing |
| **L1 — audit** | `src/app/features/audit/**`, `src/app/features/billing/**` (audit imports + recorder injection only), `tests/unit/features/audit/**` | 1 |
| **L2 — health** | `src/app/features/health/**`, `tests/unit/features/health/**` | 1 |
| **L3 — auth seam** | `src/app/features/auth/{public.py,application/**,domain/**}`, `tests/unit/features/auth/**` | 1 |
| **L4 — profile structure** | `src/app/features/profile/**`, `tests/unit/features/profile/**` | 1 |
| **L3b — users fold** | `src/app/features/users/**` (deletion), current `src/app/features/auth/adapters/inbound/http/admin_users_*`, and auth-owned application handlers | 2 (after L3) |
| **L3c — auth worker** | Current `src/app/features/auth/adapters/inbound/worker/tasks.py` and `src/app/features/auth/module.py` schedules | 2 (after L3) |
| **L4b — profile repoint** | `src/app/features/profile/**` imports only | 2 (after L3) |

Rules:
- Slice agents produce slice-local commits; L5 lands shared-file changes serially in
  order `audit → health → auth → profile`.
- No agent edits `pyproject.toml` except L5.
- Edge rewiring edits only the consumer file and belongs to L5.
- `documents` is untouchable in this wave (parked on `wip/documents-deletion`).
- Every ownership path above is repository-relative and begins with `src/` or `tests/`.

---

## 7. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Architecture cycle survives after import cycles vanish | High | Review *state authority*, not just imports; auth owns accounts, users is a projection |
| Facade preserves imports but changes commit ownership | High | Audit recorder is session-bound and injected; rollback characterization test is a gate |
| "Lazy" descriptor still imports Celery during API discovery | High | D5 factory-only rule + three-process import gate (API-only, worker-only, scheduler-only) |
| ORM move breaks Alembic autogenerate | Medium | Identical table names/columns/constraints; assert `Base.metadata` keys; `alembic check` |
| Beanie model registration breaks at startup | Medium | Update `document_models` in lifespan in the same commit |
| `database.registry.MODEL_MODULE_NAMES` stale | High | Atomic update + import smoke test |
| Import-time side effects via `__init__.py` | Medium | Invariant 8 + package-import test with no I/O clients configured |
| Router registration drift | Medium | L5 alone edits `api/{v1,v2}/__init__.py`; OpenAPI route-count test |
| `public.py` becomes a god facade | Medium | Only exports actually used by another slice; prune per phase |
| Platform/capability move regresses through a legacy import | Medium | Legacy namespaces are absent; feature-free capability and per-slice contracts are source-landed; execute verification gates before acceptance |
| Test mirroring drift | High | Move tests in the same commit; node-ID inventory gate across legacy + `tests/unit/features/**` |

---

## 8. Definition of done (global)

- `ruff check src/ tests/` → 0 · `ty check src/` → 0 · `lint-imports` → all KEPT
- `pytest tests/unit -q` → green, count ≥ 2750 · `ast-grep scan src/` → 0
- `alembic check` → no autogenerate diff; `Base.metadata` table keys unchanged
- Node-ID inventory: no test lost between legacy and `tests/unit/features/**` trees
- For every worker role: catalog `declaring_module` → `TASK_MODULES` → profile →
  beat composition → completeness test all resolve
- Importing every `module.py` succeeds in API-only, worker-only, scheduler-only processes
- No slice imports another slice outside `public.py` / `contracts/`
- No `domain/` module imports a framework, `platform/`, or another slice
- No `datetime.now()` / `uuid4()` in any converted `domain/`
- No `__init__.py` side effects
- `docs/architecture/` reflects the landed tree

---

## 9. Current implementation snapshot (2026-11-22)

This section supersedes the original baseline for all remaining work. Earlier
phases remain the historical implementation record; the tasks below describe
what has source-landed and what is still required from the current branch.

### 9.1 Current branch state

- Branch: `wip/documents-deletion`
- HEAD: `ca002e1b` (`refactor(platform): consolidate Postgres runtime`).
- R1-R11 are source-complete. By explicit user disposition, source
  implementation is complete: the richer modeling options in section 11 are
  not required without concrete behavior or consumers. Integrated worktree
  verification, including live-database Alembic convergence, is complete.
- `platform/` is the sole tracked technical-runtime home for `module`, `config`,
  `observability`, `resilience` (including `rate_limit`), `db` (including
  PostgreSQL diagnostics), `blob`, `broker`, `http` (including middleware,
  envelope, result rendering, and upload validation), `graph`, `search`,
  `mailer`, `outbox`, `messaging`, and `worker`.
- `capabilities/` is the sole tracked shared-capability home for `ai` (including
  LangChain/LangGraph), `extraction`, and `retrieval`. Capability modules are
  feature-free.
- No tracked top-level `app.shared`, `app.connections`, `app.worker`,
  `app.config`, `app.observability`, `app.resilience`, `app.middleware`,
  `app.ai`, `app.retrieval`, or `app.extraction` namespace remains.

### 9.2 Focused boundary metrics

**Verified worktree inventory rooted at source commit `ca002e1b`:** source
review reports the focused application/domain violations at zero, confirmed by
the passing static, import, and unit gates recorded in section 9.4.

| Invariant | Current | Target |
|---|---:|---:|
| Application -> own adapter/transport/worker imports | 0 | 0 |
| Clear domain purity violations | 0 | 0 |
| Ambient `datetime.now()` / `uuid4` in domain | 0 | 0 |
| Capability -> feature imports | 0 | 0 |

| Feature | Application violations | Domain violations |
|---|---:|---:|
| `agent_saul` | 0 | 0 |
| `auth` | 0 | 0 |
| `documents` | 0 | 0 |
| `search` | 0 | 0 |
| `crawler` | 0 | 0 |

### 9.3 Canonical feature transport and composition

| Feature | Canonical inbound paths | Canonical outbound paths | Route factory |
|---|---|---|---|
| Auth | `adapters/inbound/http`, `adapters/inbound/worker`, websocket/CLI where present | `adapters/outbound/{mongodb,postgres,redis,security,...}` | `auth.module.build_routes()` |
| Documents | `adapters/inbound/http`, `adapters/inbound/worker` | `adapters/outbound/{postgres,audit,document_source,...}` | `documents.module.build_routes()` |
| Search | `adapters/inbound/http`, `adapters/inbound/worker` | `adapters/outbound/{postgres,redis,embeddings,messaging,...}` | `search.module.build_routes()` |
| Crawler | `adapters/inbound/http`, `adapters/inbound/worker` | `adapters/outbound/{crawl4ai,proxy,redis,...}` | `crawler.module.build_routes()` |
| Agent Saul | `adapters/inbound/http`, `adapters/inbound/websocket`, `adapters/inbound/worker` | `adapters/outbound/{postgres,redis,documents,graphiti,cognee,...}` | `agent_saul.module.build_routes()` |

Each `MODULE` stores the zero-argument route factory rather than importing a
router eagerly. Auth's factory returns auth, tenant, and admin-user routers;
the other four factories return their feature-owned router. Consumer and
schedule factories remain independently lazy.

### 9.4 Verification state

Integrated verification ran against the final worktree:

| Gate | Result |
|---|---|
| Ruff format | **PASS** - 1,190 files already formatted |
| Ruff check | **PASS** |
| Ty | **PASS** |
| ast-grep | **PASS** |
| import-linter | **PASS** - 22 kept, 0 broken |
| Unit collection | **PASS** - 2,789 collected |
| Full unit suite | **PASS** - 2,789 passed, 69 warnings |
| Database registry + migration-chain focused tests | **PASS** - 3 passed |
| Alembic check against the live database | **PASS** - `No new upgrade operations detected` |

The run is not warning-free: pytest reported 69 warnings. Historical results in
section 0 remain provenance only.

The original Alembic run connected successfully to the live PostgreSQL database
and exposed convergence debt that predated the DDD model moves. Its groups were:

1. Tenant/membership server defaults.
2. Chat-message source-key uniqueness represented as a constraint versus a
   unique index.
3. Chunk schema metadata: `pipeline_version`, the generated `search_text`
   default warning, and `ix_chunks_instrument_section` expression/order drift.
4. Billing defaults across credit notes/applications, invoices, and provider
   operation records.
5. Search document/chunk defaults and timestamps.

Comparison with the pre-move schema state proved these groups were not caused by
moving ORM models. Separate schema-convergence work then aligned ORM
server-default and uniqueness-constraint metadata, added a JSON/JSONB-aware
server-default comparator, and introduced revision `0035` to rebuild
`ix_chunks_instrument_section` with descending `instrument_year` ordering. That
index correction required explicit DDL rather than a metadata-only edit.

The configured database was upgraded to revision `0035` (the migration head).
Focused database-registry and migration-chain tests pass, and the final live
check reports: `No new upgrade operations detected`.

### 9.5 Remaining-work guardrails

- Do not replace one violation with another. Moving ORM models from `domain/`
  to `adapters/` is incomplete if application modules then import the adapter
  models.
- Define ports in the consuming inner layer. Implement them in adapters.
- Aggregate repository interfaces belong in `domain/repositories.py` when they
  describe aggregate persistence. External capabilities belong in
  `application/ports/`.
- Do not add compatibility re-exports, duplicate class definitions, alias
  modules, or temporary import shims.
- Keep transaction ownership unchanged. A port extraction must not introduce
  an independently committing repository.
- Preserve serialized DTO shape, HTTP envelope/status, table names,
  constraints, indexes, defaults, and migration metadata.
- Add enforcement only after code satisfies it. A vacuous green contract is
  not completion.
- Land one coherent tracer change per commit. Source implementation and
  integrated worktree verification are complete, including separate Alembic
  convergence; do not reopen speculative source work.

---

## 10. Boundary and purity tranches (R1-R11 source-complete)

These tasks preserve the dependency-rule implementation record before the
richer domain modeling in section 11. Completed checkboxes record source-landed
implementation. Worktree tests, static gates, and focused metadata checks now
pass; separate schema-convergence work also brought Alembic to a clean state.

### R0 - Resolve the incomplete personal-tenant draft (completed by R1)

- [x] Inspect `src/app/features/auth/application/ports/personal_tenant.py`.
- [x] Remove unused imports and replace mutable/unvalidated projection objects
  with an immutable Pydantic value or a narrow Protocol.
- [x] Keep the file as the application-owned port used by the landed R1
  implementation.
- [x] Resolve the former draft before continuing personal-tenant work.

### R1 - Extract personal-tenant provisioning persistence

Former problems addressed by the landed source implementation:

- `auth/application/personal_tenant_provisioning.py` imports the Postgres
  tenancy repository.
- It type-checks against the Mongo account-store adapter.
- It contains SQLAlchemy statements and a concrete
  `PersonalTenantProvisioningRepository` in application code.

Required work:

- [x] Define a narrow application-owned `PersonalTenantStore` port.
- [x] Define a persistence-neutral membership projection containing only legal
  roles, revision, and values required by the use case.
- [x] Move SQLAlchemy statements and ORM model construction into the Postgres
  adapter under `auth/adapters/outbound/postgres/`.
- [x] Make `PersonalTenantProvisioner` receive a required store factory through
  explicit composition.
- [x] Wire the concrete factory from auth HTTP dependencies/composition roots.
- [x] Update tests/fakes to implement the port instead of ORM behavior.
- [x] Preserve caller-owned transaction scope, `ON CONFLICT` idempotency,
  Mongo mirror failure semantics, durable repair, and metrics.

Acceptance:

- [x] `personal_tenant_provisioning.py` imports no `auth.adapters` or
  `auth.api`.
- [x] Concurrent provisioning, mirror failure, and session-issuance unit tests pass.
- [x] Source inventory shows the Auth application violation count at 0; gates
  pass.

### R2 - Extract tenancy migration and readiness persistence

Former problems addressed by the landed source implementation:

- `auth/application/tenancy_migration.py` imports Mongo models and the Postgres
  tenancy repository.
- Migration/readiness orchestration knows SQLAlchemy and PyMongo details.

Required work:

- [x] Define application-owned migration/readiness ports and projections.
- [x] Move SQLAlchemy queries/model behavior into the Postgres adapter.
- [x] Move Mongo iteration/document behavior into the Mongo adapter.
- [x] Inject adapter factories from the migration CLI/composition root.
- [x] Preserve dry-run behavior, counters, conflict reporting, readiness
  rules, and revision-monotonic mirror behavior.

Acceptance:

- [x] `tenancy_migration.py` imports no auth adapters/API, SQLAlchemy, PyMongo,
  or Beanie.
- [x] Migration/readiness reports remain wire-compatible in the passing unit suite.
- [x] Source inventory shows the Auth application violation count at 0; gates
  pass.

### R3 - Move session-index repair to a Redis adapter

Former problem addressed by the landed source implementation:

- `auth/application/session_index_repair.py` imports Redis key constants from
  `account_repository` and owns Redis Lua/TTL/scanning details.

Required work:

- [x] Separate transport-neutral repair policy/report DTOs from Redis
  execution.
- [x] Move Redis key scanning, Lua, TTL, and raw session-record operations into
  `auth/adapters/outbound/redis/`.
- [x] Keep the CLI as the inbound adapter/composition root.
- [x] Do not merely move Redis key constants into application code.

Acceptance:

- [x] No application import from `account_repository` remains.
- [x] Boundedness, CAS safety, TTL, and dry-run unit coverage passes; live Redis
  execution was not part of this worktree unit gate.
- [x] Source inventory shows the Auth application violation count at 0; gates
  pass.

### R4 - Extract auth service security and persistence ports

Former problems in `auth/application/service.py` addressed by the landed source
implementation:

- Type imports from Mongo account/session adapters.
- Runtime imports from password and token security adapters.

Required work:

- [x] Define narrow application ports for account/session persistence.
- [x] Define password hashing and token issuing/decoding ports.
- [x] Inject Argon2/JWT/Redis/Mongo implementations from auth composition.
- [x] Preserve token claims, rotation, OAuth state, session TTL, audit, and
  provisioning behavior.
- [x] Do not create one broad gateway for unrelated security operations.

Acceptance:

- [x] `auth/application/service.py` imports no auth adapter/API module.
- [x] Auth, refresh-reuse, OAuth, session-security, and websocket unit tests pass.

### R5 - Extract pending-revocation persistence

Former concrete dependencies removed from
`auth/application/revocation/pending.py`:

- Refresh-token repository.
- Admin-account repository.
- Mongo `UserDocument`.

Required work:

- [x] Define narrow revocation/account ports in application.
- [x] Replace Mongo documents with persistence-neutral account projections.
- [x] Inject concrete repositories from worker/API composition.
- [x] Preserve retryability, reconciliation ordering, revision checks, and
  observability.

Acceptance:

- [x] The module imports no auth adapters/API.
- [x] Reconciliation tests pass.
- [x] Source inventory shows the Auth application violation count at 0; gates
  pass.

### R6 - Extract documents evidence persistence ports

Former concrete dependencies removed from
`documents/application/evidence/service.py`:

- `PostgresDocumentAccessAuditRecorder`.
- Concrete Postgres `DocumentRepository`.

Required work:

- [x] Define narrow evidence repository and audit-recorder ports.
- [x] Type `EvidenceService` only against those ports.
- [x] Move concrete service construction to `documents/module.py`, API
  dependencies, or lifespan composition.
- [x] Preserve transaction ownership, tenant scoping, handle authorization,
  version checks, and audit behavior.

Acceptance:

- [x] Evidence application imports no documents adapter/API module.
- [x] Evidence, isolation, public-seam, and audit unit tests pass.
- [x] Source inventory shows the Documents application violation count at 0;
  static/import gates pass.

### R7 - Introduce the documents aggregate repository port

Former concrete repository import sites addressed by the landed source
implementation:

- `application/commands/delete_document.py`
- `application/commands/upload_document.py`
- `application/ingestion/dto.py`
- `application/ingestion/workflow.py`
- `application/queries/documents.py`
- `application/retrieval/graph/engine.py`
- `application/retrieval/graph/nodes.py` (two sites)
- `application/retrieval/service.py`

Required work:

- [x] Define aggregate persistence in `documents/domain/repositories.py`.
- [x] Split genuinely separate capabilities into narrow application ports
  rather than a god repository.
- [x] Rename the concrete implementation to `PostgresDocumentRepository` if
  needed to make the boundary explicit.
- [x] Type all use cases against inner interfaces.
- [x] Compose the concrete adapter only in API/worker/lifecycle roots.
- [x] Remove repository types from DTO modules.
- [x] Preserve shared-session transaction and rollback behavior.

Acceptance:

- [x] Documents application imports no documents adapter/API module.
- [x] Ingestion, retrieval, deletion, evidence, authorization, and worker unit tests
  pass.
- [x] Source inventory shows the Documents application violation count at 0;
  static/import gates pass.

### R8 - Clean Agent Saul application boundaries

Current status: source-complete. Application DTO ownership, the document-source
port, session/composition pieces, and the transcript repository port all point
inward. PostgreSQL transcript models/mapping live under
`agent_saul/adapters/outbound/postgres/`.

Required work:

- [x] Move Saul request/response DTOs into application-owned DTO modules.
- [x] Define a document-source port and inject the documents adapter.
- [x] Define transcript persistence entities/ports inward; retain SQL models and
  mapping in the persistence adapter.
- [x] Preserve graph checkpoints, transcript ordering/export, and HTTP/WS wire
  behavior in source; unit verification passes.

Acceptance:

- [x] Agent Saul application imports no own adapter/transport modules in the
  focused source inventory.
- [x] Agent Saul application source inventory is 0.
- [x] Transcript, checkpoint, ordering/export, HTTP, and WebSocket unit tests pass.

### R9 - Move auth tenancy ORM models out of domain

Prerequisite: R1 and R2.

- [x] Move `Tenant` and `TenantMembership` from
  `auth/domain/tenancy_models.py` to
  `auth/adapters/outbound/postgres/models.py`.
- [x] Update Postgres repositories and `database.registry`.
- [x] Delete the domain ORM module without a re-export shim.
- [x] Preserve table names, columns, defaults, indexes, and foreign keys.

Acceptance:

- [x] Source inventory shows the Auth domain at zero SQLAlchemy/database
  imports; static/import gates pass.
- [x] Metadata table-key, migration-chain, and tenancy unit tests pass.
- [x] `alembic check` is clean after separate convergence work; no drift was
  introduced by the model moves.
- [x] Source inventory shows Auth domain and application violations at 0; gates
  pass.

### R10 - Move documents ORM models out of domain

Prerequisite: R7.

Former domain ORM files moved by the landed source implementation:

- `documents/domain/document.py`
- `documents/domain/chunk.py`

Required work:

- [x] Move SQLAlchemy/pgvector models to
  `documents/adapters/outbound/postgres/models.py`.
- [x] Introduce pure document/chunk entities or persistence-neutral read models
  only where application behavior needs them.
- [x] Add explicit ORM-to-domain and domain-to-ORM mappers.
- [x] Move stored embedding-width configuration to the persistence adapter.
- [x] Update registry, relationships, queries, and migration imports
  atomically.
- [x] Update affected tests after the structural source plan is implemented.
- [x] Delete old domain ORM modules without compatibility re-exports.

Acceptance:

- [x] Source inventory shows the Documents domain imports only stdlib,
  Pydantic, `returns.result`, its own
  domain, and `app.kernel`.
- [x] Registry and migration-chain focused tests confirm model-move metadata;
  live Alembic convergence remains separately open.
- [x] Retrieval, ingestion, and deletion unit tests pass.
- [x] Source inventory shows Documents domain and application violations at 0;
  static/import gates pass.

### R11 - Split Agent Saul runtime state from pure domain state

Current status: source-complete. Business state remains in the domain; framework
message/reducer channels and validation/runtime mapping live in the
feature-root graph/application runtime and the feature-free
`app.capabilities.ai` namespace.

Required work:

- [x] Keep business enums, plan/review/budget/value models in domain.
- [x] Move LangGraph reducer/message channels to `agent_saul/graph/` or
  application runtime.
- [x] Replace Graphiti implementation types with Saul-owned values or boundary
  mappers; source implementation landed in `ceaf0d7c`; static/import gates pass.
- [x] Replace the remaining AI-validation implementation type with a Saul-owned
  value or boundary mapper.
- [x] Preserve checkpoint schema versions and historical hydration in source;
  unit verification passes.

Acceptance:

- [x] Agent Saul domain imports no LangChain, LangGraph, `app.capabilities.ai`,
  or `app.capabilities.retrieval` implementation in the focused source inventory.
- [x] State hydration and graph compilation unit tests pass.
- [x] Agent Saul domain source inventory is 0.

---

## 11. Canonical domain disposition

Sections 9-10 make dependencies point inward. That is the completed source
architecture. Documents intentionally uses application workflows plus pure,
persistence-neutral read entities; it does not claim or require a behavior-rich
aggregate. Rich-domain constructs remain **NOT APPLICABLE** unless a future
concrete behavior, invariant, or consumer demonstrates the need.

### 11.1 Accepted Documents shape

```text
features/documents/
|-- module.py
|-- public.py
|-- domain/
|   |-- entities/
|   |   |-- document.py                # persistence-neutral read entity
|   |   `-- chunk.py                   # persistence-neutral read entity
|   |-- enums.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/
|   |-- queries/
|   |-- ingestion/
|   |-- retrieval/
|   |-- evidence/
|   |-- ports/
|   |-- dto/
|   `-- services/
`-- adapters/
    |-- inbound/http/
    |-- inbound/worker/
    `-- outbound/
        |-- postgres/                  # models, mappers, repositories
        |-- audit/
        `-- document_source/
```

This is the accepted ownership shape, not a demand for every listed directory
to exist. It intentionally omits speculative value objects, domain services,
domain events, and integration contracts.

### 11.2 Documents aggregate entities

**Disposition: NOT APPLICABLE.** The current application workflow and
persistence-neutral read entities are the intentional model.

- Do not introduce a behavior-rich `Document` aggregate or strict lifecycle
  transition matrix without concrete domain behavior that must be protected.
- Do not relabel `Document`/`Chunk` read entities as aggregate members.
- ORM IDs/columns/relationships remain in the Postgres adapter.
- Revisit aggregate ownership only when a real transactional invariant appears.

### 11.3 Value objects

**Disposition: NOT APPLICABLE.** `Filename`, `ByteSize`, and `Confidence` value
objects are not required by current behavior. Add one only if repeated concrete
invariants make an invalid state representable today; never add them for folder
or diagram symmetry.

### 11.4 Domain enums and events

**Disposition: NOT APPLICABLE for aggregate-raised events.** There is no rich
aggregate lifecycle that currently needs to raise events. Add domain events
only if future aggregate behavior exists; keep any real integration event
separate, publisher-owned, versioned, and post-commit.

### 11.5 Domain services

**Disposition: NOT APPLICABLE.** Current orchestration correctly lives in the
application workflow. Introduce a pure domain service only if future concrete
logic spans multiple real domain objects with zero I/O.

### 11.6 Optional command/query decomposition

This is a future refactor only when concrete complexity or behavior justifies
it; it is not a blocker to this change. Existing commands/queries remain
transport- and persistence-neutral. Decompose oversized workflows only when the
result creates a clearer behavior boundary, without generic handler frameworks.

### 11.7 Application capability ports

**Disposition: complete for current use cases.** Add object storage,
event/publication, mailer, identity/security, DNS/network, or other ports only
when a real consuming workflow requires them. Use canonical kernel clock/ID
ports rather than duplicate feature protocols unless semantics differ.

`UnitOfWork` remains rejected until at least two use cases need the same narrow
transaction abstraction. Do not add a generic UoW simply to match a diagram.

### 11.8 Adapter completion

Current source ownership is accepted: SQLAlchemy models live in outbound
persistence adapters, mappers stay beside adapters, clients/pools remain
composition-owned, messaging wire definitions stay in
`app.platform.messaging`, and clock/ID implementations remain canonical.
Adapter contract tests are verification follow-up where multiple
implementations of the same port exist, not additional source architecture.

### 11.9 Presentation completion

Presenter extraction is a future refactor only when mapping becomes
non-trivial; it is not a blocker to this change. Routers must remain thin, wire
DTOs stay in `adapters/inbound/http/`, per-request composition stays at the
inbound edge, singleton resources stay in lifespan, and global middleware stays
under `src/app/platform/http/middleware/`.

### 11.10 Integration events

**Disposition: NOT APPLICABLE without an actual consumer.** Do not create
speculative contracts or integration events. When a real cross-slice reaction
exists, define a publisher-owned versioned schema under
`features/<publisher>/contracts/*_v1.py` and stage it after commit through the
outbox.

---

## 12. Updated feature disposition

| Slice | Current state | Remaining canonical work |
|---|---|---|
| `documents` | Application workflow plus persistence-neutral read entities is the intentional model; focused source inventory is 0 | No rich aggregate/value objects/domain events/domain services required; worktree verification passes |
| `auth` | Public seam, workers, DTO ownership, profile delegation, application ports, and Postgres tenancy ORM move landed; focused source inventory shows application and domain boundary violations at 0 | Worktree verification passes |
| `agent_saul` | Graph correctly stays at root; transcript persistence points inward; framework runtime state is outside domain; focused application/domain inventory is 0 | Service decomposition is optional on concrete complexity/behavior need; worktree verification passes |
| `crawler` | Ports and worker adapters exist; application/domain focused metrics currently clean | Preserve the clean boundary; add new ports only for concrete capabilities |
| `search` | Repository, embeddings, and job-queue ports exist; worker ownership landed | Preserve boundaries; no speculative rewrite |
| `billing` | Subdomain-oriented behavior remains intentional | Do not convert without a concrete boundary violation |
| `users` | Folded into auth | No separate slice work |
| `profile` | Hexagonal structure and auth public seam landed | Keep public-only auth boundary enforced |
| `health` | Probe ports/adapters and inbound HTTP exist | Keep application driver-independent |
| `audit` | Domain/application/Postgres adapter/public seam landed | No versioned event required without an actual consumer |

### 12.1 Repository-wide target organization

The desired end state is the following. This is the repository-wide map, not a
requirement to create empty folders.

```text
src/app/
|-- main.py
|-- server.py
|-- entrypoints/                    # API, worker, scheduler, relay process roots
|-- kernel/                         # pure shared vocabulary and algebra
|   |-- clock.py
|   |-- ids.py
|   |-- errors.py
|   |-- enums.py
|   |-- models.py
|   `-- tenancy.py
|-- platform/                       # LANDED technical plumbing, zero domain rules
|   |-- module.py
|   |-- config/
|   |-- observability/
|   |-- resilience/
|   |   `-- rate_limit/
|   |-- db/                         # includes PostgreSQL diagnostics
|   |-- blob/
|   |-- broker/
|   |-- http/                       # middleware, envelope, result, upload validation
|   |-- graph/
|   |-- search/
|   |-- mailer/
|   |-- outbox/
|   |-- messaging/
|   `-- worker/
|-- capabilities/                   # LANDED feature-free shared capabilities
|   |-- ai/                         # includes LangChain/LangGraph runtime
|   |-- extraction/
|   `-- retrieval/
`-- features/
    |-- audit/
    |-- auth/
    |-- billing/
    |-- crawler/
    |-- documents/
    |-- health/
    |-- profile/
    |-- search/
    `-- agent_saul/
```

Normalization against the requested example:

- Python packages use `adapters/inbound/` and `adapters/outbound/`, not
  `adapters/in/` and `adapters/out/`; `in` is a Python keyword and cannot appear
  in a normal import statement.
- `returns.result` remains the only Result algebra. There is no target
  `kernel/result.py`.
- The canonical clock and ID ports remain in `app.kernel`; features do not
  duplicate identical `Clock`/`IdGenerator` protocols.
- `module.py` exposes the canonical lazy `MODULE = Module(...)` descriptor with
  route/consumer/schedule factories. It does not introduce a dependency
  injection container or eager `register(deps)` side effects.
- Middleware is global under `app.platform.http.middleware`; it is not copied
  into each feature.
- A generic Unit of Work remains rejected until multiple real use cases need the
  same transaction abstraction. Narrow transaction ports are allowed.

### 12.2 Current completion against the target

| Target element | Current state |
|---|---|
| `entrypoints/` | Landed |
| Pure `kernel/` vocabulary | Mostly landed; Result correctly remains external |
| `platform/` physical namespace | Landed; all listed technical subsystems are canonical there |
| `capabilities/` physical namespace | Landed for feature-free AI, extraction, and retrieval |
| Legacy technical namespaces | None tracked for `shared`, `connections`, `worker`, `config`, `observability`, `resilience`, `middleware`, `ai`, `retrieval`, or `extraction` |
| Feature `module.py` | 8 of 9 slices; billing is the exception |
| Feature `public.py` | 3 of 9 slices: audit, auth, documents |
| Versioned feature `contracts/` | 0 slices; create only for real published events |
| Domain/application/adapters rings | Focused application/domain source inventory is 0 for the named slices |
| Inbound/outbound adapter naming | Canonical for Auth, Documents, Search, Crawler, and Agent Saul |
| CQRS command/query split | Partial in documents, auth administration, and profile |
| Jobs owned by feature slices | Landed for auth, search, crawler, documents, Agent Saul |
| Import contracts | Verified: 22 kept, 0 broken |
| Subscribers to other slices' contracts | Not systematically modeled |
| In-memory adapter implementations | Inconsistent; many remain test-local fakes |
| Reusable adapter contract tests | Present for audit; not systematic |
| Redundant feature `events.py` / `gateway.py` stubs | Not applicable and deleted; recreate only for concrete behavior |

Approximate status:

- The physical modular/vertical-slice organization is source-landed.
- Source implementation is complete by explicit disposition. Rich modeling,
  application-service/CQRS decomposition, presenters, and versioned contracts
  are future refactors only when concrete need appears.
- Remaining work is verification, including review of known composition edges;
  sections 15 and 16 are authoritative.

### 12.3 Canonical feature-slice template

Every feature may use the following slots. A folder is created only when it has
real behavior; no reserved empty package is required.

```text
features/<feature>/
|-- module.py                         # lazy routes, consumers, schedules
|-- public.py                         # only synchronous cross-slice surface
|-- contracts/                        # publisher-owned, versioned wire events
|   `-- <event_name>_v1.py
|-- domain/
|   |-- entities/
|   |-- value_objects/
|   |-- enums.py
|   |-- events.py
|   |-- services.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/
|   |-- queries/
|   |-- jobs/                         # trigger-agnostic background use cases
|   |-- ports/
|   |-- dto/
|   |-- subscribers/                  # reactions to other slices' contracts
|   `-- services.py                   # only where command/query split is premature
`-- adapters/
    |-- inbound/
    |   |-- http/                     # router, DTO, presenter, dependencies
    |   |-- websocket/
    |   |-- consumer/                 # Celery or other broker entrypoints
    |   |-- schedule/                 # scheduler entrypoints/descriptors
    |   `-- cli/
    `-- outbound/
        |-- postgres/                 # models, repository, mapper, read adapters
        |-- mongodb/
        |-- redis/
        |-- graph/
        |-- storage/
        |-- email/
        |-- identity/
        |-- messaging/
        |-- memory/                   # deterministic in-memory port adapters
        `-- porttest/                 # reusable port contract suites
```

Rules for this template:

- `domain/` imports only stdlib, Pydantic, `returns.result`, its own domain, and
  `app.kernel`.
- `application/` imports domain, its own ports/DTOs, kernel, and another slice's
  `public.py` or versioned contracts. It never imports adapters/API/worker.
- `adapters/inbound/` converts transport/broker input into application DTOs.
- `adapters/outbound/` implements domain repositories and application ports.
- API wire DTOs never flow inward. Application DTOs may be wrapped by API DTOs.
- `public.py` exports only symbols used by another slice. It is not a god facade.
- `contracts/` is append-only and versioned. Do not add an empty contracts
  directory.
- `jobs/` contains trigger-agnostic use cases; Celery decorators remain in
  inbound consumer adapters.
- `subscribers/` contains application reactions to contracts published by
  another slice; transport binding remains inbound.
- `memory/` implements the same port as real adapters and runs the same
  `porttest/` contract suite.

### 12.4 Documents accepted blueprint

```text
features/documents/
|-- module.py
|-- public.py
|-- domain/
|   |-- entities/
|   |   |-- document.py               # persistence-neutral read entity
|   |   `-- chunk.py                  # persistence-neutral read entity
|   |-- enums.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/
|   |-- queries/
|   |-- ingestion/
|   |-- retrieval/
|   |-- evidence/
|   |-- ports/
|   |-- dto/
|   `-- services/
`-- adapters/
    |-- inbound/
    |   |-- http/
    |   `-- worker/
    `-- outbound/
        |-- postgres/
        |   |-- models.py              # only SQLAlchemy home
        |   |-- document_repository.py
        |   `-- mappers.py
        |-- audit/
        `-- document_source/
```

Documents boundary and ORM source implementation in R6, R7, and R10 has
landed. Its application workflow and pure read entities are the intentional
model, not an incomplete behavior-rich aggregate. Worktree verification passes.

### 12.5 Auth target blueprint

```text
features/auth/
|-- module.py
|-- public.py
|-- contracts/
|   |-- account_registered_v1.py      # only with a real subscriber
|   `-- account_role_changed_v1.py
|-- domain/
|   |-- entities/user.py
|   |-- value_objects/
|   |-- enums.py
|   |-- events.py
|   |-- services.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/                     # register, password, role/status admin
|   |-- queries/                      # account, sessions, admin users
|   |-- jobs/                         # email/revocation use cases
|   |-- ports/                        # accounts, sessions, tokens, passwords, tenancy
|   |-- dto/
|   `-- subscribers/
`-- adapters/
    |-- inbound/
    |   |-- http/
    |   |-- websocket/
    |   |-- consumer/
    |   |-- schedule/
    |   `-- cli/
    `-- outbound/
        |-- mongodb/                   # account/session documents and repositories
        |-- postgres/                  # tenant models and repositories
        |-- redis/                     # session/index adapters
        |-- identity/oauth/
        |-- security/                  # password/token implementations
        |-- email/
        |-- memory/
        `-- porttest/
```

Auth boundary and ORM source implementation in R1-R5 and R9 has landed. Admin
users remain an auth application projection, not a separate feature; worktree
tests and gates pass.

### 12.6 Agent Saul target blueprint

```text
features/agent_saul/
|-- module.py
|-- public.py                         # create only for real cross-slice callers
|-- contracts/
|   |-- run_completed_v1.py           # only with a real subscriber
|   `-- review_requested_v1.py
|-- domain/
|   |-- entities/
|   |-- value_objects/
|   |-- enums.py
|   |-- events.py
|   |-- services.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/                     # start, resume, cancel, review decisions
|   |-- queries/                      # status, transcript, export
|   |-- jobs/                         # sweep/consolidation use cases
|   |-- ports/                        # documents, transcript, memory, locks
|   |-- dto/
|   |-- subscribers/
|   `-- transcript/
|-- graph/                            # deliberate feature-root runtime exception
`-- adapters/
    |-- inbound/
    |   |-- http/
    |   |-- websocket/
    |   |-- consumer/
    |   `-- schedule/
    `-- outbound/
        |-- postgres/
        |-- redis/
        |-- documents/
        |-- memory/
        |-- graphiti/
        |-- cognee/
        `-- porttest/
```

The LangGraph runtime stays at the feature root, and its framework state types
no longer leak into domain. R8 and R11 are source-complete. Service
decomposition is optional on concrete need; unit verification passes.

### 12.7 Crawler target blueprint

```text
features/crawler/
|-- module.py
|-- public.py                         # only if another slice calls crawler sync APIs
|-- contracts/
|   |-- crawl_completed_v1.py         # only with a real subscriber
|   `-- crawl_failed_v1.py
|-- domain/
|   |-- entities/crawl_job.py
|   |-- value_objects/url.py
|   |-- enums.py
|   |-- events.py
|   |-- services.py                   # pure egress/policy decisions only
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/                     # create/cancel crawl
|   |-- queries/                      # status/pages/chunks/search
|   |-- jobs/                         # execute crawl use case
|   |-- ports/                        # crawler, DNS/egress, job store, queue
|   |-- dto/
|   `-- subscribers/
`-- adapters/
    |-- inbound/http/
    |-- inbound/consumer/
    |-- outbound/crawl4ai/
    |-- outbound/proxy/
    |-- outbound/redis/
    |-- outbound/dns/
    |-- outbound/memory/
    `-- outbound/porttest/
```

Crawler application/domain focused dependency metrics are currently clean.
Keep them clean; do not restructure solely for folder symmetry.

### 12.8 Search target blueprint

```text
features/search/
|-- module.py
|-- public.py                         # only when cross-slice sync use appears
|-- contracts/
|   `-- search_document_indexed_v1.py
|-- domain/
|   |-- entities/
|   |-- value_objects/
|   |-- enums.py
|   |-- events.py
|   |-- services.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/ingest_document.py
|   |-- queries/search.py
|   |-- queries/rag.py
|   |-- jobs/
|   |-- ports/                        # repository, embeddings, job queue
|   |-- dto/
|   `-- subscribers/
`-- adapters/
    |-- inbound/http/
    |-- inbound/consumer/
    |-- outbound/postgres/
    |-- outbound/redis/
    |-- outbound/embeddings/
    |-- outbound/messaging/
    |-- outbound/memory/
    `-- outbound/porttest/
```

Search already has repository, embedding, and job-queue ports. Remaining work
is use-case decomposition only where module size/behavior justifies it.

### 12.9 Profile target blueprint

```text
features/profile/
|-- module.py
|-- public.py                         # only for real cross-slice use
|-- contracts/
|   `-- profile_updated_v1.py         # only with a real subscriber
|-- domain/
|   |-- entities/profile.py
|   |-- value_objects/
|   |-- enums.py
|   |-- events.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/
|   |-- queries/
|   |-- ports/                        # profile store, auth credential capability, storage
|   |-- dto/
|   `-- subscribers/
`-- adapters/
    |-- inbound/http/
    |-- outbound/mongodb/
    |-- outbound/auth/
    |-- outbound/storage/
    |-- outbound/memory/
    `-- outbound/porttest/
```

Profile's auth public-only boundary is landed and must remain enforced.

### 12.10 Health target blueprint

Health is an application/probe slice and does not need fake aggregates or value
objects.

```text
features/health/
|-- module.py
|-- public.py                         # only if another slice consumes health state
|-- application/
|   |-- queries/get_health.py
|   |-- ports/probes.py
|   `-- dto/
`-- adapters/
    |-- inbound/http/
    |-- outbound/postgres/
    |-- outbound/mongodb/
    |-- outbound/redis/
    |-- outbound/neo4j/
    |-- outbound/celery/
    |-- outbound/system/
    |-- outbound/memory/
    `-- outbound/porttest/
```

The current health slice substantially matches this shape.

### 12.11 Audit target blueprint

```text
features/audit/
|-- module.py
|-- public.py
|-- contracts/
|   `-- audit_entry_recorded_v1.py    # only when an external subscriber exists
|-- domain/
|   |-- entities/audit_entry.py
|   |-- value_objects/
|   |-- enums.py
|   |-- events.py
|   |-- services.py
|   |-- repositories.py
|   `-- errors.py
|-- application/
|   |-- commands/record.py
|   |-- queries/list.py
|   |-- jobs/
|   |-- ports/
|   |-- dto/
|   `-- subscribers/
`-- adapters/
    |-- inbound/http/                 # only if audit HTTP endpoints are required
    |-- inbound/consumer/
    |-- outbound/postgres/
    |-- outbound/memory/
    `-- outbound/porttest/
```

Audit is the closest current reference slice. Do not add empty inbound or
contract packages without a real endpoint/event.

### 12.12 Billing target blueprint and explicit exception

Billing remains subdomain-oriented by D9. Do not mechanically flatten or
re-slice it merely to match the generic tree.

```text
features/billing/
|-- module.py                         # add when billing routes/jobs/schedules use Module discovery
|-- public.py                         # only exported cross-slice billing capabilities
|-- contracts/                        # billing-owned versioned events
|-- payments/
|-- subscriptions/
|-- invoices/
|-- credits/
|-- dunning/
|-- plans/
|-- providers/
|-- webhooks/
|-- adapters/inbound/consumer/        # shared billing worker entrypoints if justified
|-- adapters/inbound/schedule/
`-- adapters/outbound/porttest/
```

Each billing subdomain keeps behavior-shaped entities/services/repositories.
Introduce inner ports at concrete leakage points; do not perform a folder-only
hexagonal rewrite.

### 12.13 Review rules for future slice changes

For each slice, record one of these explicit dispositions:

- `implemented`: folder and boundary exist with production behavior and tests.
- `not applicable`: no real concept/use case; do not create a stub.
- `planned`: named task, owner, dependency, and acceptance test exist.

These are review questions for future behavior, not blockers to the completed
source disposition:

- [ ] Domain invariants live on entities/value objects where behavior exists.
- [ ] Application commands/queries depend only inward and on ports.
- [ ] Jobs are trigger-agnostic; broker decorators are inbound adapters.
- [ ] Subscribers consume versioned contracts, not publisher internals.
- [ ] Outbound adapters implement explicit ports.
- [ ] SQLAlchemy/Beanie/Redis/network clients do not appear in domain.
- [ ] HTTP DTOs do not flow into application.
- [ ] Other slices import only `public.py` or `contracts/*_vN.py`.
- [ ] In-memory adapters and real adapters share port contract tests when both
  implementations exist.
- [ ] Routers are thin and dependency composition is explicit.

---

## 13. Ambient dependency invariant

Current status: verified in the integrated worktree.

- [x] No `datetime.now()` in feature domain modules.
- [x] No direct `uuid4` reference in feature domain modules.
- [x] `no-ambient-time-in-domain` ast-grep rule exists.
- [x] `no-ad-hoc-uuid-in-domain` ast-grep rule exists.
- [x] `Clock` and `IdGenerator` ports exist in `app.kernel`.

Regression requirements:

- [x] `ast-grep scan src/` reports zero findings.
- Never replace `datetime.now()` with a renamed domain-local wall-clock helper.
- Never inject concrete system clock/ID adapters where a port is expected.
- Add fixed clock/ID tests when future domain factories require them.

---

## 14. Enforcement status

- [x] Auth application and domain contracts are source-landed.
- [x] Documents application and domain contracts are source-landed.
- [x] Agent Saul application and domain contracts are source-landed.
- [x] Audit, Search, Crawler, Health, and Profile focused contracts are
  source-landed where applicable.
- [x] Capabilities are feature-free in source and protected by import contracts.
- [x] Ambient domain time/UUID structural rules are present.
- [x] `lint-imports` passes with 22 kept and 0 broken; structural gates pass.
- Temporary-violation mutation checks remain optional contract hardening, not a
  blocker to this verified worktree.

---

## 15. Landed source sequence and verification disposition

- [x] R1: auth personal-tenant provisioning port/adapter source implementation.
- [x] R2: auth migration/readiness ports/adapters source implementation.
- [x] R3: auth session-index Redis adapter source implementation.
- [x] R4-R5: remaining auth service/revocation ports source implementation.
- [x] R6: documents evidence persistence ports source implementation.
- [x] R7: documents aggregate repository ports/composition source implementation.
- [x] R8: Agent Saul transcript persistence port and outbound adapter.
- [x] R9: auth tenancy ORM move source implementation.
- [x] R10: documents ORM move source implementation.
- [x] R11: Agent Saul runtime/framework state moved out of pure domain.
- [x] Canonical `platform/` physical namespace and legacy namespace removal.
- [x] Feature-free `capabilities/{ai,extraction,retrieval}` organization.
- [x] Canonical inbound/outbound normalization for Auth, Documents, Search,
  Crawler, and Agent Saul, including lazy module route factories.
- [x] Focused feature/capability import contracts added.
- **NOT APPLICABLE:** rich Documents aggregate, strict transition matrix,
  `Filename`/`ByteSize`/`Confidence` value objects, aggregate-raised events, and
  domain services without future concrete behavior.
- **NOT APPLICABLE:** speculative integration events/contracts without actual
  consumers.
- **Future refactor only:** command/query/presenter and Agent service
  decomposition when concrete complexity or behavior justifies it.
- [x] Review platform worker schedule/Auth shutdown edges as composition
  adapters under the passing gates. Do not replace legitimate composition with
  speculative facades or ports.
- [x] Review inventoried cross-slice transport and provider-internal edges under
  the passing gates. No speculative facade work is required.
- [x] Existing reusable adapter contract tests pass where implemented.
- [x] Tests/fakes and focused metadata/migration-chain verification pass.
- [x] Final import enforcement, static gates, collection, and full unit suite pass.
- [x] Resolve the pre-existing live-schema convergence drift; configured DB is
  at `0035` head and `alembic check` reports no new upgrade operations.

R1-R11 and the physical platform/capabilities migration are source-landed.
Source implementation is complete by explicit user disposition. Integrated
worktree verification, including live-database schema convergence, passes;
future refactors above are not blockers to this change.

### 15.1 Latest key commits through current HEAD

- `13a6c521` - define the Agent Saul transcript repository port.
- `c66b5605` - move the canonical module descriptor to platform.
- `257008b4` - move Agent Saul transcript persistence outward.
- `c44f520e` - move Agent Saul runtime state to the feature-root graph runtime.
- `8d6ad7d4` - align Documents domain vocabulary boundaries.
- `20c27142` - organize Auth domain and public boundaries.
- `e1d2a0fa`, `a6bb1162`, `b6a7887b` - move extraction, retrieval, and AI into capabilities.
- `dae43c44`, `c4fdddd3` - organize Crawler domain vocabulary and extract the Search cache boundary.
- `af8fd6c7`, `e0c55483`, `b86e1878`, `455ed398`, `09dcd60b` - normalize Crawler, Search, Auth, Agent Saul, and Documents inbound/outbound adapters.
- `a0aeaa20` - add architecture import enforcement.
- `87b638d2` - move Auth authorization DTO ownership inward.
- `37a99a8a` - remove feature dependencies from capabilities.
- `567b6e7b`, `124752c6`, `6ccd1cba`, `af65661d`, `b1cfef62` - move outbox, external connections, HTTP runtime, messaging contracts, and worker ownership to platform.
- `de0809c9`, `5716a926`, `eb654aaf`, `599b19b9` - move observability, resilience, configuration, and rate limiting to platform.
- `df63f203` - move LangChain/LangGraph runtime into capabilities.
- `ca002e1b` - consolidate PostgreSQL runtime and diagnostics under platform DB.

---

> **WORKTREE VERIFICATION COMPLETE**
>
> Source implementation remains complete by explicit user disposition. Ruff,
> Ty, ast-grep, import-linter, focused metadata tests, collection, and the full
> unit suite pass. The pre-existing Alembic drift was resolved through separate
> schema-convergence work, and the configured database now matches `0035` head.

## 16. Verification results

The integrated worktree verification executed:

```bash
uv run ruff format --check src/ tests/
uv run ruff check src/ tests/ --output-format=concise
uv run ty check src/
uv run lint-imports
ast-grep scan src/
uv run pytest <focused tests> -q
uv run pytest tests/unit --collect-only -q
```

For ORM/model moves:

```bash
uv run pytest tests/unit/test_database_registry.py -q
uv run pytest tests/unit/test_migration_chain.py -q
uv run alembic check
```

Full unit verification:

```bash
uv run pytest tests/unit -q
```

Focused completion requires:

- [x] Focused source inventory reports application -> own
  adapter/transport/worker violations at 0; gates confirm it.
- [x] Focused source inventory reports domain purity violations at 0; gate
  confirmation is complete.
- [x] Focused source inventory reports ambient domain time/UUID at 0; gate
  confirmation is complete.
- [x] Focused source inventory reports capability -> feature imports at 0;
  gate confirmation is complete.
- [x] No incomplete untracked port/shim remains in the verified inventory.
- [x] Ruff format/check, Ty, import-linter, and ast-grep pass.
- [x] Alembic reports no schema drift: `No new upgrade operations detected`.
- [x] Unit collection is 2,789 with no collection errors.
- [x] Full unit suite passes: 2,789 passed with 69 warnings.

Current DDD disposition:

- [x] Documents intentionally uses application workflow plus
  persistence-neutral read entities; it does not claim a rich aggregate.
- [x] Rich aggregate transitions, `Filename`/`ByteSize`/`Confidence` value
  objects, aggregate-raised events, and domain services are not applicable
  without concrete future behavior.
- [x] Command/query/presenter and Agent service decomposition are future
  complexity-driven refactors, not completion blockers.
- [x] Versioned integration events/contracts are not required without actual
  consumers.
- [x] Verification confirms transport-/persistence-neutral signatures,
  outbound-only ORM ownership, thin handlers, and current composition edges.
