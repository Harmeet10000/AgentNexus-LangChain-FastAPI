# Agent Saul

Tenant-aware, human-in-the-loop legal contract analysis on LangGraph. Saul ingests
messy real-world contracts into canonical, versioned chunks, retrieves evidence under
server-derived authorization, and produces grounded findings — every claim carried by a
verified evidence handle, every terminal state typed, nothing answered from memory.

📚 **Documentation:** Mintlify site in [`apps/docs/`](apps/docs/README.md) — `cd apps/docs` and run `npx mintlify dev` locally.

![CI](https://github.com/Harmeet10000/AgentNexus-LangChain-FastAPI/actions/workflows/test.yml/badge.svg)
[![Greptile: The War on Bugs](https://www.greptile.com/badge.svg)](https://www.greptile.com/?utm_source=oss_badge&utm_medium=readme&utm_campaign=greptile_for_open_source)

## Why this exists

Legal work has a strange cruelty to it: the most expensive human judgment sits behind a
wall of repetitive reading, clause sorting, calendar math, template comparison, and
anxious second-guessing. The people who need clarity most are usually the least able to
buy it continuously — founders signing vendor terms, families reading settlement papers,
policyholders facing claim language, small businesses trying not to discover a liability
clause after the damage is done.

Agent Saul exists to reduce that information asymmetry. Not by pretending to be a
lawyer, and not by turning legal judgment into autocomplete, but by making the
repetitive surface area small enough that humans spend their attention on the parts
that actually require judgment.

The pain in India is specific: small startups rarely have strong legal teams on call;
individuals are intimidated by fine print and legal notices; much of the work is
high-volume, low-judgment grunt work; and most contract-AI products carry US/UK
assumptions, not Indian statutes, procedures, and enforcement realities. The
high-volume surface worth automating: clause tagging, risk flagging (one-sided
indemnity, unlimited liability), deadline tracking, template comparison, stamp-duty and
jurisdiction sanity checks, "is this clause enforceable in India?"

Time is a symptom. Risk and uncertainty are the disease. The same principle governs how
_we_ build this project: agents should remove avoidable strain and the quiet dread of
"what if I chose wrong" — lifting invisible weight off people, not adding a new layer
of it.

## What it does

- **Bulletproof ingestion** — bounded uploads (size + extension checked before
  buffering) → queued Celery pipeline → canonical chunks carrying `contract_index`,
  `page_no`, `document_version`, `pipeline_version`. Terminal states are truthful:
  `completed`, `completed_with_warnings`, or `failed` — never a silent partial.
- **Scoped hybrid retrieval** — BM25/pg_trgm + pgvector fusion under
  `allowed_doc_ids` and `contract_index` scoping, with Graphiti as an _optional_
  relationship backend and coverage signal.
- **Evidence-handle security** — search returns server-issued, TTL-scoped handles;
  `read_evidence_by_id` re-authorizes on every call (run, thread, checkpoint,
  document version). Identity and scope never come from the model.
- **Grounded specialist analysis** — risk, compliance and deep-research sub-agents
  behind a ≤7-tool projection, mandatory grounding gate (handle membership →
  quoted-text substring check → entailment), typed findings, then human review.
- **Human-in-the-loop by construction** — plan approval and report review are
  LangGraph interrupts; resumes re-resolve authorization because a checkpoint can
  outlive a role change.
- **An evaluated system** — a provenance-gated evaluation corpus (105 cases, 23
  categories, dual-annotated, Cohen's κ 0.815) runs in CI with checksum, licensing
  and adjudication gates.

## How Saul reasons

### Frontend toolchain

The static console in `apps/console/` uses Bun 1.4.4. Install and verify it with the
checked-in lockfile before changing frontend dependencies:

```bash
cd apps/console
bun install --frozen-lockfile
bun check --threads 4
bun run lint
bun fmt --check
bun run build
```

The Bun version is pinned in `apps/console/.bun-version` and `apps/console/package.json`; CI uses
the same version and `bun ci`. Bun 1.4.4 provides the built-in TypeScript
checker and formatter. Its pinned CLI does not provide the newer native lint
command, so this project retains ESLint for linting. Python tooling continues
to use `uv`.

CI caches Bun's package cache against `apps/console/bun.lock`. For an offline or
prewarmed install, run `bun pm fetch` before `bun ci`; to move the exact cache
entries for this lockfile, use `bun pm cache pack <archive>` and
`bun pm cache unpack <archive>`.

Saul is a stateful, resumable, memory-aware reasoning pipeline: a distributed,
resumable, schema-driven cognitive workflow engine with controlled reasoning surfaces,
built on three layers:

1. **Memory shaping** — filters, trimming, bounded context.
2. **Runtime control** — specialist sub-agents, routing, orchestration.
3. **Execution durability** — pause, resume, retry, replay.

The mental model underneath:

- The LLM is a **stateless reasoning engine**.
- **State is the source of truth** (`LegalAgentState` and its projections).
- **Memory is indexed projections of state** — advisory surfaces, never the record.

The deepest design constraint: _if your system cannot deterministically replay a run,
you do not control your agent._ Hence the shape:

```text
Plan -> deterministic execution -> validated output -> persisted state
```

Not:

```text
LLM -> decide -> act -> hope it works
```

The orchestration maps one-to-one onto the requirements. The orchestrator plans, then
delegates to specialist sub-agents (risk, compliance, deep research) that loop over
their tool surfaces until the plan step is done; the orchestrator reviews specialist
output, handles failures, and replans when needed. Both plan approval and final report
review are **LangGraph interrupts** — humans sit inside the loop, not on top of it.
State lives in `LegalAgentState`; specialists read and write through controlled
surfaces, and every resume re-resolves server-derived authorization before any
evidence handle is honored.

### LangGraph performance rules

Do not initialize models or compile agents inside graph nodes. That is the fast path
to slow requests, memory churn, noisy traces, and production pain.

```python
# Wrong: rebuilds the runtime on every call
def research_node(state):
    model = init_chat_model("<provider:model>")
    agent = create_agent(model, tools)
    return agent.invoke(state)

# Right: compile once, execute many
research_agent = create_agent(
    init_chat_model("<provider:model>"),
    tools=[search_caselaw],
)

def research_node(state):
    return research_agent.invoke(state)
```

Model initialization can spend 100–500 ms fetching config and metadata; agent
construction adds tens of milliseconds more. Ten nodes across ten concurrent requests
become hundreds of avoidable constructions per second — and traces stop being
comparable because the runtime shape keeps being rebuilt.

The convention in this repo: models, tools, and graphs are compiled **once** at startup
(FastAPI lifespan), held on `app.state`, and passed into `graph.add_node(...)` as ready
callables. Checkpointers are wired per-workflow where isolation matters, dynamic model
selection goes through explicit lookup tables, and heavy resources are never built
inside node bodies. The graph behaves like infrastructure, not improvisation.

## Architecture

|                                                                                                                                      |                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| ![Agent Saul full architecture](docs/diagrams/agent_saul_full_architecture.svg)                                                      | ![Deployment topology](docs/diagrams/agent_saul_deployment_topology.svg)                                                                    |
| **Orchestration** — LangGraph with HITL interrupts, server-owned authorization, TTL evidence handles, mandatory grounding.           | **Topology** — Caddy → FastAPI → role-separated Celery pools → Timescale/Postgres, RabbitMQ, Redis, Neo4j, MongoDB, R2.                     |
| ![Hybrid query pipeline](docs/diagrams/hybrid_query_pipeline.svg)                                                                    | ![Memory stack](docs/diagrams/memory_stack_architecture.svg)                                                                                |
| **Query path** — deterministic scoping → hybrid fusion → optional Graphiti enrichment → answers that disclose their evidence policy. | **Memory** — durable workflow state (checkpointer, handle store) vs advisory memory (Graphiti, cognee), surfaced through a coverage signal. |
| ![Search system overview](docs/diagrams/search_system_architecture_overview.svg)                                                     |                                                                                                                                             |
| **Documents system** — bounded upload → canonical ingestion → versioned persistence → evaluation as a first-class subsystem.         |                                                                                                                                             |

## Honest status

What is real today: the ingestion pipeline with truthful terminal states and bounded
validation; the evidence-handle service; the Saul orchestration graph with HITL and a
grounding gate; the evaluation corpus and its CI gates (64 release-tier cases; 41
await human SME adjudication — the corpus is designated _candidate_, not gold, until
adjudication completes). What is pending: SME adjudication of judgment-dependent
labels (typed relationship edges landed with the retired plan's Phase D — the
[archived plan](openspec/changes/archive/2026-10-31-plan-bulletproof-ingestion.md)
carries the completion audit), retrieval unification
([mount-retrieval-graph](openspec/changes/mount-retrieval-graph/proposal.md)) and the
portfolio tool layer (see
[PLAN-agent-tools.md](openspec/changes/archive/PLAN-agent-tools.md)).

Agent Saul also has a default-off AG-UI run API at
`POST /api/v2/agent-saul/agui/runs`, with owner-scoped session and transcript
reads at `GET /api/v2/agent-saul/sessions` and
`GET /api/v2/agent-saul/sessions/{session_id}/transcript`. The same-origin
`/console` client remains behind `AGENT_CONSOLE_ENABLED`. Locally, FastAPI can
serve `apps/console/dist` when the bundle is present; production Compose serves
the independently tagged console image behind Caddy. Its Agent Saul
`RunProvider` uses the AG-UI `HttpAgent` directly; no Copilot Runtime service
is deployed. Each human interrupt terminates one run, and the client resumes by posting a new
run for the same `threadId`. The console is served only when the corresponding
feature flag is on. Its SPA document uses a restrictive same-origin CSP and
revalidation; hashed assets are cached immutably. The production
bundle still needs its build-under-CSP acceptance. The GCP Cloud Run request
timeout is 2,100 seconds above the 1,800-second run budget. Other deployment
proxies must disable buffering and allow a read timeout longer than the run;
Uvicorn trusts forwarded scheme/client headers only from the configured
`UVICORN_FORWARDED_ALLOW_IPS` peers (loopback by default). The Cloud Run
Terraform service explicitly sets `*` because managed ingress is the only path
to its container. Caddy deployments must set the setting to the exact Caddy
peer address or a tightly scoped proxy subnet; never use `*` on a host or
container deployment. The existing WebSocket interface remains compatible and
is deprecated for new clients.

## Security model

- **Server-derived authorization.** `ToolRuntimeContext`/`AuthorizationContext`
  (user, tenant, role, `allowed_doc_ids`) is constructed from authenticated claims on
  every request and WebSocket resume — client-supplied identity is never trusted.
- **Capability-shaped evidence.** Handles are short-lived, run- and version-bound,
  and mechanically invalid outside their provenance context.
- **Untrusted documents.** Document text is data, never instructions; injection
  fixtures are part of the evaluation corpus and CI.
- **Bounded inputs.** Upload size and extension are enforced before buffering;
  per-document cost/latency budgets are part of the hardening track.

## Evaluation

The [`evals/`](evals/) subsystem is CI-gated, offline and provenance-first:

```bash
# validate a gold set (provenance, checksums, adjudication state)
uv run python -m app.ai.evaluation.validate evals/golden/legal_retrieval_v2.jsonl

# run the deterministic experiment harness (console script: legal-eval)
uv run python -m app.ai.evaluation.experiment evals/experiments/legal_retrieval_smoke.json
```

The v2 corpus (`evals/golden/legal_retrieval_v2.jsonl`, 105 cases) ships with a
per-artifact provenance manifest (source URLs, licences, SHA-256, permission and
redistribution status), dual blind annotations, and an
[adjudication runbook](evals/ADJUDICATION-RUNBOOK.md). CI fails on unknown provenance,
missing checksums, unadjudicated release-quality cases, multi-contract cases without
`contract_index`, and raw binaries whose terms disallow redistribution.

## Quickstart

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), and configured
development services. Docker is optional for the local RabbitMQ and PostgreSQL
services shown below. With existing development services, use the
[console development guide](apps/console/README.md) to start FastAPI with uv
and run Vite. Start the worker for a feature when that workflow needs it.

```bash
git clone https://github.com/Harmeet10000/AgentNexus-LangChain-FastAPI.git
cd AgentNexus-LangChain-FastAPI
cp .env.example .env.development        # fill in providers + infra credentials

docker compose up -d rabbitmq timescale # local RabbitMQ + PostgreSQL/Timescale
uv sync --extra dev
uv run alembic -c apps/api/alembic.ini upgrade head             # see caveat below

make backend
make celery-ingestion                   # separate terminal — ingest your uploads
```

**Migration caveat:** the Alembic chain assumes the provisioned lineage. A brand-new
database stops at revisions whose tables predate the chain (documented in
`apps/api/src/alembic/versions/0012_*` and `0014_*`). If `upgrade head` fails past the
extensions, you are past what a fresh database can reach — use a provisioned snapshot.
Compose does not mount a Postgres entrypoint init script: the referenced
`scripts/init-db.sql` does not exist, and the Alembic revisions are the existing
source of truth for extension and schema setup. Postgres entrypoint scripts run
only while initializing an empty data directory, so they cannot replace the
one-shot migration step for an existing volume.

**Tenancy note:** new users need a personal tenant before tenant-scoped routes work
(`tools/operations/migrate_personal_tenants.py` backfills; registration-based provisioning is
tracked in [docs/server-smoke-2026-10-28.md](docs/server-smoke-2026-10-28.md) F4).

The app also runs against fully managed infrastructure (Timescale Cloud, Redis Cloud,
MongoDB Atlas, Cloudflare R2, Railway RabbitMQ) — set the `POSTGRES_*`, `REDIS_*`,
`MONGODB_*`, `RABBITMQ_*` and `S3_*` variables in `.env.development` accordingly.

### Common commands

```bash
uv run ruff check --fix && uv run ruff format   # lint + format
uv run ty check apps/api/src/                            # types
uv run pytest                                   # unit suite (integration excluded by default)
uv run pytest -m integration                    # integration (needs live services)
make test-e2e                                   # hermetic end-to-end critical journey (no live services)
make perf-gate                                  # measured RRF fusion budget (also in make selfcheck)
make coverage                                   # measured coverage gate (also in make selfcheck)
ast-grep scan apps/api/src/                              # structural rules

# worker role profiles — queue, pool, concurrency and child-recycle are
# owned by the role definition; do not add a second -Q or process-shape flag
.venv/bin/worker --role default --loglevel=info
.venv/bin/worker --role ingestion --loglevel=info
.venv/bin/worker --role crawler --loglevel=info
.venv/bin/beat --loglevel=info

# local entry points, as make targets
make backend            # FastAPI backend (BACKEND_HOST/BACKEND_PORT can override defaults)
make celery              # default worker pool
make celery-ingestion    # ingestion worker pool
make celery-crawler      # crawler worker pool
make celery-beat         # periodic scheduler
```

### End-to-end coverage

`tests/e2e/` holds the repeatable critical-journey suite. The current scenario drives
signup → email verification → verified login → authenticated profile read → logout
through the real FastAPI app (`create_app()` and its v1 routes, middleware, dependency
wiring and `AuthService`). It is hermetic: MongoDB, Redis, PostgreSQL/tenant
provisioning and the email-token edge are replaced by narrow in-memory doubles, so it
needs no `.env`, secrets, or running services and is safe to repeat in CI. The exact
command is:

```bash
make test-e2e          # uv run pytest tests/e2e/ -q -m e2e --tb=short
```

The same suite is also collected by `make coverage` and is run explicitly by the
`test` CI workflow.

## Project structure

```
apps/api/src/app/
├── api/                 # v1/v2 routers, strict response envelopes
├── ai/                  # LLM clients, embeddings, tools registry, evaluation
│   └── evaluation/      # gold-set schema, provenance validator, experiment harness
├── config/              # pydantic settings (.env.development)
├── connections/         # Postgres/Timescale, Redis, Mongo, RabbitMQ, Graphiti
├── extraction/          # Docling parsing, LangExtract (incl. two-pass relationships)
├── features/            # hexagonal slices: api/ application/ domain/ adapters/
│   ├── agent_saul/      # orchestration graph (graph/ at slice root), HITL, WebSocket
│   ├── documents/       # upload, ingestion shim, retrieval, evidence service, tools
│   ├── auth/            # accounts, tenancy, legal roles, tenant migration
│   └── …                # billing (subdomain-layered by design), crawler, health
├── shared/              # cross-feature runtime: jobs, langchain/langgraph layers, rate_limit
├── kernel/              # pure primitives: clock, ids, result, tenancy
├── retrieval/           # Graphiti integration + idempotent graph writer
├── lifecycle/           # lifespan startup policies with typed degradation
└── worker/              # Celery role profiles, task catalog, beat schedule
evals/                   # golden corpus, provenance manifest, annotations, reports
docs/                    # diagrams, runbooks, architecture.md, smoke-test findings
apps/docs/               # Mintlify documentation site
```

The modular-monolith / hexagonal-slice standard — dependency rule, the five
import-linter contracts, per-feature disposition — is recorded in
[`docs/architecture.md`](docs/architecture.md).

## Documentation

- [`apps/docs/`](apps/docs/README.md) — Mintlify documentation site
- [`docs/diagrams/`](docs/diagrams/) — architecture SVGs (this README embeds them)
- [`docs/server-smoke-2026-10-28.md`](docs/server-smoke-2026-10-28.md) — latest
  end-to-end server verification, with ranked open defects
- [`openspec/changes/archive/2026-10-31-plan-bulletproof-ingestion.md`](openspec/changes/archive/2026-10-31-plan-bulletproof-ingestion.md) — retired
  ingestion-hardening plan (north star: the pipeline never lies; delivered 2026-10-31,
  residues tracked in `openspec/changes/`)
- [`openspec/changes/archive/PLAN-agent-tools.md`](openspec/changes/archive/PLAN-agent-tools.md) —
  agent tool-set plan (tiny projection, big catalog, authority at the executor)
- [`evals/ADJUDICATION-RUNBOOK.md`](evals/ADJUDICATION-RUNBOOK.md) — how the legal
  SME adjudicates disputed labels
- [`docs/runbooks/`](docs/runbooks/) — tenant migration, upload budgets, live testing

## Acknowledgments

Built on [LangGraph](https://github.com/langchain-ai/langgraph),
[Graphiti](https://github.com/getzep/graphiti),
[LangExtract](https://github.com/google/langextract),
[cognee](https://github.com/topoteretes/cognee), [Celery](https://docs.celeryq.dev/),
[Timescale](https://www.timescale.com/) and
[Mintlify](https://mintlify.com). Public corpus documents reproduced under the
NHAI / Indian Railways / Supreme Court of India copyright policies and UK
[Open Government Licence v3](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
— attribution recorded per artifact in
[`evals/corpus/`](evals/corpus/README.md).
