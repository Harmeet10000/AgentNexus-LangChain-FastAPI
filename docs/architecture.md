# Architecture

The committed record of the implemented standard. The richer working rules in
`.opencode/instructions/ARCHITECTURE-RULES.md` are not version-controlled;
this file is. If the two disagree, this file describes what is enforced by
gates (`ruff`, `ty`, `lint-imports`, `pytest`).

## Model

Modular monolith. `apps/api/src/app/` is one deployable composed of feature slices
under `features/` plus shared runtime (`shared/`, `kernel/`, `resilience/`,
`retrieval/`, `connections/`, `security/`, `observability/`, `utils/`) and
composition roots (`api/`, `lifecycle/`, `worker/`, `middleware/`, `mcp/`).

Each restructured feature is hexagonal: a domain core, an application layer
around it, and adapters plus transport at the rim.

```
features/<slice>/
├── api/          # transport: HTTP routers/dependencies/DTOs, WebSocket endpoints
├── application/  # use cases, orchestration, application ports; CQRS-lite commands/ queries/ where present
├── domain/       # entities, state machines, domain errors — no framework imports
└── adapters/     # outward bindings: persistence, external services
```

Known deviations from the plain four folders:

- `features/agent_saul/graph/` — the LangGraph orchestration sits at feature
  root, beside the four layers. Graph nodes are application-side
  orchestration; they import `domain/` and are wired by `application/`.
- `features/documents/ingestion/` — the folded legacy ingest pipeline kept as
  a shim subpackage (chunking, enrichment, parsing, graphiti verifier). New
  ingestion work extends it in place; it is not a fifth layer.
- CQRS-lite: `documents` splits use cases into `application/commands/` and
  `application/queries/`. Other slices use plain application services until
  the command/query split pays for itself.

## The dependency rule

Dependencies point inward only: `api → application → domain`; `adapters →
application/domain`. Domain imports nothing outward. Shared runtime
(`shared/`, `utils/`, `retrieval/`, `connections/`) must not
import feature code — features import shared, never the reverse.

This is enforced, not aspirational: `lint-imports` reads the five contracts
in `pyproject.toml` (`[tool.importlinter]`):

1. **Reusable runtime does not import domain implementations** — `app.shared`,
   `app.utils`, `app.connections`, and `app.retrieval` cannot import
   `app.features`. The rate-limit dependency has one explicit auth-token
   adapter edge for authenticated identity resolution.
2. **Pure contracts stay free of features and workers** — `app.retrieval`
   cannot import `app.features` or `app.worker`.
3. **Web and producers do not load worker execution** — `app.api`, `app.main`,
   `app.lifecycle`, `app.connections`, `app.shared`, `app.config`,
   `app.middleware` cannot import `app.worker`.
4. **Wire schemas are independent of feature implementations** —
   `app.shared.jobs.names`, `app.shared.jobs.payloads` cannot import
   `app.features`, `app.worker`, or `app.connections`.
5. **Domain use cases do not import task entry points** — feature services and
   application layers cannot import `app.worker`.

Composition roots — `app.api`, `app.lifecycle`, `app.worker`, the database
registry, seeders — wire features by design and are deliberately absent from
every `source_modules` list. Their absence from a contract IS the exception.

### The single-segment-`*` wildcard trap

In contract 5, `app.features.*.service` matches **exactly one segment**. When
the hexagonal restructure moved use cases from `features/auth/service.py` to
`features/auth/application/service.py`, the wildcard silently stopped
matching — `lint-imports` still passed, but the new nested modules were
unprotected. Each hexagonal feature therefore carries an explicit
`app.features.<slice>.application.**` entry. When you move a module that a
contract's wildcard used to catch, add the explicit pattern in the same
commit and verify with `lint-imports` (break the rule once in a scratch
branch if you want proof the contract still bites).

## Per-feature disposition

| Feature | Disposition | Notes |
|---|---|---|
| `auth` | hexagonal | `api/{http,websocket}`, `application/` (incl. `revocation/`), `domain/`, `adapters/persistence/mongodb` |
| `documents` | hexagonal + legacy shim folded | `application/commands|queries|tools|evidence`, `adapters/persistence/postgres`; legacy ingest lives under `ingestion/` behind `api/http/legacy_ingest_router.py` (deprecation path) |
| `agent_saul` | hexagonal, graph at feature root | `graph/` beside the four layers (see above); transcript persistence under `application/transcript/` + `adapters/persistence/` |
| `crawler` | hexagonal + dedicated worker capability | `api/http`, `application/{ports,tools}`, `domain`, `adapters/{crawl4ai,proxy,persistence/redis}`; browser and egress resources are worker-process-owned |
| `billing` | subdomain-layered **by design** | not converted — see below |

## Agent Saul AG-UI run surface

Agent Saul exposes a transport-neutral run projection through the existing
application service and sink port. The AG-UI adapter accepts one run phase at
`POST /api/v2/agent-saul/agui/runs` and sends ordered Server-Sent Events. The
endpoint and same-origin `/console` experience remain default-off behind
`AGENT_CONSOLE_ENABLED`. FastAPI serves `apps/console/dist` only when the flag is on and
the built `index.html` exists; otherwise startup succeeds and `/console` stays
unavailable. Static responses apply a restrictive same-origin CSP, revalidate
the SPA document, and cache content-hashed assets immutably. A production
bundle still needs its own build-under-CSP acceptance.

The console's `RunProvider` owns one `@ag-ui/client` `HttpAgent` and sends run
and resume requests directly to that endpoint with same-origin credentials and
the `X-Agent-Console` marker. It translates typed interrupt responses, owns
abort/cancel and clears transient state when the authenticated identity epoch
changes. There is no Copilot Runtime proxy or second run-state owner; server
authorization remains in the existing FastAPI path.

The owner-authorized session read surfaces are `GET /api/v2/agent-saul/sessions`
and `GET /api/v2/agent-saul/sessions/{session_id}/transcript`. Session results
contain narrow summaries; transcript rows are separately paginated and redact
erased content. A run that reaches human input ends with a terminal interrupt
outcome. The answer is submitted as a new run request for the same `threadId`,
addressing each open interrupt id; the server re-resolves live authority before
the graph continues from its checkpoint.

The SSE response disables proxy buffering, sends comment heartbeats during
silent graph work, and owns cancellation of the bounded producer queue. A
disconnected consumer stops the phase at the next safe boundary, records the
cancelled status, and releases its thread lease. Reverse proxies must preserve
streaming, disable response buffering, and use a read timeout longer than the
longest permitted run. The repository's GCP Cloud Run service sets a 35-minute
request timeout above the 30-minute Agent Saul run budget. Cloud Run does not
expose a response-buffering switch; the SSE response already sends
`X-Accel-Buffering: no` for compatible proxies. Any separately managed proxy
must disable buffering and keep its read timeout above the configured run
budget. The checked Caddy route uses a 2,100-second stream/header budget and
relies on Caddy's immediate flush for `text/event-stream`; it deliberately does
not use negative `flush_interval`, which would keep the upstream request alive
after a client disconnect. Forwarded-header trust does not change. The existing
WebSocket protocol remains compatible and is deprecated for new clients; it
continues to use the same projection and authorization rules.

Same-origin console mutations compare the browser `Origin` with the ASGI
request URL after Uvicorn's proxy middleware reconstructs the public scheme.
The shared comparison normalizes host casing, IDNA, IPv6, and default ports;
it rejects duplicate or malformed Origin values. It does not parse forwarded
headers. `UVICORN_FORWARDED_ALLOW_IPS` defaults to `127.0.0.1,::1`, so direct
development and loopback Caddy work without trusting arbitrary peers. A
containerized Caddy deployment must configure the backend-visible Caddy peer
address or narrowly scoped CIDR and preserve the public Host while setting
`X-Forwarded-Proto`. Cloud Run's Terraform service uses `*` only within that
deployment: Cloud Run managed ingress is the only route to the container, and
the app port is not independently exposed. Any proxy trust change still needs
live HTTPS and WebSocket proof through the deployed edge.

### Forwarded-header trust for rate limits and crawler ownership

App-level client identity (the Redis rate limiter's per-IP key and crawler job
ownership) uses `FASTAPI_GUARD_TRUSTED_PROXIES`, a JSON array of IP literals or
CIDRs that is empty by default. It is deliberately separate from
`UVICORN_FORWARDED_ALLOW_IPS`: Uvicorn's list decides whether it rewrites the
ASGI socket peer from forwarded headers; the app-level list decides whether
the application parses `X-Forwarded-For` at all. A peer trusted only by Uvicorn
keeps the already-rewritten client as its identity, which is safe **only** when
the trusted ingress replaces any client-supplied `X-Forwarded-For` before
Uvicorn processes it. Uvicorn 0.50.1 selects the leftmost forwarded entry, so an
ingress that appends to a caller-supplied chain preserves the spoof. The shipped
Caddy routes replace the header with `header_up X-Forwarded-For {remote_host}`;
Cloud Run relies on managed ingress. Header replacement is a hard deployment
requirement wherever `UVICORN_FORWARDED_ALLOW_IPS` is non-empty.

When the direct peer is **not** in `FASTAPI_GUARD_TRUSTED_PROXIES`, the header is
ignored entirely and the direct peer is the identity — a client cannot forge
another user's quota bucket by sending `X-Forwarded-For`. When the peer **is**
trusted, the chain is read from the right (the hop nearest this server, which is
the proxy we actually observed) towards the left, skipping configured proxies
and entries that are not valid IPs; the first remaining IP is the client. A
chain made only of trusted or malformed entries falls back to the direct peer.
The leftmost entry is never trusted just because it is leftmost. Valid addresses
are canonicalized for rate-limit quota keys so equivalent IPv6 spellings share
one bucket; crawler ownership opts out because owner strings and idempotency
keys are persisted verbatim and must remain readable after deployment.

Deployment: direct development needs no entry. A Caddy deployment sets
`FASTAPI_GUARD_TRUSTED_PROXIES` to the backend-visible Caddy peer address or a
tightly scoped subnet, and that proxy must strip any client-supplied
`X-Forwarded-For` before appending its own hop. Cloud Run relies on managed
ingress and keeps the app-level list empty. Never use a broad range here: every
address in the list is allowed to assert a client IP. If a proxy or load balancer
fronts the app but is in **neither** `UVICORN_FORWARDED_ALLOW_IPS` nor
`FASTAPI_GUARD_TRUSTED_PROXIES`, every anonymous client collapses to that proxy's
socket peer and shares one quota bucket — one abusive client can lock out login
and registration for everyone. Configure one of the two lists to reflect the
real ingress before exposing such a deployment.

## Deployment configuration and database bootstrap

Repository-owned runtime deployment assets live under `deploy/`: the root
Compose files use `deploy/docker/` for application and crawler images and
`deploy/caddy/` for the edge configuration. Compose build contexts remain the
repository root so Dockerfiles can still copy the same application sources.

PostgreSQL schema setup belongs to the Alembic migration job. The Compose
`scripts/init-db.sql` mount was stale: that file is absent, and existing Alembic
revisions already create the required extensions (`vector`, `vectorscale`,
`pg_trgm`, `pg_textsearch`, `unaccent`, and `uuid-ossp`) where the migration
lineage requires them. The Postgres image's entrypoint init directory only runs
against a newly initialized data directory; it cannot be the deployment's
repeatable schema migration mechanism.

## Crawler execution and security boundary

The crawler is one feature with two separately specified capabilities:

- [crawler-worker-execution](../openspec/specs/crawler-worker-execution/spec.md)
  defines durable asynchronous jobs, process-local browser ownership, bounded
  persisted results, pagination, cancellation, and truthful terminal states.
- [crawler-egress-policy](../openspec/specs/crawler-egress-policy/spec.md)
  defines connection-time public-address authorization, supported schemes and
  ports, a non-bypass worker network, fixed-destination Redis access, and
  fail-closed capability preflight.

The split is architectural, not a second crawler implementation. The runtime
path is:

1. The HTTP layer validates ownership, idempotency, quotas, and the crawl
   request. `POST /api/v2/crawler/crawl` creates Redis job metadata, publishes
   a command to the dedicated `crawler` queue, and returns `202` with a
   `crawl_id`; the API process never starts Chromium.
2. A crawler worker child lazily creates one persistent event loop and one
   Crawl4AI browser capability inside that process. The browser is reused by
   sequential jobs in that child and is never shared across a fork or process
   boundary.
3. Capability provisioning succeeds only after the configured HTTP(S) boundary
   permits an operator-controlled public probe and explicitly denies a safe
   loopback probe. Unsupported schemes and ports are rejected before proxy I/O.
4. The worker writes bounded pages, chunks, status, cancellation state, and
   terminal errors to the authoritative Redis job store. The Celery result
   backend is not the crawler result store.
5. Clients retrieve data through status, paginated pages, paginated chunks,
   bounded chunk search, and cooperative cancellation endpoints. Raw page
   bodies are never returned from the creation response.

The deployment security invariant is stronger than “set `HTTP_PROXY`”. The
worker namespace MUST have no general public route. Its only control-plane
destinations are the message broker and a mutually authenticated,
fixed-destination Redis relay; public HTTP(S) leaves through the policy proxy.
The proxy and relay may be dual-homed, but neither is a generic router.

Railway private networking encrypts and isolates service-to-service traffic,
but it does not by itself remove ordinary service outbound internet access.
Consequently, the hardened crawler worker belongs on compute that can prove
deny-by-default egress (for example a network-policy-capable cluster or an
isolated VM/container network) unless Railway adds an equivalent control and
the acceptance tests prove it. The FastAPI API and other workers may still run
on Railway and communicate with the crawler cell through authenticated managed
RabbitMQ and Redis interfaces.

Capacity follows the worker process model. Each Celery crawler child owns a
browser process tree, so crawler concurrency is a memory multiplier rather than
a cheap coroutine count. Keep the default concurrency at two, size from
measured per-child peak RSS, and add replicas before raising child concurrency.
The production sizing envelope and scaling signals live in
[the Railway deployment plan](code-maintainability/railway-deployment-plan.md).

### Why billing stays subdomain-layered

`billing/` is organized by subdomain — `payments/`, `providers/`,
`subscriptions/`, `invoices/`, `credits/`, `dunning/`, `plans/`, `webhooks/` —
each owning its `service`/`repository`/`gateway`/`dto`/`events`/`router`
cluster. The seams a hexagonal conversion would produce already exist as
subdomain boundaries with explicit gateways and repositories; re-slicing the
same seams into `api/application/domain/adapters` folders would move code and
change nothing enforceable. Hexagonal layout is for slices whose internals
leaked (transport tangled with persistence), which billing's are not. Do not
convert it without a concrete violation to fix.

## The kernel rule

`app.kernel` holds pure primitives — `clock`, `ids`, `result`, `errors`,
`enums`, `tenancy` — importable from anywhere, including layers that run
below the features (the `connections → events → relay` path). Kernel modules
take no settings, no I/O clients, no feature imports. Precedent:
`kernel/tenancy.py` owns `personal_tenant_id` because the events relay cannot
import `features.auth`; `features.auth.domain.tenancy` re-exports it for
feature-internal callers instead of the relay importing a feature.

When a "shared" concept is needed by something beneath the feature layer, the
canonical definition goes to `kernel/` and features re-export — never the
other way around.

## Reserved-stub rule

A seam is created when a second implementation or a layering contract requires
it — not in anticipation. Reserved-stub packages ("Reserved: X will live
here") must never carry imports, code, or behavior: they rot, get
type-checked, and document an architecture that does not exist. The only
stub sites in the tree (`auth` and `agent_saul` `application/events.py` +
`application/ports/gateway.py`, `documents/application/ports/gateway.py`) are
deliberate docstring-only wayfinding markers, restored by explicit decision
(5f8ffc0) — adding more requires the same explicitness, and the moment a stub
grows an import it is either implemented or deleted.

## Shared subsystems

Shared subsystems follow the same inward-facing split as features when they
grow beyond one module. Example: `shared/rate_limit/` —

```
shared/rate_limit/
├── application/       # policy: scopes, window configuration
└── adapters/redis/    # fixed-window quota, GCRA throttle, FastAPI dependency wiring
```

`shared/jobs/` is the wire-schema exception: `jobs/names.py` and
`jobs/payloads.py` are contract 4's protected wire formats and must stay
dependency-free. Single-module shared utilities (e.g. `shared/upload_validation.py`)
stay flat until they need the split.

## Adding a new feature

1. Create `features/<slice>/{api,application,domain,adapters}/` (plain
   service-based layout is acceptable only if the slice is small and stays
   small; convert when transport and persistence start sharing a module).
2. Domain first: entities, state, domain errors. No FastAPI, no Redis, no
   ORM imports in `domain/`.
3. Application use cases next; outgoing calls behind ports defined in
   `application/`, implemented in `adapters/`.
4. Transport last: routers/dependencies/DTOs under `api/`. Handlers stay thin;
   they call application code and map results.
5. If the slice enqueues Celery tasks, application code imports task names
   from `shared/jobs/names.py` and never `app.worker` (contract 5).
6. Register the slice's routers in `app/api`, lifespan hooks in
   `app/lifecycle`, worker tasks in `app/worker` — composition roots only.
7. Add an explicit `app.features.<slice>.application.**` entry to contract 5
   if the slice has an application layer.
8. Mirror the layout in `tests/unit/features/<slice>/` (api → `api/`,
   use cases → `application/`, pure domain → `domain/`); a test spanning
   layers lives at the highest layer it exercises.
9. Gates: `uv run ruff check apps/api/src/ tests/`, `uv run ty check apps/api/src/`,
   `uv run lint-imports`, `uv run pytest tests/unit -q`.
