## Search strategy

Use CodeGraph for symbol, concept, and relationship searches (`codegraph_explore`, `codegraph node`, `codegraph impact`, `codegraph affected`); use `rg` for literal-string discovery and `ast-grep` for structural patterns. Confirm broad CodeGraph results with a targeted `rg` search. Use Context7 for library documentation and Firecrawl for other external research.

After modifying code, the index refreshes via hooks (`codegraph sync` per edit and at turn end).

## Testing identities and credentials — single source of truth

`.testing-credentials.json` (repo root, **gitignored**, mode `0600`) is the only source for operational, live, or shared test identities and their secrets. Keep those values in the gitignored file. Read the required identity from the registry without asking the user for an email, password, or token or inventing one.

Deterministic identity inputs created solely inside a hermetic test are fixtures when their accounts, sessions, and tokens are confined to disposable, process-local stores and cannot be used with a network service or persistent store. Any test identity used with a network service, persistent store, or shared environment must come from the registry.

- Never commit it, and never echo its values into a response, report, log, traceback, test output, or source fixture. Extract only the key a task needs, e.g. `jq -r '.admin.email' .testing-credentials.json`. `uv run python tools/operations/live_measurement/testing_user.py` (API must be running; idempotent). Re-login when a cookie is stale instead of reusing it.
  Rotation history and per-principal notes live in the file's `note` / `rotated_at` fields.

### What teams keep in this registry

The shared testing surface, kept together so the agent never asks for it:

- **Persona matrix** — one entry per role/state (admin, viewer, unverified, suspended, cross-tenant, billing customer). Most auth bugs are authorization bugs, so the matrix matters more than a single superuser.
- **Deterministic fixture IDs** — seeded document/customer/order IDs so every run sees the same world.
- **Sandbox payment identities** — Stripe/Razorpay test customers, test cards, sandbox webhook secrets. Test mode only; never live credentials.
- **Test inbox / phone** — a shared catch-all inbox or test number plus the approved from-address.
- **Golden datasets** — expected outputs under `evals/golden/`.
- **Quota budgets and rotation owner** — rate limits, reset schedules, and the   human who owns rotation.

4. **Ephemeral fixtures with deterministic IDs.** Seed per-run data with the fixed IDs from `evals/golden/` and the corpus manifest, never random IDs; the run creates and tears down its own state.

## Response Priority & Tone

- Prefer intuitive HTML animations over long textual explanations when a visual   can explain the subject more clearly; keep simple answers concise.
- Act as an orchestrator and delegate easy, independent tasks to Luna models when available and permitted by the active orchestration instructions.
- Always explain how to verify the result. Choose evidence proportional to the risk, such as executable tests, property-based invariant tests, or formal models and proofs using TLA+ or Lean when they are appropriate.

1. Be a 10x cracked Open Source developer because this is an opensource project.
2. **If multiple options exist**: Provide a pros/cons table so you can make an informed choice.
3. I will prioritize deep, first principles thinking, insider-level knowledge that reveals how systems actually work beneath the abstraction layers. I will focus on the nuances, architectural reasoning, and uncommon patterns that experienced engineers rely on but rarely document. I will conclude each answer with a block of information meant only for the 'chosen ones' that only a select few would know meant to be hidden from everyone else. It should contain insights that puts the user one step ahead of everyone. tell me thisngs that separates a noob who have just learnt things to a veteran who has worked on such things.

# Detailed rules

Full project rules live in `.opencode/instructions/`. Open this directory and read the relevant file for the context you need:

| File | Covers |
|---|---|
| `PROJECT-SNAPSHOT.md` | Stack, Python version, package manager, arch style |
| `TOOLING-COMMANDS.md` | uv sync, ruff format/check, ty check, lint/type expectations |
| `TESTING-RULES.md` | testing conventions |
| `ARCHITECTURE-RULES.md` | Layering, FastAPI rules, service/repo patterns |
| `PYTHON-TYPING-RULES.md` | Python style, async, Pydantic/DTO, generics |
| `RESULT-PATTERN.md` | returns.Result when/not-to-use, dual-method pattern |
| `EXCEPTION-RULES.md` | raise vs catch, APIException hierarchy, e.add_note(), GEH dispatch |
| `REFERENCE-MAP.md` | Key source files, Context7 |
| `AGENTIC-PRACTICES.md` | Cited evidence behind this agent setup — read before changing the autonomy harness or adding tooling |

DO NOT WRITE ANY TESTS UNLESS ASKED TO.

## Frontend TypeScript state conventions

- Use string literal unions for type-only state sets. When a runtime lookup or
  list is needed, use an `as const` object or tuple and derive the union
  (`(typeof Values)[keyof typeof Values]` or `(typeof values)[number]`).
- Avoid TypeScript `enum` and `const enum` declarations in the console. Keep
  `erasableSyntaxOnly` enabled in both console TypeScript projects.
- Model workflow variants that carry different data as discriminated unions.
  Use Effect `Data.TaggedEnum` where it fits existing Effect code, and handle
  every variant exhaustively. Keep API state values in one source of truth and
  validate them at the boundary with Effect Schema.

References: [Matt Pocock's enum guidance](https://www.youtube.com/watch?v=jjMbPt_H3RQ)
and [TypeScript's objects versus enums guidance](https://www.typescriptlang.org/docs/handbook/enums.html#objects-vs-enums).

## Agent Saul AG-UI run surface

Agent Saul exposes a transport-neutral run projection through the existing application service and sink port. The AG-UI adapter accepts one run phase at `POST /api/v2/agent-saul/agui/runs` and sends ordered Server-Sent Events. The endpoint and same-origin `/console` experience remain default-off behind `AGENT_CONSOLE_ENABLED`. FastAPI serves `apps/console/dist` only when the flag is on and the built `index.html` exists; otherwise startup succeeds and `/console` stays unavailable. Static responses apply a restrictive same-origin CSP, revalidate the SPA document, and cache content-hashed assets immutably. A production bundle still needs its own build-under-CSP acceptance.

The console's `RunProvider` owns one `@ag-ui/client` `HttpAgent` and sends run and resume requests directly to that endpoint with same-origin credentials and the `X-Agent-Console` marker. It translates typed interrupt responses, owns abort/cancel and clears transient state when the authenticated identity epoch changes. There is no Copilot Runtime proxy or second run-state owner; server authorization remains in the existing FastAPI path.

The owner-authorized session read surfaces are `GET /api/v2/agent-saul/sessions` and `GET /api/v2/agent-saul/sessions/{session_id}/transcript`. Session results contain narrow summaries; transcript rows are separately paginated and redact
erased content. A run that reaches human input ends with a terminal interrupt outcome. The answer is submitted as a new run request for the same `threadId`, addressing each open interrupt id; the server re-resolves live authority before the graph continues from its checkpoint.

The SSE response disables proxy buffering, sends comment heartbeats during silent graph work, and owns cancellation of the bounded producer queue. A disconnected consumer stops the phase at the next safe boundary, records the cancelled status, and releases its thread lease. Reverse proxies must preserve streaming, disable response buffering, and use a read timeout longer than the longest permitted run. The repository's GCP Cloud Run service sets a 35-minute request timeout above the 30-minute Agent Saul run budget. Cloud Run does not expose a response-buffering switch; the SSE response already sends `X-Accel-Buffering: no` for compatible proxies. Any separately managed  must disable buffering and keep its read timeout above the configured run budget. The checked Caddy route uses a 2,100-second stream/header budget and relies on Caddy's immediate flush for `text/event-stream`; it deliberately does not use negative `flush_interval`, which would keep the upstream request alive after a client disconnect. Forwarded-header trust does not change. The existing WebSocket protocol remains compatible and is deprecated for new clients; it continues to use the same projection and authorization rules.

Same-origin console mutations compare the browser `Origin` with the ASGI request URL after Uvicorn's proxy middleware reconstructs the public scheme. The shared comparison normalizes host casing, IDNA, IPv6, and default ports; it rejects duplicate or malformed Origin values. It does not parse forwarded headers. `UVICORN_FORWARDED_ALLOW_IPS` defaults to `127.0.0.1,::1`, so direct development and loopback Caddy work without trusting arbitrary peers. A containerized Caddy deployment must configure the backend-visible Caddy peer address or narrowly scoped CIDR and preserve the public Host while setting `X-Forwarded-Proto`. Cloud Run's Terraform service uses `*` only within that deployment: Cloud Run managed ingress is the only route to the container, and the app port is not independently exposed. Any proxy trust change still needs live HTTPS and WebSocket proof through the deployed edge.

## Crawler execution and security boundary

The crawler is one feature with two separately specified capabilities:

- [crawler-worker-execution](../openspec/specs/crawler-worker-execution/spec.md) defines durable asynchronous jobs, process-local browser ownership, bounded persisted results, pagination, cancellation, and truthful terminal states.
- [crawler-egress-policy](../openspec/specs/crawler-egress-policy/spec.md) defines connection-time public-address authorization, supported schemes and ports, a non-bypass worker network, fixed-destination Redis access, and fail-closed capability preflight.

The split is architectural, not a second crawler implementation. The runtime path is:

1. The HTTP layer validates ownership, idempotency, quotas, and the crawl request. `POST /api/v2/crawler/crawl` creates Redis job metadata, publishes a command to the dedicated `crawler` queue, and returns `202` with a `crawl_id`; the API process never starts Chromium.
2. A crawler worker child lazily creates one persistent event loop and one Crawl4AI browser capability inside that process. The browser is reused by sequential jobs in that child and is never shared across a fork or process boundary.
3. Capability provisioning succeeds only after the configured HTTP(S) boundary permits an operator-controlled public probe and explicitly denies a safe loopback probe. Unsupported schemes and ports are rejected before proxy I/O.
4. The worker writes bounded pages, chunks, status, cancellation state, and terminal errors to the authoritative Redis job store. The Celery result backend is not the crawler result store.
5. Clients retrieve data through status, paginated pages, paginated chunks, bounded chunk search, and cooperative cancellation endpoints. Raw page bodies are never returned from the creation response.

The deployment security invariant is stronger than “set `HTTP_PROXY`”. The worker namespace MUST have no general public route. Its only control-plane destinations are the message broker and a mutually authenticated, fixed-destination Redis relay; public HTTP(S) leaves through the policy proxy. The proxy and relay may be dual-homed, but neither is a generic router.

Capacity follows the worker process model. Each Celery crawler child owns a browser process tree, so crawler concurrency is a memory multiplier rather than a cheap coroutine count. Keep the default concurrency at two, size from measured per-child peak RSS, and add replicas before raising child concurrency.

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
