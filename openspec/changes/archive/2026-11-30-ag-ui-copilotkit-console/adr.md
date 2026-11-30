# ADRs: ag-ui-copilotkit-console

## ADR-001: Adopt AG-UI for Agent Clients

- **Status:** accepted
- **Date:** 2026-11-07
- **Supersedes:** none

### Context

Agent Saul exposes a bespoke WebSocket frame protocol for text, progress, and human review. Every new client would need to reproduce that adapter, and an approval is coupled to the lifetime of one socket. A maintained, versioned protocol is needed for resumable user-facing clients.

### Decision

Adopt AG-UI 1.0 as the long-lived agent-to-client contract for Agent Saul. Serve it over HTTP and server-sent events. Represent a human gate as a terminal interrupt outcome and resume it with a new authorized run request. Keep the existing WebSocket protocol as a deprecated compatibility surface until a separate retirement change.

### Alternatives

- Keep the bespoke WebSocket contract: rejected because every client needs a custom adapter and human pauses remain connection-bound.
- Bind AG-UI to WebSocket: rejected because it requires a custom client transport and preserves the socket-lifetime failure mode.
- Use bespoke JSON over SSE: rejected because it recreates a protocol without its ecosystem or compatibility contract.

### Consequences

- Interrupt and resume payloads become published contracts and require compatibility discipline.
- Every resume re-resolves current authority.
- WebSocket and AG-UI projections remain behaviorally equivalent while both exist.
- Future clients can consume the same protocol without adopting legacy frames.

## ADR-002: Make the Agent Run Service Transport-Neutral

- **Status:** accepted
- **Date:** 2026-11-07
- **Supersedes:** none

### Context

`AgentSaulService` currently owns WebSocket security state and waits for resume commands inside a connection-scoped loop. An HTTP/SSE request cannot use that lifecycle without duplicating lock, checkpoint, budget, transcript, and authorization logic.

### Decision

Make the application service request-scoped and transport-neutral. It emits a closed projection event union through a `RunSink` port and exposes distinct start and resume phases. Transport adapters encode those facts for WebSocket or AG-UI; the WebSocket adapter composes the phases to preserve its existing wire behavior.

### Alternatives

- Translate only at the encoder: rejected because the service would remain tied to an interactive socket loop.
- Fork the service for AG-UI: rejected because locking, budget, transcript, and authorization would drift.
- Move execution to a Redis-backed background stream: rejected because it changes request ownership and recreates connection state indirectly.

### Consequences

- Locking, checkpointing, budget accounting, transcript recording, and resume authorization have one implementation.
- The active WebSocket path requires recorded golden-frame parity before enablement.
- Adding another transport does not require another graph orchestration service.
- Phase boundaries guarantee checkpoint persistence, lock release, and an explicit terminal or interrupt outcome.

## ADR Review Verdict

- [x] Every durable decision in design.md is captured here
- [x] No decision supersedes an earlier change-local ADR
- [x] No repository-level ADR file is used

## ADR-003: Persist cancellable phases and safe session summaries

- **Status:** accepted
- **Date:** 2026-11-28
- **Supersedes:** the no-schema-migration assumption in D5 and the original rollback statement

### Context

Cancellation and session history require durable facts that are absent from the current session status enum and transcript-only query path. Deriving tenant, status, document, and attention filters by scanning transcript or interrupt payloads would disclose unnecessary data and make filtering happen after pagination.

### Decision

Add `cancelled` as an additive PostgreSQL session status and persist a narrow session summary containing tenant identity, authorized document scope, status, updated time, attention-required, and an allowlisted interrupt reason. Update the projection transactionally at session creation and lifecycle transitions. Do not copy transcript or response payloads. Preserve all legacy status values and data; feature-flag rollback leaves the additive schema and facts intact.

The cancelled fact terminates the abandoned HTTP phase. An authorized later resume opens a new phase/message and resumes from the persisted checkpoint. Overflow cancels the current phase, releases the lock, records cancellation and preserves the checkpoint.

Session reads are owner-authorized unless an existing live role contract explicitly grants session access. Cross-tenant requests return not-found; same-tenant unauthorized requests receive a typed refusal without session or transcript metadata.

### Alternatives

- Infer summaries from transcript/interrupt data: rejected because it leaks payloads into list queries and cannot safely filter before keyset pagination.
- Reuse `failed` for cancellation: rejected because caller intent and retry/resume semantics differ.
- Destructively roll back or rewrite cancellation rows: rejected because rollback must preserve durable history.

### Consequences

- A small additive migration is required before enabling the feature.
- All session lifecycle writes must update summary fields within existing transaction boundaries. AG-UI abort cleanup owns a short cancellation unit-of-work in `AgentSaulService`; the Postgres writer mutates the active transaction and does not open or commit one.
- Resume authorization remains live and the checkpoint, rather than the cancellation status, is authoritative for continuation.

**Source correction (2026-11-28).** Cancellation persistence now uses the service-owned cleanup unit-of-work. It writes `status` and `updated_at` atomically, leaves checkpoint columns untouched, exits before the `finally`-guarded lock release, and retains idempotent status-setting semantics. Task 3.12 remains open pending DB-backed abort/resume proof; source inspection alone does not establish durability.

## ADR-004: Publish interrupt context through an allowlisted projection

- **Status:** accepted
- **Date:** 2026-11-28

AG-UI interrupt metadata includes typed, bounded decision context so the console can prefill a plan and present findings without copying arbitrary graph state. Plan context includes stable identity/version, ordered steps, and the exact editable fields. Review context includes stable finding ids, allowlisted labels/status, opaque evidence-handle ids, allowed outcomes, and reason limits. Clarification context includes a bounded question and response limit. OCR context names a fixed operation and carries a null destination unless an application-owned allowlist later supplies a safe destination.

The projection excludes evidence bodies, citation/quote text, finding explanations, plan rationale, hidden reasoning, credentials, tenant identity, and transcript content. The WebSocket adapter continues to emit its original interrupt payload and frame shape; the AG-UI encoder publishes only the new context beside its existing response schema.

The console uses `GET /api/v2/agent-saul/agui/bootstrap` to obtain a server-derived opaque identity epoch. The endpoint HMACs the already-authorized principal, resolved tenant, live `role_revision`, validated token authorization revision, and session epoch with the existing JWT secret under a distinct domain prefix. It returns no raw identity or authority fields and grants no permission. It is feature-gated to 404 before auth dependencies run. The frontend waits for bootstrap before rendering sensitive state, compares epochs, clears all context-bound memory on a change or 401/403, discards stale in-flight reads, and redirects once on 401. Host logout/tenant-change events trigger immediate clearing; bootstrap provides the server-truth check. The standalone console has no configured browser upload destination, so OCR currently renders a non-navigating handoff instruction.

### Alternatives

- Publish the whole interrupt/checkpoint payload as metadata: rejected because it can contain unbounded and sensitive legal analysis.
- Put raw evidence or explanations in the review summary: rejected because evidence is dereferenced by a separate authorized service and hidden analysis is not a UI field.
- Guess `/documents` or another route for OCR: rejected because only the API upload endpoint exists in this console; no user-facing route is configured.

### Consequences

- New public context fields have explicit bounds and strict response models.
- AG-UI consumers can render typed decisions without changing the legacy WebSocket wire shape.
- A future upload link requires an application-owned destination/allowlist; the bootstrap contract supplies identity invalidation for this console.

## ADR-005: Require a supported production seam for the CopilotKit provider

- **Status:** superseded by ADR-006
- **Date:** 2026-11-28

### Context

The approved proposal requires a CopilotKit React console, but the production
run path is a same-origin AG-UI endpoint consumed by the custom `RunProvider`.
The pinned `@copilotkit/react-core@1.90.2` declarations offer direct frontend
agent registration only as `agents__unsafe_dev_only` and explicitly say that
production requires CopilotRuntime. The existing AG-UI route does not implement
the Copilot Runtime discovery and routing contract. A `runtimeUrl` pointed at
the AG-UI route would therefore be a protocol mismatch; wrapping the
development-only map would also be unsupported for production.

### Decision

Keep the custom `RunProvider` as the sole owner of AG-UI transport, run state,
typed interrupt/resume translation, cancellation, and identity-scoped clearing.
Do not configure CopilotKit with an invented Runtime endpoint or a
development-only direct-agent registration. Leave task 6.2 open until a
supported stable production adapter can bind the provider to the existing
authorized run path without creating a second transport or run-state owner.

### Alternatives

- Point `runtimeUrl` at `/api/v2/agent-saul/agui/runs`: rejected because the
  provider expects Copilot Runtime discovery/routing, not an AG-UI run POST.
- Use `agents__unsafe_dev_only`: rejected because the pinned SDK marks this
  option development-only and production requires CopilotRuntime.
- Add a new runtime endpoint that proxies or reimplements the run flow: deferred
  because no supported adapter seam is established and a second execution or
  state owner would risk bypassing the existing typed/security guarantees.

### Consequences

- CopilotKit remains an explicit product requirement; the current direct AG-UI
  console is not accepted as completion of task 6.2.
- The provider integration is blocked on a production-supported seam and a
  compatibility design that preserves `RunProvider` invariants.
- Re-evaluate against a stable release and its installed declarations, not
  release-candidate APIs or documentation for a different package version.

## ADR-006: Approve the direct AG-UI client as the production console topology

- **Status:** accepted
- **Date:** 2026-11-28
- **Supersedes:** ADR-005

### Context

ADR-005 correctly rejected pointing the stable `@copilotkit/react-core@1.90.2`
provider at the Agent Saul AG-UI run endpoint and rejected its development-only
direct-agent map. The follow-up compatibility check also tested the Python
integration already pinned by the spike. The official [v1 Python Remote
Endpoints guide](https://docs.copilotkit.ai/reference/v1/sdk/python/RemoteEndpoints)
marks that SDK deprecated; it says agents are served over AG-UI and points to
`LangGraphAGUIAgent` / `add_langgraph_fastapi_endpoint`. That adapter wraps a
compiled graph and exposes its own route. It does not bind to the request-scoped
`AgentSaulService`, its live authorization dependencies, or the existing
`/api/v2/agent-saul/agui/runs` endpoint.

The official [Copilot Runtime reference](https://docs.copilotkit.ai/backend/copilot-runtime)
defines `runtimeUrl` as a server endpoint with agent discovery and routing. The
AG-UI run POST is a specific `RunAgentInput` endpoint and does not implement
that discovery contract. Adding a Node runtime proxy would add a deployment
and transport boundary; routing it to another graph wrapper would duplicate
execution and authorization. Neither preserves the custom `RunProvider` as the
single owner of transport, typed resume, cancellation, and identity invalidation.

The official [CopilotKit v1 provider reference](https://docs.copilotkit.ai/reference/v1/components/CopilotKit)
demonstrates the stable `CopilotKit` component with a `runtimeUrl` and marks
that v1 SDK deprecated for new code. The installed `@copilotkit/react-core@1.90.2`
and `@copilotkit/core@1.90.2` declarations supplied the version-matched
configuration evidence: `agents__unsafe_dev_only` is explicitly development-only,
while the production path is the Runtime-backed provider.

The shipped AG-UI packages already provide the supported direct client path:
`@ag-ui/client@1.0.5` and `@ag-ui/core@1.0.5` both declare Zod 4 in their peer
ranges. The installed stable CopilotKit 1.90.2 declarations and the acceptance
record show that its direct registration is development-only and its supported
production configuration requires Copilot Runtime.

### Decision

Approve the existing direct AG-UI architecture as the production console
design. `RunProvider` remains the only owner of the `HttpAgent`, run state,
typed resume payload translation, abort/cancel, and identity-epoch clearing.
It calls the existing same-origin FastAPI run endpoint with browser credentials
and `X-Agent-Console`; FastAPI continues to resolve all authority and tenant
scope. The console renders text from this same stream. Retrieval feedback
remains a separate entry outside this provider.

Amend the frontend spec, proposal, and task 6.2 to require the supported AG-UI
client rather than CopilotKit provider wiring. Remove CopilotKit React from the
production web manifest. Keep the Python `copilotkit` and `ag-ui-langgraph`
pins only in an explicit, non-default spike dependency group so the historical
interoperability spike remains reproducible, not in production dependencies.
Pin `zod@4.6.7` directly: it is a patched Zod 4 version accepted by the locked
AG-UI peer ranges, so Bun resolves the same patched major without an override.
GitHub's [reviewed Zod advisory](https://github.com/advisories/GHSA-mrhx-c7xc-m3w5)
lists versions below 4.6.6 as affected and 4.6.6 as patched.

### Alternatives

- Use `agents__unsafe_dev_only`: rejected because the installed stable provider
  marks it development-only and it does not provide production runtime auth.
- Point `runtimeUrl` at the AG-UI POST: rejected because it lacks runtime
  discovery/routing and expects a different contract.
- Mount the Python v1 remote SDK: rejected because its documented endpoint is
  deprecated, its AG-UI adapter wraps a separate graph execution, and it does
  not attach to the existing authorized run service.
- Add a Node Copilot Runtime proxy: rejected because it adds another public
  transport/deployment boundary and cannot preserve RunProvider as the sole
  run-state owner.
- Adopt CopilotKit 2.0 RC: rejected because this change is pinned to stable v1
  dependencies and the RC is not a conservative production migration.

### Consequences

- Task 6.2 is complete under the amended production architecture because the
  existing AG-UI path is statically demonstrated to own streamed text, typed
  resume, cancellation, same-origin credentials, and identity invalidation.
- Live incremental delivery and end-user journeys remain in task 6.17.
- CopilotKit provider-specific UI components are not part of this console.
- No new runtime secret, service, or authority-bearing browser field is added.
- The audit blocker is resolved through a supported Zod 4 peer, not an
  override; the unignored audit must pass before task 7.7 can be checked.

## ADR-007: Trust forwarded request metadata only from an explicit proxy boundary

- **Status:** accepted
- **Date:** 2026-11-28

### Context

The browser sends an HTTPS Origin, while a TLS-terminating proxy may connect
to FastAPI over HTTP. Comparing Origin to the raw internal URL rejects valid
console writes. Trusting forwarded headers from every peer would instead let
clients spoof the request scheme.

### Decision

Run Uvicorn proxy-header reconstruction explicitly with
`UVICORN_FORWARDED_ALLOW_IPS`, defaulting to loopback. Caddy deployments set
the exact backend-visible proxy IP and overwrite `Host` and
`X-Forwarded-Proto`. Compose assigns Caddy `172.29.254.2` on a declared
subnet and sets that exact address on the API container. The settings
validator canonicalizes accepted CIDRs to network strings because Uvicorn's
peer matcher treats a host-bit CIDR literally. Cloud Run's Terraform alone
sets `*`, on the documented assumption that managed ingress is the only
network path to its container.
The shared same-origin helper compares one canonical Origin value to the
framework-reconstructed request URL and never parses forwarded headers.

### Consequences

- Direct local development remains HTTP and loopback-only by default.
- HTTP and WebSocket scheme reconstruction continue through Uvicorn's built-in
  proxy middleware.
- Cloud Run and Caddy still require live proof through their deployed ingress;
  static configuration does not mark that acceptance complete.
- Deployments outside Cloud Run must not copy its wildcard trust setting.

## ADR-007: Strictly adapt the pinned AG-UI run envelope

- **Status:** accepted
- **Date:** 2026-11-28

### Context

The accepted direct `HttpAgent` transport uses `@ag-ui/client@1.0.5`. Its
request builder sends a standard envelope with a generated `runId`, empty
`tools` and `context`, and empty `forwardedProps` in addition to the fields
Agent Saul consumes. The former HTTP DTO used `extra="forbid"` on that narrow
application shape, so valid pinned-client requests were rejected before SSE
started. Resume entries are normalized by the existing fetch adapter before
the backend receives them.

### Decision

Introduce a bounded strict wire DTO for the exact request received by FastAPI
and translate it to a separate narrow Agent Saul command. Preserve
`extra="forbid"`; accept protocol-shaped but empty `tools` and `context`, and
an empty `forwardedProps` object only. Non-empty values fail validation before
service construction. Distinguish strict initial document scope from the
server-projected AG-UI state echoed by the SDK on resume. Validate `runId` as
a UUID and propagate it only as opaque AG-UI event correlation; it cannot
select authorization, phase, checkpoint, or lease identity. Keep the existing
snake_case/camelCase scope aliases and re-resolve tenant/document authority
from authenticated server state and persisted checkpoint data.

### Consequences

- Standard SDK runs no longer fail because of protocol envelope fields.
- Browser tools and client context cannot silently acquire execution or
  authority semantics.
- Future protocol fields remain rejected until the DTO, application
  translation, AsyncAPI contract and acceptance evidence are intentionally
  updated together.
