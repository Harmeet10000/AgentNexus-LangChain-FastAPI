> Change class: **L**.

## Change-Local ADRs

- `adr.md#ADR-001` — coherent with D1, D3 and D9.
- `adr.md#ADR-002` — coherent with D2 and D13.

## Context

Agent Saul already separates three things cleanly, and the adoption rides on that separation rather than fighting it:

- `application/service.py` drives the graph with `astream_events` v2, detects `interrupt()` pauses via `aget_state()`, and resumes with `Command(resume=...)`. `AgentSaulService` owns thread locking (`thread_lock.py`), budget (`domain/budget.py`), transcript recording (`transcript/recorder.py`) and resume-time authorization.
- **`AgentSaulService` is currently typed to the WebSocket transport and owns an interactive loop.** It is constructed with `ws_security: WebSocketSecurityService` and `ws_context: WebSocketSecurityContext`, and `run_session(self, ws: WebSocket, ...)` both drives the graph and awaits the next client command mid-turn (`application/service.py:246-266`, `:333-340`). SSE has no mid-turn command channel, so this is the real refactor boundary — not the event mapper.
- `_map_event_to_frame()` (`service.py:482`) is a **static, transport-shaped** mapper: LangGraph event → `WSOutbound` frame. It is the only place where graph events become wire facts.
- `PreparedTranscriptExport` (`transcript/export.py`) already streams rows in `(turn_seq, ordinal)` order with a keyset cursor `(turn_seq, ordinal, row_id)` and enforces ownership plus schema gating in `prepare()`.

Constraints that shape this design:

- The WebSocket path is in active use by an 86-task in-flight change (`harden-agent-saul-evidence-pipeline`) that edits the same files. This change must be additive and must not reshape WS frames.
- Authentication is a bearer access token from the `Authorization` header or the `access_token` cookie (`auth/http/dependencies.py:258`); tenant is selected by `x-tenant-id`, `?tenant_id=`, or a namespaced subprotocol, and is only a selector, never authority.
- Streaming responses already have a precedent that bypasses the shared envelope: the NDJSON export returns `StreamingResponse` with `response_model=None` and renders preflight failures through `render_result`.
- The deploy target is Python-only. Frontend builds use Bun 1.4.4; no Node
  service is deployed.

## Goals / Non-Goals

**Goals:**

- One graph-event projection, two transports, with a mechanical contract test proving they cannot drift.
- A run that survives client disconnects, page reloads and reverse proxies while paused at a human gate.
- Interrupt payloads whose accepted shape is generated from the Pydantic domain models rather than hand-maintained.
- A console that adds zero new identity, authority or transcript-of-record.
- Additive deployment: feature-flagged schema additions, rollback by flag without destructive data removal.

**Non-Goals:**

- Retiring or reshaping `WS /agent-saul/ws/{thread_id}`.
- A model/provider picker, document upload, or general chat features in the console.
- Running a Node service, or adopting CopilotKit Cloud / Assistant Cloud persistence.
- Changing graph topology, checkpoint retention, budget accounting or thread-lock semantics.
- Protocol-level support for non-Agent-Saul agents.

## Decisions

### D1 — AG-UI 1.0 over HTTP+SSE; no AG-UI custom binding over WebSocket

AG-UI 1.0 defines HTTP+SSE and HTTP+Protobuf as transports and permits custom bindings, so keeping the WebSocket would be legal. We choose SSE anyway:

- The AG-UI `HttpAgent` supplies the console's SSE transport; a custom AG-UI-over-WebSocket binding would force us to ship another client transport adapter.
- The AG-UI interrupt model is _terminal run + resume as a new run_, which is naturally an HTTP request, not a socket. Holding a socket across a human pause is exactly the failure mode observed in the current design.
- SSE needs no `Upgrade` proxying, which removes the `X-Forwarded-*` trust subtleties already encoded in `get_websocket_url()`.

_Alternatives:_ AG-UI over WebSocket (keeps `websocket_security` presence registration verbatim, but needs a custom client binding); bespoke JSON-over-SSE (no ecosystem, re-invents the spec).

**Consequence:** presence/audit currently piggybacks on `websocket_security.register_connection`. SSE runs have no socket to register; run start/finish is already recorded as audit facts, and any additional lease requirements are deferred (see Open Questions).

### D2 — Extract a transport-neutral projection, a transport port, and a start/resume phase split

Three related moves, landed together because each depends on the next:

1. **Projection.** Move `_map_event_to_frame` into `application/projection/` as a pure function `project(event, step) -> ProjectionEvent`, a **closed union** of graph facts (token delta, step started/finished, status change, state patch, interrupt opened, delegated subagent start/finish, run terminal). Both encoders end with `assert_never` over that union, so a new fact cannot be silently dropped by one transport.
2. **Port.** Introduce `application/ports/sink.py` with a `RunSink` Protocol (emit a projection event, close with a reason, and an optional presence hook). `AgentSaulService` depends on the Protocol; `WebSocketSecurityService` is no longer a constructor parameter at the service boundary — the WS adapter wraps it.
3. **Phases.** Split `run_session()` into `start_run()` (acquire lock, hydrate, drive the graph until terminal or interrupt) and `resume_run(command)` (re-authorize, resume from checkpoint, drive until terminal or interrupt). The WS adapter composes them in a loop, preserving today's await-resume behaviour, close codes and lock/T3 ordering. The SSE endpoint calls exactly one phase per HTTP request, which is what makes terminal-run interrupts natural.

_Alternatives:_ duplicate the mapping in the AG-UI module (drifts immediately); have AG-UI consume `WSOutbound` frames and translate (couples the new protocol to the deprecated shape); keep `run_session` intact and run the graph inside the SSE generator's task while polling Redis for a resume command (re-creates the socket model with none of its guarantees).

**Consequence:** this is the largest edit in the change and the only one that touches the working WS path. It is protected by a golden-frame replay test: one recorded `astream_events` capture is pushed through the refactored path and compared to the frames the current code emits, including close ordering.

**Projection boundary.** Forward occurrences in source-stream order. LangGraph's source run ID and the message chunk ID identify attribution, and successive chunks can share both IDs and the same text. An adapter may deduplicate only when it has a stable occurrence identity. An AG-UI resume opens a new wire message lifecycle. The normalized state patch carries typed state changes. The AG-UI encoder establishes a snapshot before producing RFC 6902 operations from those changes, with a fresh snapshot on reconnect or resume. The legacy WebSocket encoder continues to expose output keys on `node_end` and retains no separate patch frame.

### D3 — Model interrupts as terminal runs, and key resume on `(thread_id, interrupt_id)`

`hitl_interrupt` becomes `RUN_FINISHED { outcome: { type: "interrupt", interrupts: [...] } }`. Each `Interrupt` carries:

| Field            | Source                                                                                                           |
| ---------------- | ---------------------------------------------------------------------------------------------------------------- |
| `id`             | stable per interrupt occurrence, derived from `thread_id` + checkpoint step + interrupt index                    |
| `reason`         | the `HITLInterruptType` value (`plan_approval`, `human_review_required`, `clarification_needed`, `ocr_reupload`) |
| `message`        | the interrupt's human-readable prompt                                                                            |
| `responseSchema` | JSON Schema generated from the payload model for that interrupt type                                             |
| `metadata`       | interrupt-specific UI hint plus a typed, bounded `decisionContext`; never checkpoint data copied wholesale       |

`metadata.decisionContext` is an allowlisted projection. A plan carries a stable content-derived identity, version, at most 64 ordered steps, and only `action` and `description` are editable; step ids, input keys and dependencies are preserved. A review carries at most 64 stable finding ids, category/label/support status, at most 8 opaque evidence ids per finding, at most 8 allowed outcomes, and a required 1–128 character reason code. A resume that includes a finding id is checked against the current checkpoint and its advertised outcomes before graph resume. The context never carries evidence text, citations, quotes, explanations, plan rationale, hidden reasoning, credentials, or transcript rows. Clarification carries only its prompt (at most 4096 characters) and response bound. OCR names the fixed replace-source operation and has no destination until an application-owned same-origin or explicit allowlist configuration exists.

Resume is a new run whose `RunAgentInput.resume[]` addresses every open interrupt; the encoder validates the payload against the same schema before constructing `Command(resume=...)`. Authorization is re-resolved inside `AgentSaulService` exactly as the WebSocket path does, so no new authority path is introduced.

**Wave 1 observation.** With LangGraph 1.2.16, reopening the same paused checkpoint in a fresh graph recovered the same checkpoint ID, `metadata.step`, task path, and native `Interrupt.id`. The snapshot exposes interrupts through the task and through `snapshot.interrupts`, with no explicit standalone interrupt-index field. Derive the index from the checkpoint's recorded task interrupt order. If the production checkpointer cannot reproduce that order across a process restart, persist the public interrupt ID with the checkpoint record and resolve it against the current pause at resume. See [the spike report](spike-report.md).

_Alternatives:_ keep the socket open and await a frame (current behaviour); accept a partial resume set (leaves the graph in an ambiguous pause).

### D4 — Schema-driven contract, hand-built editors

`responseSchema` is generated from strict Pydantic response models via `model_json_schema()`. The same module builds typed presentation contexts from checkpoint data through explicit allowlists. The generic renderer is the fallback; the two gates that matter get hand-written components:

- plan approval: prefills ordered steps and stable plan identity/version; action and description are editable, while graph identity/input/dependency values are preserved; supports remove / add / reorder and reject-with-feedback;
- human review: renders stable finding metadata and opaque evidence-handle references (never evidence content), allows only advertised outcomes, and requires a reason code for an override.

`GET /api/v2/agent-saul/agui/bootstrap` is the console's same-origin authenticated-context projection. It returns only `identity_epoch`, an HMAC-SHA-256 digest over a versioned, canonical tuple of the resolved principal id, resolved tenant id, live tenant `role_revision`, validated token `authz_revision`, and session epoch (`sid`, or `jti` for stateless sessions). The HMAC key is derived directly from the existing `JWT_SECRET_KEY`; the route adds no secret requirement. Neither identity nor tenant inputs are returned, and the fingerprint is only a cache invalidation signal: each data/run operation continues to use the existing live authorization dependencies. Namespacing the HMAC input prevents reuse as a JWT MAC or as a cross-feature identifier.

The endpoint is registered only in the Agent Saul API router, hidden from OpenAPI while the feature is disabled, and its first dependency returns 404 before authentication work when `AGENT_CONSOLE_ENABLED` is false. When enabled, it requires the console marker and rejects a supplied mismatched Origin or non-same-origin Fetch Metadata value; the browser request uses same-origin credentials, `Cache-Control: no-store`, and `Vary` for credential and tenant selector headers. A valid request resolves the same live authorization context used by protected console reads. Missing/invalid authentication remains 401; invalid tenant membership remains the existing non-disclosing authorization response.

The frontend blocks the console surface until bootstrap completes, refreshes the epoch periodically, and clears run/session/transcript/draft/interrupt/cursor memory immediately on a host tenant-change event before it requests the new epoch. It also clears on fingerprint mismatch or rejected authentication. It fences outstanding reads with a generation counter so late responses cannot repopulate cleared state. A 401 causes a single sign-in redirect; 403 clears the old context and stops access without retrying or redirecting in a loop. The epoch is never persisted. The browser cannot reliably infer tenant changes from local storage or client-selected ids, so the bootstrap comparison is the authoritative change detector.

_Alternatives:_ generate every form (degrades the clause-override UX that justifies the product); hand-write every payload contract (drifts from the domain models).

### D5 — Direct AG-UI client, Bun-built static SPA, no runtime service

Frontend toolchain: Bun 1.4.4 is pinned. Its built-in TypeScript checker and
formatter are used; ESLint remains because this release's CLI does not ship
the native linter documented by newer Bun docs. The package retains the
TypeScript peer needed by `@typescript-eslint/parser`; TypeScript is no longer
a direct manifest dependency. See the [Bun 1.4.4 release notes](https://bun.sh/blog/release-notes/bun-v1.4.4).

The console is a Vite-built static bundle served from the API origin at `/console`. Bun 1.4.4 owns exact dependency pins, the text `bun.lock` v2, install, typecheck, formatter and build commands; ESLint remains the lint command because native lint is absent from this Bun release. CI uses a frozen install, audit threshold, dedupe/prune checks, and the Bun cache. The custom `RunProvider` is the sole owner of the `@ag-ui/client` `HttpAgent`, AG-UI run state, typed resume translation, abort controller, and identity-scoped clearing. Its fetch uses same-origin credentials and the console marker when calling the existing authorized `POST /api/v2/agent-saul/agui/runs`. No Copilot Runtime or second execution/state owner is deployed.

_Alternatives:_ Next.js + Node runtime (adds a second TLS/auth/log surface); a CopilotKit Python remote endpoint (the pinned Python integration exposes a separate agent endpoint and its stable-v1 documentation marks the remote endpoint SDK deprecated); `@copilotkit/react-core@1.90.2` direct-agent registration (the installed declaration labels it `agents__unsafe_dev_only`, while its supported production path requires CopilotRuntime); and pointing `runtimeUrl` at the AG-UI run POST (wrong discovery/routing contract).

**Decision amendment (ADR-006):** the compatibility investigation found no production-supported stable-v1 CopilotKit adapter that can bind its React provider to this custom `RunProvider` without introducing a second run transport/state owner. The official Python Remote Endpoints guide is in the deprecated v1 reference; its `LangGraphAGUIAgent` wraps a compiled graph and serves a distinct AG-UI endpoint, not this authorization-aware `AgentSaulService`. The official v1 Copilot Runtime model requires its own discovery/routing endpoint. The current React implementation already uses the supported AG-UI `HttpAgent` against the authorized same-origin endpoint; that direct AG-UI architecture is therefore the approved production client. Remove CopilotKit runtime packages from production dependencies and pin patched `zod@4.6.7`, which the pinned AG-UI packages declare as a supported peer. The OpenSpec requirement and task 6.2 are amended accordingly.

**Wave 1 server decision.** Go for the FastAPI AG-UI bridge with the application projection from D2. The bridge streamed text and resumed its terminal interrupt in a new run. The stock bridge produced snapshots, a generic interrupt reason, and no leading resume snapshot; the spike projected an explicit RFC 6902 state patch as a typed `STATE_DELTA`. Production projection still owns the domain interrupt schema and leading resume snapshot. The React console uses the same-origin `HttpAgent` directly; its source path and the run authorization boundary are recorded in the [acceptance record](static-acceptance.md#direct-ag-ui-production-topology-amendment).

### D6 — Same-origin cookie authentication, with explicit CSRF posture

The console is served from the API origin, so the existing `access_token` cookie authenticates both page and stream requests, and `SameSite=Lax` blocks cross-site POSTs. Run creation is a `POST` and therefore state-changing, so the endpoint additionally requires an `Origin`-matching check and a custom `X-Agent-Console` header; a missing or mismatched pair is refused. Bearer-header auth remains supported for tooling.

_Alternatives:_ separate origin + CORS + `SameSite=None` (widens cookie exposure and reintroduces the WS header problem); short-lived stream ticket exchange (an extra round trip and a new token type for no additional guarantee here).

### D7 — Transcript reads reuse the export pipeline

The JSON read endpoint wraps `PreparedTranscriptExport` with a different transport adapter: same `prepare()` preflight, same keyset cursor, same redaction representation, JSON instead of NDJSON. Pagination adds a `limit` and returns `nextCursor` / `hasMore`.

_Alternatives:_ a separate query path (re-implements ordering and redaction, and they will disagree eventually).

### D8 — Streaming responses bypass the envelope; preflight failures do not

The AG-UI endpoint returns `EventSourceResponse` (add `sse-starlette` as a direct dependency; it is already resolved transitively) once the run is authorized and started. Anything that fails **before** the first event — auth, tenant, document scope, malformed input — is answered with the normal `APIResponse` envelope via `render_result`/`http_error`. After the first event, failures become `RUN_ERROR`. This mirrors the export endpoint's existing split and keeps the envelope contract test green.

### D9 — Keep the WebSocket endpoint, mark it deprecated

The WS endpoint stays, unchanged on the wire, documented as deprecated in `docs/architecture.md` and the manual testing plan. Its removal is a follow-up change after `harden-agent-saul-evidence-pipeline` lands.

_Alternatives:_ cut over now (forces a rewrite of the in-flight change and removes the only working client).

### D10 — Cancellation is an SSE abort, and it cancels the run

AG-UI 1.0 defines no cancel event, so cancellation is expressed by aborting the HTTP request. The endpoint MUST treat an abort after `RUN_STARTED` as a cancel: stop the graph at the next safe boundary, release the thread lock, record a cancelled terminal state in the transcript, and leave the checkpoint resumable. An abort before the first event starts no run at all.

_Alternatives:_ detach and let the graph finish in the background (burns budget on legal runs the user walked away from, and leaves a terminal state nobody observed); treat abort as a Transient error and let the checkpoint stay mid-node (leaves the lock to TTL expiry).

**Persistence amendment.** `cancelled` is an additive durable `chat_session.status` value, introduced through a PostgreSQL enum migration. Existing status values and rows remain readable. Feature-flag rollback disables the new endpoints and code paths; it does not delete or rewrite cancelled facts. A cancelled transcript fact closes the abandoned HTTP phase. The associated checkpoint remains eligible for a later explicitly authorized resume, which starts a new phase and message identity. Cancellation is therefore terminal for one phase, not a claim that the checkpoint is unusable forever.

The session-list query uses a narrow persisted summary projection, updated in the same caller-owned transaction as session creation and run/interrupt/cancel/terminal transitions. It contains only tenant identity, authorized document scope, current status, updated time, attention-required, and an allowlisted interrupt reason. It never copies transcript text, interrupt prompts, or response payloads. A composite index supports tenant scope, these filters, newest-first order, and stable keyset paging. Filters run against this projection before pagination.

For AG-UI cancellation cleanup, `AgentSaulService.run_scope()` owns a short cancellation unit-of-work after abort projection and before its `finally` releases the thread lock. The Postgres cancellation writer receives the active session and updates the status summary only; it neither starts nor commits a transaction, and it never writes checkpoint fields. The graph execution and lock acquisition are outside this database transaction. This source boundary corrects the prior repository-owned `session.begin()` implementation. Abort/resume durability remains unverified until DB-backed proof runs.

Session authorization is owner-only unless an existing live role contract explicitly grants session read authority. Cross-tenant identifiers are indistinguishable from missing sessions and return not-found. A same-tenant session that exists but is not owned by the caller returns a typed refusal with no transcript or session metadata. No reviewer cross-owner grant is introduced by this change.

On bounded-buffer overflow, the server cancels only the current HTTP phase at a safe boundary, emits safe overflow telemetry, durably records `cancelled`, releases the thread lock, and leaves the last persisted checkpoint unchanged. A later authorized resume resolves and uses that persisted checkpoint; it does not infer continuation from transient in-memory events.

### D11 — Duplicate run submissions are rejected, not coalesced

AG-UI messages carry a `Message.id`. A run POST whose `(threadId, messageId)` matches an in-flight run is refused with a stable `RUN_ALREADY_ACTIVE` code instead of starting a second graph execution. A retry after a dropped stream is expressed as a resume for the same `threadId`, not as a repost.

_Alternatives:_ coalesce onto the existing run (requires a fan-out registry and changes transcript semantics); rely on `ThreadLock` alone (the lock rejects the second writer but surfaces as an opaque infrastructure error).

### D12 — Typed review overrides, added permissively for wire compatibility

`WSResumeMessage.overrides` is `list[dict[str, Any]]` today (`api/dto.py:75`), which cannot produce a meaningful `responseSchema`. Add a `ReviewOverride` model (target reference, kind, original value, override value, rationale) in `domain/state.py` and use it for both transports. To avoid breaking existing WebSocket clients, the model validates permissively (optional fields, unknown keys preserved) while the AG-UI `responseSchema` advertises the strict shape.

_Alternatives:_ keep the open dict and publish `{"type": "object"}` (the console then cannot validate, and the editor is hand-written against nothing); tighten the WS type immediately (breaks any client sending an ad-hoc dict).

### D13 — Engineering contracts that apply to every new backend module

- Service and repository methods return `Result[T, FeatureError]` per `RESULT-PATTERN.md`; new failure modes join `features/agent_saul/domain/errors.py` and every `match` over that union closes with `assert_never`.
- Pre-stream failures answer through `render_result` / `http_error`; failures after the first event become `RUN_ERROR`. No raising across the HTTP path.
- `ProjectionEvent` is a closed union; both encoders close with `assert_never`; a golden-frame test pins the WebSocket bytes before and after the refactor.
- `sse-starlette` becomes a direct dependency (already resolved transitively) and is used through one adapter module, so the SDK surface stays replaceable.
- No `except Exception` in the new packages except named degradation boundaries with `add_note` and a `# noqa: BLE001 — reason`.

### D14 — The console is a review workspace, not a chat transcript skin

The UI uses three explicit surfaces: session history, the transcript/decision workspace, and a collapsible progress rail. The accepted target is the resizable desktop workspace. Narrow-screen panels/drawers and cross-layout state preservation are retained as best-effort source behavior only: owner decision 2026-11-30 removes responsive/narrow/mobile layout from product and acceptance requirements, so it is not an archive blocker and is not claimed as observed evidence. The state model never writes content or identifiers to browser storage.

Assistant output uses one sanitized Markdown adapter with raw HTML disabled and unsafe URL schemes rejected. Streaming scroll follows only when the reviewer is already near the end; otherwise a “jump to latest” control accumulates an unread count. The composer submits on `Ctrl+Enter` / `Meta+Enter`, keeps failed drafts in memory, and creates no duplicate optimistic turn.

Session summaries carry status, updated time and an attention-required reason so history can be filtered before pagination without reading transcript content. Theme, reduced-motion and panel-size preferences are the only locally persisted UI state.

_Alternatives:_ a generic CopilotKit chat layout (does not expose long-running legal review state or gates clearly); persist the whole client store for convenient reload (creates a second transcript store and weakens erasure); render raw model HTML (turns generated content into an XSS boundary).

### D15 — SSE runs use lifecycle audit facts, not connection presence leases

The existing WebSocket presence lease answers “which sockets are connected,” while an SSE run is a finite request that can terminate at an interrupt and resume later. Registering it as socket presence would create false online state during human review. The AG-UI path therefore records structured run-start, interrupt, resume, cancel and terminal facts with correlation identifiers, and exposes active-run metrics; it does not create a WebSocket presence lease.

_Alternatives:_ reuse the WebSocket presence sorted set (misstates a paused reviewer as connected and couples the new adapter to socket infrastructure); add a separate SSE lease (duplicates active-run state without an operational consumer).

### D16 — Parse the pinned AG-UI envelope, then translate to an application command

`@ag-ui/client@1.0.5` materializes `threadId`, a generated `runId`, `tools`, `context`, `forwardedProps`, `state`, and `messages`; it may also send `protocolVersion` and `resume`. It applies received state snapshots to `HttpAgent.state` and echoes that state on subsequent requests, so after the first run `state` contains the server projection (`status`, `plan`, `step`, `document_readiness`) rather than the initial document scope. The fetch adapter normalizes SDK resume entries from `{interruptId, status, payload}` to the Agent Saul resume shape `{interruptId, value}` before POST. The inbound DTO models the exact bounded request received by FastAPI, keeps `extra="forbid"` at each object boundary, and accepts only empty `tools`, `context`, and `forwardedProps` because this endpoint has no browser tool execution or ambient-context contract.

The DTO distinguishes strict initial `RunScope` from strict bounded `ProjectedRunState`, selecting the accepted state shape based on whether `resume` is present. Projected state is removed by `to_command()` and cannot affect authorization, checkpoint lookup, or phase control. Resume authorization, current interrupt validation, and graph hydration remain based on the live authorization dependencies and fresh checkpoint reads. The validated request `runId` is propagated unchanged through the encoder into AG-UI lifecycle correlation fields; it is never used for server phase, checkpoint, or lease identities. `to_command()` passes only thread, supported messages, initial scope on new runs, and typed resume answers.

_Alternatives:_ leave `extra="forbid"` on the narrow app command at the HTTP edge (rejects the pinned client's ordinary envelope); allow/ignore arbitrary extras (accepts client-controlled metadata without semantics); strip all SDK fields in the frontend (couples correctness to a transport rewrite and hides the truthful API contract).

**Consequence:** protocol evolution fails closed until the accepted envelope and translation policy are deliberately updated together in the DTO, AsyncAPI and this decision.

### D17 — Reconstruct public origins only behind an explicit proxy trust boundary

Same-origin checks compare the serialized browser `Origin` against the request
scheme and host presented by ASGI. Uvicorn's `ProxyHeadersMiddleware` may
reconstruct the scheme only when the immediate peer matches
`UVICORN_FORWARDED_ALLOW_IPS`; the default is loopback addresses. The origin
helper consumes that reconstructed URL, canonicalizes host casing, IDNA,
IPv6, and default ports, and rejects duplicate or malformed Origin values. It
never reads or interprets forwarding headers itself. Proxies preserve `Host`
and set `X-Forwarded-Proto`; Uvicorn does not reconstruct host from
`X-Forwarded-Host`.

Cloud Run uses a deployment-only `*` value because its managed ingress is the
only path to the container and there is no stable proxy address to enumerate.
This value is not a default or portable recommendation. Caddy deployments
use a declared Compose subnet and assign Caddy the fixed peer address
`172.29.254.2`; the API container sets that exact IP as
`UVICORN_FORWARDED_ALLOW_IPS`. The settings validator canonicalizes CIDRs
before passing them to Uvicorn, whose trusted-peer matcher does not normalize
host bits itself. The application default remains loopback-only. Both HTTP and
WebSocket scheme reconstruction remain enabled through Uvicorn's proxy
middleware.

Live acceptance still must prove HTTPS browser Origin reconstruction, direct
untrusted-peer non-spoofability for Caddy, Cloud Run custom-host behavior, and
the existing WebSocket Origin contract through each deployed edge.

## Risks / Trade-offs

| Risk                                                                                                                                                                                                                                                                     | Mitigation |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| [Service split regresses WebSocket behaviour — close codes, frame order, lock release, T3 abort ordering] → golden-frame replay test from a recorded run, landed before the AG-UI endpoint is enabled; the WS adapter composes start+resume in the current loop's order. |
| [Interrupt id is not reproducible after a process restart if `aget_state()` does not expose a stable step/index] → the spike confirms the source; fallback is to persist the interrupt id on the checkpoint record and read it back at resume.                           |
| [Projection drift between transports] → one pure `project()` function plus a fixture-driven test that replays a recorded `astream_events` capture through both encoders and diffs node order, statuses, interrupt descriptors and terminal outcome.                      |
| [Runtime adapter duplicates authorization or execution] → do not introduce a runtime proxy; preserve the established `RunProvider` → same-origin AG-UI run endpoint path and document the provider incompatibility in ADR-006.                         |
| [SSE buffering / idle cuts] → `X-Accel-Buffering: no` header from the endpoint, `proxy_buffering off` and a read timeout above the longest legal run in the proxy config, plus a heartbeat interval and a reconnect test.                                                |
| [Interrupt id collisions across checkpoints] → id includes thread id, checkpoint step and interrupt index; stale ids are rejected against the live `aget_state()` interrupt set.                                                                                         |
| [Merge conflict with the in-flight hardening change] → additive files where possible, projection extraction lands first and alone, and no WS frame shape changes; rebase before apply if that change lands first.                                                        |
| [Cookie-authenticated POST is CSRF-reachable] → `SameSite=Lax` + `Origin` check + required custom header, tested with a cross-origin form post.                                                                                                                          |
| [Console becomes a second chat store] → no durable client persistence; transcript is always re-read from the API; caches cleared on logout/tenant switch; tested.                                                                                                        |
| [Schema-generated forms regress the review UX] → schema is the contract, not the renderer; the two critical gates are hand-built and covered by interaction tests.                                                                                                       |
| [New third-party dependencies churn] → exact pins for `ag-ui-protocol`, `@ag-ui/client`, `@ag-ui/core`, and a patched Zod 4 peer; no unused CopilotKit runtime dependency is carried into production.                                     |
| [Generated legal content becomes an XSS vector] → one sanitized Markdown adapter, raw HTML disabled, unsafe schemes rejected, CSP enforced, and adversarial rendering tests.                                                                                             |
| [Slow SSE clients accumulate unbounded events] → ordered bounded buffering, a measurable overflow path, safe cancellation, and resumable checkpoints.                                                                                                                    |
| [Streaming auto-scroll makes evidence review unusable] → scroll anchoring follows only near the end; otherwise show unread count and “jump to latest”.                                                                                                                   |

## Migration Plan

Additive schema migration: the change adds the `cancelled` enum label and a narrow session-summary projection/index. It does not rewrite existing session or transcript rows. Rollback disables the feature flag and leaves additive schema and data in place.

1. **Spike (completed).** The throwaway Python bridge proved AG-UI stream/resume interoperability, not production authorization or CopilotKit-provider compatibility. The follow-up stable-v1 investigation is recorded in ADR-006 and the acceptance record; direct AG-UI is the approved frontend path.
2. **Projection + port + phase split.** Land `application/projection/`, `application/ports/sink.py`, and the `start_run`/`resume_run` split; rewire the WS adapter to compose the phases. The golden-frame replay test must pass and the WS integration suite must be unchanged before this merges. Deployable alone.
3. **AG-UI endpoint.** Add `POST /api/v2/agent-saul/agui/runs` behind `AGENT_CONSOLE_ENABLED` (default off). Auth, scope narrowing, interrupt/resume and the SSE framing tests land here.
4. **Transcript read endpoints.** Add the two GETs behind the same flag; parity test against the NDJSON export.
5. **Console.** Build `apps/console/`, mount at `/console` behind the flag; serve only when built; keep `/api`, `/swagger.json`, `/metrics`, `/health` and `/api-docs` precedence intact.
6. **Deploy order:** additive migration → backend with flag off → proxy SSE config → static bundle → flag on for internal users → widen. Rollback is flag-off; retain the additive enum and summary facts, with no destructive downgrade and no WS wire change.

**Rollback:** disable the flag and unmount `/console`. Keep the additive status value and summary columns/index so rows remain readable and no durable cancellation fact is lost. The WS path and every existing endpoint behave exactly as before.

### Production artifact and origin boundary

The production console is built and tagged as an artifact independent from the
FastAPI/workers image. Production Compose runs the static artifact as `console`;
Caddy routes `/console/` to it and keeps `/api/*` on FastAPI. Both paths remain
on the browser's API origin, preserving access-token cookies and the AG-UI
Origin plus `x-agent-console` CSRF checks. The static service serves the Vite
`/console/` base, falls back to `index.html` for extensionless routes, returns
404 for missing file-like assets, marks the index for revalidation and only
immutable-caches content-hashed assets. Its CSP, nosniff and same-origin
resource policy match the optional FastAPI local static mount. FastAPI retains
that mount as a dev fallback when a local `apps/console/dist` exists; backend
images do not bundle the console. Cloud Build publishes the console image
separately, and deployment selects its tag independently from `IMAGE_TAG`.

## Open Questions

- Which telemetry naming the new endpoint uses (`saul.agui.run.*` versus reusing existing `saul_*` event names) — cosmetic, decided during implementation.
- Whether the console ever needs a locale switch. Not required by these specs; deferred.
