> Change class: **L** — adds a new public protocol surface, a static frontend and toolchain, a new authorization/transport path for the same graph, and new HTTP read endpoints over the transcript store.

## Why

Agent Saul is a resumable, interrupt-driven legal review graph, but its only client contract is a bespoke WebSocket frame protocol (`api/websocket/endpoint.py`, `api/dto.py`). That means no maintained chat UI can consume it, every client re-implements node progress, plan editing and clause overrides, and a pending human approval dies with the socket that carried it. Adopting AG-UI 1.0 as the agent↔UI contract and using the AG-UI client directly replaces a one-off protocol with a versioned specification, makes interrupts durable state instead of a live connection, and gives us a working review console without inventing a second agent runtime.

## What Changes

- Add an **AG-UI 1.0 projection** of Agent Saul runs over **HTTP + SSE**, derived from the same `astream_events` v2 projection that already feeds the WebSocket frames. One event mapper, two transports.
- Introduce a **transport port** in the agent-saul application layer and split `AgentSaulService.run_session()` into a start phase (run to terminal or interrupt) and a resume phase (run from checkpoint), so one service implementation serves both a socket that awaits a mid-turn command and a request that cannot. The WebSocket adapter composes the two phases in a loop to preserve today's behaviour exactly.
- Model human review as the AG-UI **terminal-run interrupt**: `RunFinished { outcome: { type: "interrupt", interrupts: [...] } }`, resumed by a new run carrying `RunAgentInput.resume[]`. A paused approval becomes a durable checkpoint, not an open socket.
- Emit `STATE_SNAPSHOT` / `STATE_DELTA` (RFC 6902), `STEP_STARTED` / `STEP_FINISHED`, `ACTIVITY_SNAPSHOT` / `ACTIVITY_DELTA`, and `SUBAGENT_*` so node progress, plan state and delegated work are protocol-level facts rather than UI guesswork.
- Publish the interrupt payload as a **JSON Schema per interrupt type** (`PLAN_APPROVAL`, `HUMAN_REVIEW_REQUIRED`, `CLARIFICATION_NEEDED`, `OCR_REUPLOAD`) generated from strict Pydantic response models, alongside bounded typed decision context. Plan context carries stable identity/version and ordered editable steps; review context carries stable finding ids, allowlisted metadata, opaque evidence handles and allowed override outcomes/reason limits. Raw evidence, citations, explanations, reasoning and transcript content are excluded. This includes a typed override model for `human_review_required`, which today accepts `list[dict[str, Any]]`.
- Add **transcript read endpoints** — `GET /agent-saul/sessions` and a paginated `GET /agent-saul/sessions/{session_id}/transcript` returning JSON — over the existing transcript store, preserving redaction/erasure semantics already enforced by the NDJSON export.
- Ship an **AG-UI React console** (`apps/console/`, Vite + React + TypeScript) that performs session preflight, scopes the run to authorized documents, streams the turn through the existing `RunProvider`, renders the plan/review gates, and reloads history from the transcript endpoints. The console is a static bundle; FastAPI remains the only run and authorization service.
- Pin the static frontend toolchain to Bun 1.4.4 and verify it with frozen install, lint, typecheck, build, dependency audit, and lock hygiene checks; user journeys are manually accepted without adding frontend test code.
- Treat the console as a legal-review workspace: safe Markdown rendering, stable scroll while evidence is reviewed, keyboard-first composer and gates, attention-aware history, a resizable desktop workspace, and locally persisted presentation preferences only. Narrow-viewport/drawer behavior is best-effort and de-scoped from acceptance by owner decision (2026-11-30).
- Keep `WS /agent-saul/ws/{thread_id}` working and behaviourally unchanged. It is documented as deprecated but supported; retiring it is a separate change.
- **BREAKING (internal only):** the WS frame mapper becomes a transport-neutral projection, and `AgentSaulService.run_session()` becomes a start/resume pair behind a transport port. WebSocket frame shapes, close codes and close ordering do not change; call sites and the service's constructor signature do.

## Scope / Non-Goals

In scope: the AG-UI event contract and SSE transport, interrupt/resume lifecycle, the transcript read API, the console application, authorization parity with the WebSocket path, observability for the new surface, contract tests proving both transports agree, and the deployment/static-hosting wiring.

Out of scope: removing or reshaping the WebSocket protocol; model or provider selection in the UI; a general-purpose chat product; document upload from the console; mobile/native clients; multi-agent or third-party agent support; a Copilot Runtime server or a second run-state owner; and any change to graph topology, budget enforcement, thread locking, or transcript retention policy. Narrow/mobile viewport acceptance, focused drawers, and unsent-decision preservation across viewport changes are explicitly de-scoped by owner decision (2026-11-30); the corresponding source is preserved as best-effort behavior and is not an archive blocker.

**Approved production assumptions (ADR-006):**
1. One change delivers backend projection + console; WS stays.
2. AG-UI runs over SSE; no WebSocket custom binding for AG-UI.
3. The production console is a same-origin static SPA. Its one run transport is `@ag-ui/client` `HttpAgent` inside `RunProvider`, calling the existing authorized FastAPI AG-UI endpoint; no Copilot Runtime service is added.
4. History comes from the transcript store, not from a UI-side or vendor-side store.
5. The console is served from the API origin, so the existing `access_token` cookie authenticates both HTTP and stream requests.
6. This change is additive and must not modify WS frame shapes, so it can land alongside `harden-agent-saul-evidence-pipeline`.

## Capabilities

### New Capabilities

- `agent-ui-streaming`: AG-UI 1.0 event contract for Agent Saul runs — run lifecycle, text, state, activity, subagent and interrupt events over HTTP+SSE, including resume semantics, authorization parity with the WebSocket path, and transport-equivalence guarantees.
- `agent-saul-transcript-query`: authorized listing of a caller's sessions and paginated JSON transcript reads over the existing transcript store, with redaction and erasure represented rather than reconstructed.
- `agent-console-frontend`: the AG-UI review console — session preflight and document scoping, streaming turn rendering, plan and human-review gates, history, and degradation/error behaviour.

### Modified Capabilities

None. The WebSocket contract, graph topology, budget, thread locking and transcript retention requirements are unchanged; this change adds surfaces beside them.

## Impact

- New backend package: `apps/api/src/app/features/agent_saul/api/agui/` (SSE endpoint, request/response adapters), `apps/api/src/app/features/agent_saul/application/projection/` (transport-neutral event mapping extracted from `application/service.py`), and `application/ports/sink.py` (the transport port the service writes through).
- Touched backend files: `application/service.py` (mapper extraction and the `run_session` start/resume split — the largest single edit in this change), `api/websocket/endpoint.py` (composes the two phases behind the port, behaviour unchanged), `api/http/router.py` (two GET routes and the AG-UI POST), `api/v1/__init__.py` (already includes the feature router), `domain/state.py` (typed review-override model), `main.py` / `server.py` (static mount + SSE-safe middleware), `lifecycle/lifespan.py` (runtime wiring if a client object is needed).
- New frontend application: `apps/console/` (Vite, React 19, TypeScript, Tailwind, `@ag-ui/client` and `@ag-ui/core`) plus its own lockfile and CI job.
- Dependencies: AG-UI Python protocol (`ag-ui-protocol`) and the AG-UI TypeScript client/core. `@ag-ui/client@1.0.5` and `@ag-ui/core@1.0.5` accept Zod 4 as a peer; the console pins a patched Zod 4 release. CopilotKit runtime packages are not production dependencies.
- Infrastructure: SSE must pass through the reverse proxy unbuffered (`X-Accel-Buffering: no`, `proxy_buffering off`, idle timeout above the longest run); static assets served from the API origin.
- Tests: cross-transport contract tests that replay one recorded event stream through both projections, plus authorization, redaction and interrupt-resume suites.
- Docs: `docs/architecture.md`, the manual testing plan, and a new ADR for the protocol choice.

## Risks

| Risk | Mitigation |
| --- | --- |
| Two transports drift and behave differently | The mapper is transport-neutral and single-source; a recorded-stream contract test asserts both projections emit equivalent facts. |
| Terminal-run interrupts change reconnect behaviour | Resume is keyed on `thread_id` and served by the same checkpoint resume path; an explicit test covers disconnect-during-interrupt then resume. |
| A UI runtime adds a second execution or authorization path | Keep the existing `RunProvider` and FastAPI AG-UI route as the sole run path. Stable CopilotKit v1 seams do not provide a production-supported adapter to this request-scoped service; ADR-006 records why direct AG-UI is the approved topology. |
| SSE buffering or proxy idle timeouts truncate long legal runs | Explicit proxy config in the migration plan, plus a heartbeat and a resume-on-disconnect test. |
| The service split regresses WebSocket behaviour (close codes, ordering, lock release, T3 abort) | The WS adapter composes start+resume in the same order the current loop uses; a golden-frame replay test from a recorded run asserts identical frames and close sequence before the AG-UI path is enabled. |
| Merge conflicts with `harden-agent-saul-evidence-pipeline` (same files, 86 open tasks) | Additive-only files where possible, the projection + service split lands first and alone, and HITL payload construction is untouched; rebase before apply if that change lands first. |
| A second chat store re-creates the erasure problem | The console keeps no durable history of its own; it renders from the transcript store and clears client caches on logout. |
| Paused approvals resumed by a user who lost authority | Every resume re-resolves live tenant/legal authority, identical to the WebSocket path, and is tested with a role revocation between interrupt and resume. |
| Scope creep into a general chat product | Non-goals are explicit; the console has no model picker, no upload, and no free-form tools. |
