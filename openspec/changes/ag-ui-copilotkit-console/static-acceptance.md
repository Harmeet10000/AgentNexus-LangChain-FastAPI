# Static Console Acceptance Record

Date: 2026-11-28

This is a source-path acceptance record for work that can be demonstrated without
starting the backend, using a database, or adding/running a test suite. It does
not claim live browser acceptance.

Entries below preserve earlier point-in-time results. The later direct AG-UI
topology amendment supersedes the earlier CopilotKit provider and Zod 3
dispositions; use its recorded verification for the current dependency graph.

## Demonstrated source paths

- `apps/console/src/api.ts` sends same-origin JSON requests with `credentials: "include"`
  and loads session summaries and transcript pages from the committed API paths.
- `apps/console/src/App.tsx` blocks runs unless every selected document is in a ready
  ingestion state, performs session preflight before run submission, filters
  session history, appends cursor pages, and keeps the selected transcript
  separate from the paginated session list.
- `apps/console/src/progress.ts` reduces AG-UI run, step, activity, state and terminal
  events into a progress model; `apps/console/src/App.tsx` renders that model outside the
  assistant text area.
- Transcript rows render in response order. Redacted rows remain visible with
  an “Erased turn” label and no reconstructed content.
- The current console source does not write to `localStorage` or
  `sessionStorage`; streamed text and selection remain in component memory.
- The Vite production build uses `/console/` and emits separately named React
  and AG-UI vendor chunks.
- The AG-UI wire DTO accepts only the strict initial `RunScope` on a new run
  or the bounded `ProjectedRunState` echoed by `HttpAgent` on resume. The
  adapter discards projected state before `RunCommand`; resume scope is checked
  against current authorization and the fresh owner-scoped checkpoint. The
  validated client `runId` is used only by the SSE encoder for correlation.
- Compose pins Caddy to `172.29.254.2` on its declared `172.29.254.0/24`
  network and sets that exact peer in `UVICORN_FORWARDED_ALLOW_IPS`. Settings
  canonicalize CIDR host bits before Uvicorn receives the value. The shared
  Origin guard compares only against the ASGI-reconstructed scheme/host and
  rejects malformed or duplicate Origin values. Cloud Run's explicit `*`
  remains deployment-only under the managed-ingress-only assumption.

## Gates run

- `bun --version` → `1.4.4`
- `bun check --threads 4` → passed
- `bun run lint` → passed
- `bun fmt --check` → passed
- `bun run build` → passed; largest emitted JavaScript chunk was 223.08 kB
- `bun dedupe --check` → passed
- `bun prune --check` → passed

## Not demonstrated

The backend was not started and no browser walkthrough was run. Incremental
live streaming, interrupt decisions, resume/cancel behavior, tenant switching,
authentication redirects, keyboard-only journeys, screen-reader behavior,
responsive drawer behavior, and rendered CSP compatibility remain open until
their documented live acceptance can be performed. The static code inspection
does not substitute for those observations.

The proxy configuration was reviewed statically; no Compose deployment was
started. A live spoofed-forwarded-header check from an untrusted peer and an
HTTPS browser-Origin check through Caddy or Cloud Run remain outstanding.

The high-severity Bun audit gate is also still blocked by the transitive
`zod@3.25.76` finding `GHSA-mrhx-c7xc-m3w5`; the current locked AG-UI/CopilotKit
dependency ranges require Zod 3 and `bun update zod` found no compatible update.

## Frontend implementation pass

Date: 2026-11-28

The source now follows the production `@ag-ui/client` `HttpAgent` path to the
same-origin AG-UI run endpoint. Resume decisions travel through that client;
the fetch adapter maps AG-UI's `ResumeEntry.payload` field into this backend's
typed `{ interruptId, value }` adapter shape. This narrow translation was
confirmed against the pinned client declarations and the backend DTO. No
CopilotKit GraphQL runtime URL is configured because this backend exposes the
AG-UI HTTP endpoint directly.

Source inspection also covered these paths:

- Start and resume calls use `HttpAgent`; only one request can be in flight per
  console provider. Abort state is explicit, and retry controls are offered for
  retryable run errors and cancelled phases. Non-retryable errors display the
  stable server code.
- Interrupt payloads are checked against the published JSON Schema subset,
  including required keys, enums, array bounds, nested `$ref` definitions,
  `anyOf`, `allOf`, and the plan's conditional requirement. Plan steps can be
  edited, removed, added, and reordered. Human review decisions support
  per-finding override payloads; the current server descriptor does not include
  structured finding/evidence data, so the console cannot prepopulate those
  facts.
- Clarification and OCR handoff responses use their typed `feedback` field.
  OCR remains a link handoff and starts no upload.
- Assistant and transcript content render through one bounded React renderer.
  It emits no HTML, allows only HTTP(S) links with `noopener noreferrer`, caps
  link count and displayed characters, and copies the source text rather than
  hidden UI text. Partial output remains ordinary React text while it streams.
- The composer keeps its draft in component memory and supports Ctrl+Enter /
  Meta+Enter. The transcript follows output only when the reader is near the
  end; otherwise a keyboard-accessible unread update count and jump control are
  available.
- `GET /api/v2/agent-saul/agui/bootstrap` is gated before auth resolution when
  the feature flag is off and returns one `identity_epoch` when enabled. The
  server derives it from the authenticated principal, resolved tenant, live
  authorization revision, and session epoch using a namespaced HMAC under the
  existing JWT secret; the payload does not expose any derivation input.
- The app withholds the console UI until bootstrap resolves. Epoch changes,
  logout, tenant-change, 401, and 403 paths clear the run provider, assistant
  output, session and transcript rows, drafts, selected documents, interrupts,
  and pagination cursors. Request-generation checks discard outstanding read
  responses after invalidation. A 401 dispatches one sign-in redirect; 403
  clears and stops access without a retry or redirect loop. Bootstrap uses
  same-origin credentials and no-store caching. These are source-path findings;
  they do not claim a live auth/tenant walkthrough.

The frontend gates run for this pass:

- `bun ci` → passed.
- `bun install --frozen-lockfile --offline` → passed.
- `bun check --threads 4` → passed after correcting the provider reset type.
- `bun run lint` → passed.
- `bun fmt --check` → passed.
- `bun run build` → passed; largest JavaScript chunk remains 223.08 kB.
- `bun dedupe --check` → passed.
- `bun prune --check` → passed.
- `bun audit --audit-level=high` → blocked by the same `GHSA-mrhx-c7xc-m3w5`
  finding on `zod@3.25.76`.
- `openspec validate ag-ui-copilotkit-console --type change --strict` → passed.
- Scoped `git diff --check` → passed.
- `codegraph sync .` → up to date.

No browser, backend, database, or external service was started for this pass.
Thus incremental token delivery, resume and cancel durability, live auth and
tenant transitions, screen-reader output, keyboard-only decisions, narrow
screen drawers, the OCR destination, and CSP behavior remain unobserved. The
following manual walkthrough is the acceptance script to run in a configured
environment; it is not evidence that those journeys have already passed:

1. Sign in, open `/console/`, select a ready authorized document, submit a
   question, and observe successive assistant tokens plus a silent-node
   progress update.
2. Cancel during generation, verify output stops, then resume the same
   `threadId`; confirm the server reports checkpoint state and starts a new
   assistant message.
3. Exercise a plan interrupt: edit, add, remove, and reorder steps; submit an
   invalid empty modified plan and confirm it is blocked; approve and confirm
   the decision stays pending until the server resumes.
4. Exercise human review: compare each original finding with an override,
   approve/reject, and confirm no finalized status appears before terminal
   success. Record if the server supplies no finding/evidence metadata.
5. Exercise clarification and OCR interrupts; answer clarification and verify
   OCR renders the non-navigating handoff instruction while no safe destination
   is configured. When an application-owned same-origin/allowlisted destination
   is added, verify that exact destination without starting an upload in the
   console.
6. Reload at an interrupt and confirm valid controls can be reconstructed;
   paginate history while a transcript is open and confirm selection/order.
7. Expire auth and switch tenant; confirm one sign-in redirect and no prior
   thread, transcript, scope, or draft remains.
8. Use keyboard only and a screen reader for each decision. Test 360px and
   desktop widths, reduced motion, pending/error announcement, autoscroll,
   unread count, and jump-to-latest.
9. Render adversarial HTML, partial HTML, `javascript:` URLs, external links,
   citations, and code; inspect that content stays inert and copied text has no
   hidden controls.
10. Load the built console under the deployed CSP and proxy, and record the
    long-running SSE result and any browser console violations.

## Accessibility and responsive source review

Date: 2026-11-28

Static source inspection for the current implementation pass confirms:

- Interrupt arrival focuses the decision heading; resolving the final gate
  returns focus to the live-record heading. Decision errors use an alert and
  pending submission is announced through a polite, atomic status region.
- Plan and review controls use native buttons, labeled inputs, selects and
  fieldsets; reorder controls have explicit accessible names. Approval and
  rejection are identified by their text labels rather than color alone.
- Visible focus styling is retained. The transcript is keyboard-focusable and
  excluded from live announcements while streaming, so each token does not
  flood the screen reader. Run, pending, loading, empty, offline and error
  messages use bounded status text.
- Narrow layouts expose separate progress and history drawer triggers. Drawers
  use a modal dialog role, focus trapping, Escape/backdrop/close-button exits,
  body scroll locking and focus return. A desktop resize closes the drawer.
- The desktop sidebar width is adjustable from 260px to 480px. The width,
  theme (`system`/`light`/`dark`) and reduced-motion toggle are the only values
  written under `agent-console-presentation-v1`; no user/session/document
  identifiers, drafts, decisions, or transcript content are included.
- Assistant rendering is capped at 100,000 characters and 2,000 lines. Copy
  strips presentation syntax, caps output at 100,000 characters, reports
  clipboard failure accessibly, and leaves the original answer selectable.
  Follow-latest honors the reduced-motion preference.

Tasks 6.11 and 6.16 remain unchecked: source inspection cannot establish actual
keyboard reachability, screen-reader output, responsive layout quality, or
whether a narrow viewport preserves an in-progress decision. Those need the
browser walkthrough in 6.17. No browser, assistive technology, backend, live
service, or test suite was run for this source review.

Static UI gates for this pass:

- `bun ci` → passed; 1,178 installed entries across 795 packages, no changes.
- `bun install --frozen-lockfile --offline` → passed; no changes.
- `bun check --threads 4` → passed after correcting the DOM keyboard event
  listener type.
- `bun run lint` → passed.
- `bun fmt --check` → passed after formatting the changed TSX and CSS.
- `bun run build` → passed; largest emitted JavaScript chunk was 223.08 kB.
- `bun dedupe --check` → passed; no duplicate package resolutions.
- `bun prune --check` → passed; no installed packages to prune.
- `bun audit --audit-level=high` → blocked by the existing high-severity
  `GHSA-mrhx-c7xc-m3w5` advisory on locked `zod@3.25.76`; no incompatible
  Zod 4 upgrade was applied.
- `openspec validate ag-ui-copilotkit-console --type change --strict` → passed.
- Scoped `git diff --check` for the six files changed in this pass → passed.
- `codegraph sync .` → already up to date.

No Python source changed, so no Python static gate was applicable. No test,
browser automation, backend, database, or live service command was run.

## Structured interrupt contract pass

Date: 2026-11-28

The AG-UI descriptor now includes `metadata.decisionContext`, produced by a
typed checkpoint projection and consumed by the decision gates. The plan path
publishes a content-derived plan id, version 1, ordered steps, and only
`action`/`description` as editable fields. Step ids, input keys and dependencies
are preserved in a modified plan payload. The review path publishes at most 64
findings, at most 8 evidence ids per finding, allowlisted category/label/support
status, valid per-finding outcome options, and a required 1–128 character reason
code. It never copies evidence bodies, citations, quote text, finding
explanations, plan rationale, hidden reasoning, tenant identity or transcript
content. Clarification questions and responses are capped at 4096 characters.
OCR exposes only the fixed `replace_document_source` operation with a null
destination.

When a typed review override includes `finding_id`, resume validation resolves
the current checkpoint's allowlisted finding set, rejects unknown ids and
outcomes outside that finding's advertised list, and rejects duplicate
overrides for one finding before building the graph resume command. Existing
AG-UI payloads without a finding id retain the earlier typed-enum behavior;
the console always sends the id and receives the stricter binding.

Source-path inspection confirms the frontend maps camelCase descriptor fields
to the backend's snake_case typed resume payload, validates that payload against
the published schema before submission, and renders evidence ids without
dereferencing or inventing evidence content. The current console has no
configured browser upload route; the backend upload API is not a browser flow,
so OCR renders a non-navigating instruction. The preflight endpoint returns
only `thread_id` and the legacy WebSocket URL. Authenticated context is now
provided separately by the AG-UI bootstrap route; it never derives identity
from that preflight payload.

Static verification for this pass:

- `uv run ruff check` and `uv run ruff format --check` on the four changed
  Python source files → passed.
- `uv run ty check` on those four files → passed.
- `ast-grep scan apps/api/src/` → passed with no findings.
- `bun ci`, `bun check --threads 4`, `bun run lint`, `bun fmt --check`,
  `bun run build`, `bun dedupe --check`, and `bun prune --check` → passed.
- `bun audit --audit-level=high` → blocked by the unchanged high-severity
  `GHSA-mrhx-c7xc-m3w5` finding on locked `zod@3.25.76`.
- `openspec validate ag-ui-copilotkit-console --type change --strict` → passed.
- AsyncAPI YAML parsed successfully with the repository's Python YAML loader
  and declared version `3.0.0`. `bunx --yes @asyncapi/cli validate ...` did not
  complete: Bun remained at “Resolving dependencies” for more than a minute and
  the command was interrupted. Full AsyncAPI semantic validation therefore
  remains open under task 8.6.
- `codegraph sync .` → up to date.

No tests, backend, database, live service, browser automation, or manual
walkthrough were run. The console gates therefore prove static source paths,
not runtime delivery, authorization, screen-reader behavior, or resumed graph
continuation.

## Authenticated bootstrap amendment

Date: 2026-11-28

The flag-gated `GET /api/v2/agent-saul/agui/bootstrap` route returns only a
64-character HMAC identity epoch. Static inspection confirms its inputs are
the live authenticated principal and resolved tenant, live tenant authorization
revision, validated token authorization revision, and session epoch. The
existing JWT secret is namespaced for this HMAC; no secret was added. The
endpoint's first dependency returns 404 before auth dependency evaluation when
the console flag is off. Enabled OpenAPI generation includes the route. The
fingerprint grants no authority and no raw identity, tenant, role, permission,
claim, token, or credential value appears in its response.

The frontend withholds the console until bootstrap resolves, refreshes the
epoch periodically and on a host tenant-change event, clears run/session/
transcript/draft/interrupt/cursor memory on identity change or 401/403, and
uses generation fences to discard late reads. A 401 redirects once; a 403
clears old state and stops access without redirect or retry loops. No browser
storage is used. Source inspection also confirms the single bounded Markdown
renderer, same-origin-safe links, plain-text copy, multiline composer,
keyboard submit shortcut, recoverable in-memory query draft, follow-latest
scroll boundary, unread count, and jump control.

Amendment gates:

- Focused Ruff check/format and ty check on the three changed AG-UI Python
  files → passed.
- `bun check --threads 4`, `bun run lint`, `bun fmt --check`, and
  `bun run build` → passed; the earlier `bun ci` and frozen offline install
  also passed.
- Enabled FastAPI OpenAPI schema introspection → the bootstrap path is present.
- Strict OpenSpec validation, AsyncAPI YAML parsing, `ast-grep scan apps/api/src/`,
  scoped `git diff --check`, and `codegraph sync .` → passed.
- `bun audit --audit-level=high` → blocked by locked `zod@3.25.76` advisory
  `GHSA-mrhx-c7xc-m3w5`; no incompatible major-version upgrade was applied.

Task 6.10, 6.13, and 6.14 now have static source-path evidence. Their live
authentication, adversarial rendering, and streaming-scroll walkthroughs
remain in task 6.17. No tests, backend, database, live service, or browser
automation were run in this amendment.

## CopilotKit provider and Zod advisory disposition (historical; superseded by ADR-006)

Date: 2026-11-28

The approved proposal still calls for a CopilotKit React console, and task 6.2
specifically requires wiring the CopilotKit provider to the AG-UI run endpoint.
The production `apps/console/src` currently imports AG-UI `HttpAgent` and AG-UI types
directly; it has no `@copilotkit/*` or direct `zod` imports. That proves the
current implementation is using AG-UI directly, but it does not supersede the
approved provider requirement or establish that CopilotKit is obsolete. Task
6.2 therefore remains open until the required provider capability is
implemented and accepted. The spike's direct `HttpAgent` page is feasibility
evidence, not production task acceptance.

The installed `@copilotkit/react-core` package is exactly 1.90.2. Its shipped
`@copilotkit/core` type declaration for `CopilotKitCoreConfig` describes
`agents__unsafe_dev_only` as development-only and says production requires
CopilotRuntime. The official v1 provider reference likewise documents the
provider with a `runtimeUrl`; it does not make the AG-UI run POST itself a
Copilot Runtime endpoint. The existing FastAPI route accepts a typed
`RunAgentInput` and emits AG-UI SSE, while the Copilot Runtime provider path
requires Runtime discovery and routing. These are different endpoint
contracts. No provider was wired because the only direct-agent seam available
in this pinned stable package is expressly unsuitable for production, and no
supported adapter in the package connects this provider to the custom
`RunProvider` while retaining one transport and state owner. See [ADR-005](adr.md#adr-005-require-a-supported-production-seam-for-the-copilotkit-provider).

Bun 1.4.4 reports the lockfile paths as `@ag-ui/client > zod`,
`@ag-ui/core > zod`, and
`@copilotkit/react-core > @copilotkit/mcp-apps-renderer > zod`, resolving to
`zod@3.25.76`. The CopilotKit root also brings
`@copilotkit/core@1.90.2`, `@copilotkit/a2ui-renderer@1.90.2`, and
`@a2ui/web_core@0.15.0`; those locked packages require Zod 3. No compatible
patched Zod 3 release is available, and forcing Zod 4 would violate those
package ranges. Removing CopilotKit would make the audit pass only by dropping
an explicit, unimplemented product requirement.

The current CI runs `bun audit --audit-level=high` without an advisory
exception. Neither that gate nor the approved OpenSpec defines an accepted-risk
exception, so no ignore or time-bounded waiver has been added. The unignored
audit remains blocked by `GHSA-mrhx-c7xc-m3w5` on `zod@3.25.76` (Bun reports
one high vulnerability); task 7.7 must remain open. Resolve the implementation
gap and then migrate to stable package versions that support patched Zod
before enabling the clean audit gate. The CopilotKit 2.0 release candidate is
not a conservative production migration.

Disposition verification:

- `bun ci` and `bun install --frozen-lockfile --offline` → passed.
- `bun check --threads 4`, `bun run lint`, `bun fmt --check`, and
  `bun run build` → passed.
- `bun audit --audit-level=high` → failed as expected with one high finding,
  `GHSA-mrhx-c7xc-m3w5` on `zod@3.25.76`.
- `bun dedupe --check` and `bun prune --check` → passed.
- Strict OpenSpec validation, scoped `git diff --check`, and `codegraph sync .`
  → passed. No tests were run.

## Direct AG-UI production topology amendment

Date: 2026-11-28

Compatibility review closed the stable CopilotKit provider question. The local
web install identified `@copilotkit/react-core@1.90.2`; the existing provider
disposition records its shipped `agents__unsafe_dev_only` development-only
registration and the production `runtimeUrl` requirement. The official
[CopilotKit v1 provider reference](https://docs.copilotkit.ai/reference/v1/components/CopilotKit)
demonstrates the stable provider with `runtimeUrl` and labels the v1 SDK
deprecated for new code. The installed `@copilotkit/react-core@1.90.2` and
`@copilotkit/core@1.90.2` declarations were checked before removing the
production package: the former exposes the dev-only registration, and the
latter's configuration directs production use through CopilotRuntime. The
[CopilotKit v1 Python Remote Endpoints guide](https://docs.copilotkit.ai/reference/v1/sdk/python/RemoteEndpoints)
marks that endpoint SDK deprecated and directs AG-UI agents to a separate
`LangGraphAGUIAgent` route. The official
[LangGraphAGUIAgent guide](https://docs.copilotkit.ai/reference/v1/sdk/python/LangGraphAGUIAgent)
shows it wrapping a compiled graph through `add_langgraph_fastapi_endpoint`;
that is not an adapter for Agent Saul's existing `AgentSaulService` and live
authorization boundary. The official [Copilot Runtime reference](https://docs.copilotkit.ai/backend/copilot-runtime)
defines a server endpoint with agent discovery and routing, which the typed
AG-UI run POST does not implement. A Runtime proxy would add another transport
and state owner.

The accepted topology is therefore the existing same-origin
`@ag-ui/client@1.0.5` `HttpAgent` inside `RunProvider` calling
`POST /api/v2/agent-saul/agui/runs`. Source-path inspection confirms that the
client maps typed resume entries, uses browser credentials and
`X-Agent-Console`, and signals 401/403 to the identity-clearing flow. The
provider keeps its single-flight run state, abort controller, cancellation,
typed interrupt translation, and identity-epoch invalidation. `App.tsx` passes
the content deltas to the visible assistant text. Retrieval feedback remains a
separate entry outside the run provider.

Dependency disposition:

- Removed `@copilotkit/react-core` from the production web manifest/lockfile.
- Removed `copilotkit` and `ag-ui-langgraph` from production Python dependencies;
  kept their exact pins in the non-default `agui-copilotkit-spike` group for the
  historical spike only.
- Kept `ag-ui-protocol` and `sse-starlette` as production FastAPI dependencies.
- Pinned `zod@4.6.7` directly. The locked `@ag-ui/client@1.0.5` and
  `@ag-ui/core@1.0.5` peer ranges accept `^3.25.18 || ^4.0.0`; this selects the
  patched Zod 4 line without overrides or an incompatible forced version.
  GitHub's [reviewed advisory](https://github.com/advisories/GHSA-mrhx-c7xc-m3w5)
  marks `<4.6.6` affected and `4.6.6` patched; `4.6.7` is above that fix.

This acceptance supersedes the prior “provider requirement remains blocked”
disposition: task 6.2 is complete under the amended direct AG-UI architecture.
Source-path evidence does not prove live token delivery or the end-user
cancel/resume journeys; those remain under 6.17. No CopilotKit 2.0 RC, tests,
browser automation, backend, or live service was used.

Verification for ADR-006 completed without running or adding tests:

- `bun ci` → passed; 243 installed entries across 290 packages, no changes.
- `bun install --frozen-lockfile --offline` → passed; no changes.
- `bun check --threads 4` → passed; no type errors in 11 files.
- `bun run lint` → passed with zero warnings.
- `bun fmt --check` → passed; all 18 files are formatted.
- `bun run build` → passed; largest JavaScript chunk is 223.08 kB. Rollup
  printed two removable comment-annotation warnings from Zod source files; the
  build completed successfully.
- `bun dedupe --check` and `bun prune --check` → passed.
- `bun audit --audit-level=high` → passed with no high-or-critical findings
  across 283 packages; Bun reported one finding below the configured threshold.
- `bun audit --json` identified that below-threshold finding as moderate
  `GHSA-g3hv-75wg-m249` in `minimatch`, reached through the dev-only ESLint
  toolchain. `bun audit fix --dry-run` could not move `minimatch@9.0.9` to
  patched `11.0.1` because `@typescript-eslint/typescript-estree@8.44.1`
  declares `minimatch@^9.0.4`. No advisory was ignored; resolving this finding
  requires a compatible toolchain update outside the task 6.2 topology change.
- `bun pm cache pack /tmp/agui-copilotkit-console-bun-cache.tar` and matching
  `bun pm cache unpack` → passed; 239 packages / 107.33 MB packed and unpacked.
- `uv lock --check --offline` → passed; 528 packages resolved.
- Focused Ruff check and format check on the six Agent Saul AG-UI adapter files
  → passed; `ty check` on that adapter package → passed.
- `ast-grep scan apps/api/src/` → passed with no output findings.
- Non-mutating FastAPI router import → passed; the router exposes GET
  `/agent-saul/agui/bootstrap` and POST `/agent-saul/agui/runs` before the
  application-level `/api/v2` prefix.
- Web `package.json` parsed; it pins `zod@4.6.7` and has no CopilotKit runtime
  package in production dependencies. AsyncAPI YAML parsed as version 3.0.0.
- `openspec validate ag-ui-copilotkit-console --type change --strict` → passed.
- `codegraph sync .` → up to date. Scoped `git diff --check` and untracked-file
  whitespace checks → passed.

The all-severity audit finding is in the lint toolchain, not the AG-UI runtime
graph. The configured CI gate is the high-severity audit and passes. No Zod
advisory exception was added. No test suite, backend, browser automation,
database, or live service was run.

## Task 8.6 — AsyncAPI semantic and traceability audit

Date: 2026-11-28

### Validation evidence

- `openspec validate ag-ui-copilotkit-console --strict` → passed with
  `Change 'ag-ui-copilotkit-console' is valid`.
- `bunx --yes @asyncapi/cli validate
  openspec/changes/ag-ui-copilotkit-console/contracts/asyncapi.yaml` → passed
  with zero errors and zero warnings. Validator: `@asyncapi/cli 6.3.1`,
  Bun's resolved Node runtime `v22.22.1`. The CLI reports one informational
  governance recommendation to upgrade the contract from AsyncAPI 3.0.0 to
  3.1.0; 3.0.0 is the explicitly declared contract version and remains valid.
- Repository PyYAML parse → passed; parsed AsyncAPI version is `3.0.0`, with
  `receiveRunCommand` and `sendRunEvents` operations.
- Scenario-reference audit → all 79 scenario headings across the three delta
  specs are referenced by an `x-spec-scenarios` contract entry; there are no
  missing or unknown references and no duplicate scenario headings.
- Scoped `git diff --check` → passed.
- `codegraph sync .` → up to date.
- After the one Python boundary correction, focused `ruff check --fix`,
  `ruff format --check`, and `ty check` on
  `apps/api/src/app/features/agent_saul/adapters/inbound/agui/dto.py` → passed.

No tests, browser, backend, database, or live service were run.

### Discovery, spec, contract, and implementation traceability

The discovery event inventory maps to the normative stream facts below. The
exact scenario references are embedded on the corresponding AsyncAPI operation
or HTTP contract extension; the source paths name the implementation that
produces or consumes each fact.

| Discovery fact or read model | Spec scenarios | Contract operation / message / schema | Implementation source |
|---|---|---|---|
| Run started | `agent-ui-streaming/First run for a new thread`; `Successful completion` | `receiveRunCommand` / `RunAgentInput`; `sendRunEvents` / `RunEvent` → `RunStarted` | `adapters/inbound/agui/router.py`; `adapters/inbound/agui/stream.py`; `adapters/inbound/agui/encoder.py` (`start`) |
| Assistant message streamed | `Streamed assistant answer`; `Interrupt before message end`; `Resume opens a new message` | `sendRunEvents` / `RunEvent` → `TextMessageEvent` (`TEXT_MESSAGE_*`) | `application/projection/project.py`; `adapters/inbound/agui/encoder.py` (`_token`, `_close_message`, `_finish`) |
| Run state synchronized | `Status transition`; `Resume resynchronizes state` | `sendRunEvents` / `RunEvent` → `StateEvent` (`STATE_SNAPSHOT`, `STATE_DELTA`) | `application/projection/events.py`; `adapters/inbound/agui/encoder.py` (`start`, `_delta`, `encode`) |
| Activity changed | `Node progress is observable`; `Interrupted step closes` | `sendRunEvents` / `RunEvent` → `ActivityEvent` (`ActivitySnapshot`, `ActivityDelta`) | `adapters/inbound/agui/encoder.py` (`start`, `encode`, `_step_closed`) |
| Step changed | `Node progress is observable`; `Interrupted step closes` | `sendRunEvents` / `RunEvent` → `StepEvent` (`STEP_STARTED`, `STEP_FINISHED`) | `application/projection/events.py`; `adapters/inbound/agui/encoder.py` (`encode`, `_step_closed`) |
| Subagent changed | `Specialist delegation` | `sendRunEvents` / `RunEvent` → `SubagentEvent` | `application/projection/project.py`; `adapters/inbound/agui/encoder.py` (`encode`) |
| Interrupt opened | `Plan approval pause`; `Human review context is bounded`; `Override outcome matches finding`; `Clarification context is bounded`; `OCR handoff destination is safe` | `sendRunEvents` / `RunEvent` → `RunFinished` → `Interrupt`, `PlanDecisionContext`, `HumanReviewDecisionContext`, `ClarificationDecisionContext`, `OcrHandoffDecisionContext` | `application/interrupts.py`; `application/service.py`; `adapters/inbound/agui/encoder.py` (`encode`) |
| Run finished | `Successful completion` | `sendRunEvents` / `RunEvent` → `RunFinished` success outcome | `adapters/inbound/agui/encoder.py` (`_finish`, `encode`); `adapters/inbound/agui/stream.py` |
| Run failed | `Terminal error` | `sendRunEvents` / `RunEvent` → `RunError` | `adapters/inbound/agui/stream.py` (`_produce`); `adapters/inbound/agui/encoder.py` (`failure`) |
| Run cancelled | `Client aborts mid-run`; `Cancelled run is resumable`; `Abort before start` | Explicitly not a wire event: `x-discovery-events-not-published.Run cancelled` ties cancellation to `RunAgentInput` resume and a later `RunEvent` `STATE_SNAPSHOT` | `adapters/inbound/agui/stream.py` (`stop`); `application/service.py` cancellation path; `application/transcript/sync.py` |
| Session summary read model | `Caller lists own sessions`; `Other tenant is invisible`; `Filter sessions requiring attention`; `Filters precede pagination`; `Unauthorized document filter`; frontend history scenarios | `x-http-session-list` → `SessionPage` | `adapters/inbound/http/router.py` (`list_agent_sessions`); `application/transcript` projection and repository |
| Transcript read model | `Read first page`; `Export and read agree`; `Erased turn remains visible as erased`; authorization, schema-gating, and append-pagination scenarios | `x-http-transcript-page` → `TranscriptPage` / `TranscriptRow` | `adapters/inbound/http/router.py` (`read_session_transcript`); `application/transcript/export.py` |
| Authenticated console epoch | `Authenticated context changes`; `Authentication is lost`; `Console is disabled`; `Logout clears local state` | `x-http-bootstrap` → `ConsoleBootstrap` payload under `APIResponse.data` | `adapters/inbound/agui/router.py` (`console_bootstrap`); `apps/console/src/App.tsx`; `apps/console/src/api.ts` |

Requirement-to-contract coverage is grouped by capability so that UI-only
scenarios still point to the protocol or read model whose data they render:

| Capability / requirement group | Contract references | Implementation source |
|---|---|---|
| `agent-ui-streaming`: run input, lifecycle, text, state, activity/steps, subagents, interrupts, resume validation, authorization, cancellation, duplicate submission, message identity, transport equivalence, stream safety | `receiveRunCommand` / `RunAgentInput`; `sendRunEvents` / `RunEvent` and all referenced event schemas | `adapters/inbound/agui/{dto,router,stream,encoder}.py`; `application/{service.py,interrupts.py,projection/}` |
| `agent-saul-transcript-query`: session listing, filtering, ownership, safe summary, transcript paging, redaction, schema gate, stable cursor | `x-http-session-list` / `SessionPage`; `x-http-transcript-page` / `TranscriptPage` and `TranscriptRow` | `adapters/inbound/http/router.py`; `application/transcript/{export.py,projection.py}`; transcript repository |
| `agent-console-frontend`: document-scoped start, stream/progress, all decision gates, bootstrap/invalidation, session state/history, authentication/reconnect, rich rendering, composer/scroll, findability, accessibility, responsive preferences | `receiveRunCommand`, `sendRunEvents`, `x-http-bootstrap`, `x-http-session-list`, `x-http-transcript-page` | `apps/console/src/{App.tsx,RunProvider.tsx,DecisionGate.tsx,client.ts,api.ts,progress.ts,SafeMarkdown.tsx}` |

All contract messages and component schemas have a consumer/producer path:
`RunAgentInput` is consumed by `receiveRunCommand`; `RunEvent` is emitted by
`sendRunEvents`; the session, transcript, and bootstrap payload schemas are
referenced by their HTTP contract extensions; every event and nested decision
context schema is reachable from `RunEvent`. No orphan discovery event,
scenario reference, message, schema, or task row was found. Cancellation is
explicitly excluded from the closed SSE channel because an aborted consumer
cannot receive a terminal event; it is durable server-side state and is
resynchronized on the next run.

The review found two real contract/source boundary mismatches and corrected
them: the AsyncAPI contract now models the `APIResponse.data` bootstrap
envelope, distinct activity snapshot/delta payload shapes, bounded run input,
and the session/transcript read payloads; `RunScope` now accepts the snake_case
field names emitted by `RunProvider` as well as the documented camelCase
aliases. `Interrupt.metadata` is closed to the actual `ui` and typed
`decisionContext` fields, so undocumented metadata no longer passes the
published contract.

## Task 3.12 cancellation transaction source correction (2026-11-28)

The previous `PostgresTranscriptRepository.mark_cancelled()` opened and
committed its own `AsyncSession` transaction, which did not satisfy the
caller-owned transaction requirement. `AgentSaulService.run_scope()` now opens
a short `TranscriptCancellationUnitOfWork` after abort projection and performs
the status update through its active transaction. The Postgres writer only
sets `status=cancelled` and `updated_at`; it does not begin or commit, and the
update does not name checkpoint columns. The unit-of-work exits before the
existing `finally` releases the thread lock. Repeated cancellation remains an
idempotent status assignment; resume authorization and checkpoint loading are
unchanged.

The source review above was followed on 2026-11-28 by a disposable-schema
Postgres writer probe. It created only `chat_sessions` under a generated
`agui_accept_*` schema, entered the real
`make_transcript_cancellation_uow_factory`, observed an active caller-owned
transaction before and after `mark_cancelled`, and read back a committed
`cancelled` status with the same checkpoint id and timestamp. The schema was
dropped and absence verified. This proves the writer/transaction-column
invariant only; it did not run `AgentSaulService`, a checkpointer, HTTP/SSE,
or a real run lock. Task 3.12 remains unchecked pending service-level
abort-mid-run durability, checkpoint identity/watermark retention through
cancellation, lease release, abort-before-start behavior, authorized resume
from the retained checkpoint, and flag-off rollback/data-retention proof.

## Task 3.16 slow-consumer acceptance (2026-11-28)

No slow-consumer drill was run. The implementation source defines a 24-frame
AnyIO memory stream and a five-second enqueue timeout, but source inspection
does not establish event ordering under overflow, the actual overflow
telemetry, safe cancellation, durable status, lock release, or later resume.
The complete HTTP/service path requires the real Redis lease; the configured
Redis target was approved for this continuation, but the service harness did
not reach graph start. Task 3.16 remains unchecked.

## Task 8.5 flag-off rollback acceptance (2026-11-28)

No rollout or flag transition was performed. We did not exercise console and
AG-UI route disappearance, a legacy WebSocket run, or before/after session,
checkpoint, tenant, provenance, and audit facts. Task 8.5 remains unchecked.

## Service-level acceptance continuation (2026-11-28)

A temporary service harness was attempted after the development Postgres target
was authorized through a unique schema and the configured development Redis
through an exact generated thread-lock key. The first attempt could not import
`make_transcript_cancellation_uow_factory`: importing the production dependency
module reaches `DocumentDeletionGraphIdentity` and raises SQLAlchemy
`ConstraintColumnNotFoundError` because its declared `graph_edge_element_id`
constraint column is absent from the current dirty document model. A second
attempt used the real `AgentSaulService`, real `PostgresTranscriptRepository`
and cancellation UOW classes, a schema-isolated LangGraph checkpointer, and the
real Redis client. The command session detached before its final output was
captured, so graph-node start and cancellation assertions are unobserved; no
evidence for service cancellation, reauthorization/resume, SSE overflow, or
rollback is accepted.

After the process exited, cleanup found its generated schema (six tables,
including four checkpoint tables; schema hash `8b09f2b9dc6b`), dropped that
exact schema and verified absence. The schema-derived exact Redis lock key was
absent. The harness used synthetic identities, made no provider calls, and did
not change any feature flag. No HTTP/SSE disconnect or legacy WebSocket run
occurred. Tasks 3.12, 3.16 and 8.5 remain open. The repository test tree matches
its pre-run status baseline.

## Task 3.17 — Pinned AG-UI request envelope boundary (2026-11-28)

The installed `@ag-ui/client@1.0.5` source map was inspected at
`apps/console/node_modules/@ag-ui/client/dist/index.mjs.map`. `AbstractAgent` builds a
request with `threadId`, generated `runId`, `tools` and `context` arrays,
`forwardedProps`, `state`, and `messages`; `protocolVersion` is conditional,
and `resume` is added when provided. `HttpAgent` serializes that request to
JSON. The existing `apps/console/src/client.ts` adapter converts SDK resume entries
from `{interruptId, status, payload}` to the backend's typed
`{interruptId, value}` shape and leaves the other request fields intact.

`apps/api/src/app/features/agent_saul/adapters/inbound/agui/dto.py` now has a strict
wire DTO with bounded protocol identifiers, message/state/resume collections,
document ids and serialized resume values. Unknown nested fields remain
forbidden. Empty `tools` and `context` and empty `forwardedProps` are accepted
to match the SDK defaults; meaningful client tools, context, or forwarded
properties are refused. The DTO's `to_command()` copies only thread, messages,
document scope and typed resume answers into `RunCommand`; the router calls it
before it constructs Agent Saul service state. The generated browser `runId`
is validated but not used to select or claim server run/phase identity.
Tenant and document access remain sourced from the live authorization
dependency. No frontend changes or tests were needed.

Static verification:

- Focused `uv run ruff check --fix` and `uv run ruff format` on `dto.py` and
  `router.py` → passed.
- `uv run ty check apps/api/src/app/features/agent_saul/adapters/inbound/agui` and
  repo-wide `uv run ty check apps/api/src/` → passed.
- `ast-grep scan apps/api/src/` → passed with no findings.
- `openspec validate ag-ui-copilotkit-console --type change --strict` → passed.
- AsyncAPI CLI validation → valid with zero errors and zero warnings; it
  reports one informational recommendation to upgrade the declared AsyncAPI
  version from 3.0.0 to 3.1.0. The PyYAML parse also passed and confirmed the
  two operations `receiveRunCommand` and `sendRunEvents`.
- `git diff --check` → passed.
- `codegraph sync .` → already up to date.

These checks do not complete any outstanding live console acceptance task.

## Trusted proxy origin configuration

Static source review on 2026-11-28 confirms that `apps/api/src/app/server.py` enables
Uvicorn proxy-header reconstruction with the configured
`UVICORN_FORWARDED_ALLOW_IPS`; the secure default is `127.0.0.1,::1`. The
Agent Saul run/bootstrap guards and retrieval-feedback mutation guard all use
the shared canonical same-origin helper. It rejects duplicate or malformed
Origin values and compares against the ASGI URL; it does not consume forwarded
headers. Uvicorn 0.50.1 only reconstructs scheme/client metadata for a trusted
peer, and preserves the Host provided by the request/proxy.

The Cloud Run Terraform service explicitly sets `UVICORN_FORWARDED_ALLOW_IPS`
to `*` under Cloud Run managed-ingress-only container reachability. Caddy
configurations overwrite Host, X-Forwarded-For, and X-Forwarded-Proto; a
containerized deployment still must set the backend's trust list to the exact
Caddy peer address or tightly scoped CIDR. No proxy deployment was exercised
for this record. Live acceptance remains open for HTTPS same-origin mutations,
spoofed-forwarded-header rejection from an untrusted peer, Cloud Run custom
host origin reconstruction, and WebSocket Origin behavior through each
deployed edge. No deployment acceptance task is marked complete by this static
record.

## Host-native verification attempt (2026-11-28)

The following checks were run in the shared checkout without editing or
creating test files:

- `uv run ruff format --check apps/api/src/ tests/` → passed (1,238 files).
- `uv run ruff check apps/api/src/ tests/` → failed with 12 findings in dirty test
  files, including import ordering and duplicate imports. No test file was
  changed to address them.
- `uv run ruff check apps/api/src/` → passed.
- `uv run ty check apps/api/src/` → passed.
- `uv run pytest` → collection stopped with two pre-test errors: the two
  existing `test_metrics.py` modules collide by import name, and
  `test_run_projection.py` constructs an `InterruptOpened` missing required
  fields. The full suite did not run.
- Bun 1.4.4 frozen install, `bun check --threads 4`, `bun run lint`,
  `bun fmt --check`, `bun run build`, `bun audit --audit-level=high`,
  `bun dedupe --check`, and `bun prune --check` → passed. Audit found no
  vulnerabilities at or above the configured high threshold; one lower
  severity finding remains.
- `openspec validate ag-ui-copilotkit-console --type change --strict` →
  passed. `bunx --yes @asyncapi/cli validate
  openspec/changes/ag-ui-copilotkit-console/contracts/asyncapi.yaml` → valid,
  zero errors and warnings, with the existing informational 3.0.0-to-3.1.0
  recommendation. `uv run ast-grep scan apps/api/src/` and `git diff --check` → passed.

A temporary host-native FastAPI/Uvicorn process mounted the built `apps/console/dist`
bundle. HTTP requests observed the strict CSP on the SPA and each asset,
`no-cache, no-store, must-revalidate` on the HTML, and one-year immutable
caching on hashed assets. The built HTML contains one external script element
and no inline script element. This did not execute the bundle in a browser:
the CUA inventory had no browser, and opening its in-app browser returned
`Browser is not available: iab`. Therefore rendered CSP compatibility and the
absence of runtime browser violations remain unverified; tasks 6.11, 6.16,
6.17 and 7.4 remain open.

A separate temporary Uvicorn probe used the application's `has_same_origin`
guard with proxy-header trust restricted to `127.0.0.1`. A forwarded HTTPS
origin from loopback reconstructed as HTTPS and was accepted; the same spoofed
headers sent over the non-loopback host interface remained HTTP and were
rejected. This exercises Uvicorn's trusted-peer boundary but is not a reverse
proxy buffering or timeout test. No Caddy, Nginx, or HAProxy binary was
available, no deployed staging target was configured, and no run was held
past a proxy timeout threshold. Task 7.3 remains open.

The application configuration points to a managed Timescale endpoint, while
no disposable Postgres test DSN or local Postgres service is configured. The
checkpointer setup code explicitly reserves its schema-changing setup for a
scratch database, not the managed instance. No database or schema was created
and no DB-backed cancellation/resume or flag rollback drill was attempted.
Tasks 3.12, 3.16 and 8.5 remain open. No deployed Cloud Run 2,100-second
observation was made.

## Service-level acceptance retry after import repair (2026-11-28)

The `DocumentDeletionGraphIdentity` mapping import blocker is repaired. Imports
of the AG-UI `run_agent` route, cancellation-UOW factory, and graph identity
model completed successfully. The focused resume-authorization regression
suite passed **8/8**.

A temporary harness used the development PostgreSQL settings, created a
cryptographically unique disposable schema, and created the transcript tables
with SQLAlchemy schema translation. It then attempted to open the real
LangGraph Postgres checkpointer with that schema as the libpq `search_path`.
The checkpointer's psycopg pool timed out during pool initialization after 10
seconds, before `AsyncPostgresSaver.setup()` and before any AgentSaulService
phase ran. No cancellation, session status, checkpoint, SSE, Redis lease,
authorization callback, overflow, resume, WebSocket rollback, or data-retention
assertion is accepted from this attempt.

The harness cleanup dropped its exact generated schema and asserted that the
schema was absent. It deleted and read back only its exact generated Redis
thread-lock key; the service never acquired that key. No Redis scan or flush,
Docker process, provider call, client data, flag transition, or test-file edit
was used. The Postgres target and Redis endpoint were reachable in separate
preflight checks, but that does not establish checkpointer or service
acceptance. The earlier note that Redis was outside the approved scope is
superseded by this continuation's explicit exact-key scope.

A separate component probe then acquired and released a real `ThreadLock`
against the same development Redis target using a unique synthetic thread id;
the exact key was absent after owner-checked release. This proves the Redis
lease primitive works in isolation, not its release through the cancelled
service phase.

Static gates on this checkout passed: `ruff check apps/api/src/`, `ruff format --check
src/`, `ty check apps/api/src/`, `ast-grep scan apps/api/src/`, and strict OpenSpec validation
for both changes. No browser-only task was attempted. Tasks 3.12, 3.16, and
8.5 remain unchecked; their clauses and harden 9.7 still lack service-level
evidence.

## Scoped checkpointer and service cancellation retry (2026-11-28)

The psycopg path was isolated without application behavior first. The configured
plain DSN parsed as `postgresql` with only the libpq `sslmode=require` transport
parameter; it contained no asyncpg-style `ssl` option. A direct psycopg async
connection, scoped `search_path`, and a one-slot `AsyncConnectionPool` all
completed bounded `SELECT` and pool-health checks. `AsyncPostgresSaver.setup()`
and checkpoint `aput`/`aget_tuple`/`alist` round-trip succeeded. The production
`setup_langgraph_checkpointer()` helper then succeeded against another unique
schema, as did the existing opt-in checkpointer integration tests (**2 passed**).
Observed timings were about 1.5–2.1 seconds to connect/open a one-slot pool and
8–10 seconds for saver setup. A sanitized capacity query reported 2 current
connections for the configured role and a server `max_connections` of 105;
there was no evidence of connection exhaustion. The previous 10-second timeout
is consistent with a transient startup delay at a tight timeout edge; the
observations do not identify TLS or URL normalization as the cause.

The real `AgentSaulService` then ran with a synthetic graph node, the production
LangGraph saver, transcript repository and cancellation UOW, plus a real Redis
`ThreadLock`, all scoped to a newly generated schema and exact generated lock
key. Mid-run cancellation reached the node, persisted session status
`cancelled`, held the lease while running, and removed the exact lock key
afterward. Transcript checkpoint columns and LangGraph checkpoint id/timestamp
were unchanged across the production cancellation UOW. The schema was dropped
and verified absent; exact-key cleanup verified the lock absent. The psycopg
adapter already supplies a plain libpq URL with the required `sslmode`, so no
source change or secret-file edit was justified.

The service retry did not cover abort-before-start, a separately reauthorized
resume, bounded SSE slow-consumer overflow, a feature-flag transition, legacy
WebSocket completion, legacy checkpoint/retrieval hydration, queued read-only
status, or tenant/provenance/audit preservation. Those acceptance clauses remain
open. Focused unit checks over resume authorization, bootstrap, stream guards,
transcript caller parity, WebSocket projection, state hydration, and console
flag behavior returned **49 passed, 10 failed**; failures occurred in the
already-dirty bootstrap/transcript-parity/WebSocket-golden paths. No test file
was edited.

## Abort-before-start boundary probe (2026-11-28)

A fresh generated Postgres schema and exact generated Redis thread-lock key were
used with the production `setup_langgraph_checkpointer`, transcript repository
and cancellation-UOW factories, `AgentSaulService.prepare_run`, and the real
`SSERunSink`. The harness consumed the initial `RUN_STARTED` frame and closed
the sink before advancing its event generator again; at this boundary the sink
has not created its producer task, so the phase callable could not acquire a
lease or start the graph. The pre/post assertions observed zero transcript
sessions, an empty and unchanged checkpoint, and an absent exact lock key. The
generated schema was dropped and its absence verified; the exact Redis key was
absent after cleanup. The temporary harness and captured output were outside
the repository. No provider calls, browser, Docker, or test-file edits were
involved.

This closes only the abort-before-producer sub-clause. It does not exercise an
ASGI disconnect through `RunEventSourceResponse`, mid-phase HTTP cancellation,
the five-second slow-consumer path, a new explicitly reauthorized phase, or its
message lifecycle. Tasks 3.12 and 3.16 remain unchecked. Flag-on/flag-off
rollback, legacy WebSocket completion, queued read-only status, legacy
checkpoint/retrieval behavior, and tenant/provenance/audit preservation were
not exercised; tasks 8.5 and harden 9.7 remain unchecked.

The current focused baseline run returned **69 passed, 17 failed** across the
existing Agent Saul authorization, hydration, AG-UI, WebSocket projection,
console flag/static mount, and retrieval selections. Failures include AG-UI
tests constructing `RunEncoder` / `SSERunSink` without their current required
`run_id`, 422 responses from stale request fixtures, and a WebSocket golden
sequence that differs at the interrupt/abort boundary. No test files were
changed. `ast-grep scan apps/api/src/` and strict OpenSpec validation for both changes
passed. `ruff check apps/api/src/` reported four existing findings in dirty document
deletion files; `ty check apps/api/src/` reported 14 type diagnostics in the same
feature. `uv run pytest -q` then stopped at collection with 2 errors and 92
deselected: duplicate `test_metrics` module import/file mismatch, and a
stale `InterruptOpened` fixture missing `interrupt_id`, `response_schema`, and
`metadata`. It did not execute the full suite. `ruff format --check apps/api/src/`
passed (810 files); `git diff --check` passed. The test-tree status fingerprint
before and after these checks is identical:
`76bbecff89faa45970cf08fb188622fc6d51d986f671ee80d267b19abebdc083`.

Historical verification for the preceding scoped retry (superseded below):
`ruff check apps/api/src/`, `ruff format --check apps/api/src/`
(809 files), `ty check apps/api/src/`, `ast-grep scan apps/api/src/`, strict OpenSpec validation
for both changes, and `git diff --check` for the updated records passed. The
test-tree status matches the pre-run snapshot after sorting (no test files were
created, modified, renamed, or deleted during this retry). The focused test
failures remain recorded and were not masked by the passing static gates.

## Verification outcome for the abort-boundary continuation (2026-11-28)

The focused run for this continuation was **69 passed, 17 failed**; the full
`uv run pytest -q` collection stopped with **2 errors, 92 deselected**. Current
`ruff check apps/api/src/` has **4 findings**, and `ty check apps/api/src/` has **14 diagnostics**,
in the already-dirty document deletion feature. `ruff format --check apps/api/src/`,
`ast-grep scan apps/api/src/`, strict OpenSpec validation for both changes, and
`git diff --check` passed. The test-tree fingerprint stayed
`76bbecff89faa45970cf08fb188622fc6d51d986f671ee80d267b19abebdc083` before
and after. No test file changed. The temporary harness/output were removed;
the harness verified its generated schema and exact Redis key absent, and no
acceptance process remains. These checks do not close AG-UI 3.12, 3.16, 8.5,
or harden 9.7.

## Guarded rollout acceptance utility — scoped storage continuation (2026-11-28)

Added `tools/operations/live_measurement/agui_rollout_acceptance.py` and the invocation
and cleanup runbook at `docs/runbooks/agui-rollout-acceptance.md`. The utility
requires both `ENVIRONMENT=development` (or `test`) and the explicit
`--i-understand-dev-only` acknowledgement. It emits safe JSON, creates one
cryptographically unique schema, opens the production checkpointer against that
schema, and uses the real `ThreadLock` with one unique key. Cleanup closes the
checkpointer, releases the owned lease, drops only that schema, and verifies
the exact schema and Redis key absent.

The corrected run established checkpointer setup, zero rows in the generated
transcript tables, successful lease acquisition/release, and clean schema/key
absence. It exited nonzero because the ASGI disconnect, role reauthorization
and resume lifecycle, overflow, flag rollback/legacy WebSocket, and hydration,
retrieval, queue, and preservation clauses have not been implemented in this
utility or observed. No task checkbox is closed by this probe.

Harness correction disclosure: the first runner iteration issued read-only
unqualified `COUNT(*)` subqueries for `chat_sessions` and `chat_messages`.
PostgreSQL resolved them to the shared `public` tables and returned aggregate
counts (369 sessions and 10,899 messages). It read no row payload and made no
mutation, but this was outside the exact-schema scope. The code now explicitly
qualifies both tables with the random schema and the corrected run observed
zero rows there. Both runs verified the generated schema and exact lock key
absent afterward. The first run is not acceptance evidence; this boundary
mistake remains part of the operational record.

The final rerun after the query correction and strict typing changes emitted
only the safe JSON summary and exited **1**, as designed while clause evidence
is incomplete. It observed `production_checkpointer_setup=true`,
`transcript_schema_isolated=true` with 0/0 rows,
`production_thread_lock=true` with exact-key release, and cleanup
`checkpointer_closed=true`, `exact_redis_key_absent=true`,
`schema_absent=true`. The four rollout clause statuses remain
`not_proven_by_storage_probe`. The test tree was not edited and no tests were
run by the utility continuation.

Scoped verification after the final source/docs edits: `uv run ruff check
tools/operations/live_measurement/agui_rollout_acceptance.py`, `uv run ty check
tools/operations/live_measurement/agui_rollout_acceptance.py`, repo `uv run ruff check
src/`, repo `uv run ty check apps/api/src/`, `uv run ast-grep scan apps/api/src/`, strict
validation of both affected OpenSpec changes, and `git diff --check` all
passed. No tests were run. The test-tree status fingerprint remains
`76bbecff89faa45970cf08fb188622fc6d51d986f671ee80d267b19abebdc083`.

## Schema-boundary correction and continuation status (2026-11-28)

The original harness iteration executed unqualified, read-only aggregate counts
for `chat_sessions` and `chat_messages`. PostgreSQL resolved them to shared
`public` tables and returned 369 sessions and 10,899 messages. The iteration
read aggregate counts only, no row content, and made no mutation. Its temporary
generated schema and exact Redis lock key were cleaned and verified absent.
This is retained as a scope violation and is not acceptance evidence.

The runner now validates the generated schema identifier and, before
checkpointer setup, asserts that `current_schema()`,
`current_setting('search_path')`, and `current_schemas(false)` resolve
exclusively to that schema. Before transcript table creation and ORM counts, it
compiles both model table objects through `schema_translate_map` and requires
their generated-schema qualification. This adds fail-fast isolation
evidence only; it does not execute the five lifecycle scenarios. Therefore
3.12, 3.16, 8.5, and harden 9.7 remain open. Browser-only tasks remain out of
scope. Do not mark any of these clauses complete from the storage probe or
source-level assertion.

## Complete guarded rollout acceptance (2026-11-28)

The authoritative `final-07` invocation exited **0** after all five required
non-browser scenarios passed. The overflow assertion was subsequently made
independent of the observer stopwatch: it now requires both the
`consumer_overflow` metric and propagated overflow exception, which are emitted
only after the configured sink deadline expires. Final-07 recorded both signals
as true. Its 7,820 ms wait observation is supporting diagnostic evidence; the
timer started after prefix delivery and is not used as the timeout predicate.

It used only one generated schema named `agui_accept_<random-hex>` and the
invocation's exact Redis lock keys. The JSON artifact was emitted outside the
repository and contained scenario booleans, elapsed times, and hashes only;
it did not contain transcript row content, credentials, DSNs, or provider
output. The model and graph nodes were deterministic synthetic implementations
behind the production service, checkpointer, transcript, SSE, Redis, and legacy
WebSocket boundaries.

| Scenario | Result | Evidence |
|---|---:|---|
| ASGI disconnect and durable cancellation | PASS | Real `RunEventSourceResponse` streamed and started its producer before disconnect. Status became `cancelled`; the exact lease was held during the phase and released afterward; checkpoint ID and value hash stayed unchanged; producer was cancelled/done and no graph task leaked. Safe hash: `43816d21cf456e2f658f0f7042cbc8120f950d2d53febec278ec7ccfbd78481f`. |
| Fresh authorization and message lifecycle | PASS | At the actual resume boundary, the live authorization reader returned role revision 2 and the service context observed revision 2. Resume retained its checkpoint and completed with a fresh assistant message ID and one persisted assistant row. Final-07 also captured the boundary read itself; task acceptance is based on the fresh revision and matching context, not an arbitrary read count. Safe hash: `ced8a02dfcdf0b86dc919481163ed82b5668073d28953fca04295985debbef8e`. |
| SSE overflow and authorized retry | PASS | The real sink used capacity 24 and a five-second send deadline. Queue peak was 24; the emitted prefix was ordered; 21 text chunks were emitted; the propagated overflow exception and `consumer_overflow` telemetry were present; service status became `cancelled`; the exact lease was released; and a fresh authorized phase completed. The checkpoint ID and value hash from the first streamed step stayed unchanged through overflow cancellation. Safe hash: `2503d6eeb6232a282b9495a6bbcd67889e7f4c05ad91c984975fa199c5dda7ac`. |
| Flag rebuild and legacy WebSocket rollback | PASS | Enabled console returned 200 and enabled HTTP surfaces were reached; all seven console/AG-UI/session/transcript/export paths returned 404 when disabled. The legacy WebSocket transport completed and projected two synthetic messages. Schema-scoped before/after snapshots confirmed only expected synthetic session/message/checkpoint mutations and unchanged prior rows. Safe hash: `d38171e6fee5aaa7bd988e2d90521dd2d5a5890902d86071672b8b3867b68038`. |
| Legacy hydration, retrieval adapter, queued read-only status, preservation | PASS | V7 hydrated to the current state schema; the compatibility retrieval adapter returned its synthetic chunk; queued readiness was `not_ready` and run preflight refused read-only. Tenant/session, provenance, audit, chunk provenance, and queued-document hashes were unchanged. Only the synthetic legacy checkpoint and one blob were added. Safe hash: `52371cd865b3fcf538257d71524894f7887c56495bab8b6467a16fe4df7eadd0`. |

For the overflow comparison, the accepted resume updated only `budget_ledger`
between the original pause checkpoint (hash
`900ea10db72a77c23d8af0b3c6ec1bd7e61cd5f5a413f3a0a0b940968e093cb9`) and
the first streamed step. From that pre-overflow boundary through cancellation,
checkpoint ID and values were unchanged (hash
`05bab189386cbbeef0facf81b4424818f93bcd9b2b261d040edcfa3a1dd561f3` before
and after). This separates the expected resume bookkeeping from writes that
would have occurred after completing the streamed graph node.

Schema-scoped preservation snapshot details for harden 9.7:

| Group | Before count / SHA-256 | After count / SHA-256 | Result |
|---|---|---|---|
| Tenant sessions | 4 / `5f035c87bcfee4b6ce12b0ffc82f7793ae9a45fe5ce77e375acc1e4cc8d8630d` | 4 / same | unchanged |
| Transcript provenance messages | 12 / `ac5190da9ef7200ff991c6cf1af7eea31db7b099aaa1a640752871f0aa13c002` | 12 / same | unchanged |
| Audit rows | 1 / `b6dbedc9b41d71ad3b88ee69232905534b21f7a38356749f57d815e082af0cc4` | 1 / same | unchanged |
| Chunk provenance | 1 / `14336ab86ba332f378b24d6d191641907c3ee5663c3d79fc759ea7153ac2f186` | 1 / same | unchanged |
| Queued document | 1 / `bbb7b5dcc495e74f36d918c61c1d68cf356f418943c6f4a55b5990478be33202` | 1 / same | unchanged |
| Checkpoints | 24 / `c1d04d97605cc1dacdd58a47b8cfba127950b53db4996add3ca833a9c9fa5d23` | 25 / `d2c2371dafa207018582d9a09a9ee08af4c40779188a5965a2da1eefcc87e303` | one synthetic v7 fixture added |
| Checkpoint blobs | 107 / `d73461d6761ef2ab372777722e41fb18693e478e389a6d85dd21d8da9f51ba49` | 108 / `2447cb54d8915823411817390cf43bb02ee1851d4a4d011d8ca4c11620e25fd1` | one synthetic blob added |
| Checkpoint writes | 254 / `2411377b3f7d7c2fb22fe028df0cd2ea0a33ec4433eb77a981a6615be5e76602` | 254 / same | unchanged |
| Checkpoint migrations | 10 / `b4cee96465376f6d71a217789116600343cd9248dd821c85885a0fb0104fcb68` | 10 / same | unchanged |

Cleanup reported true for every check: all scenario locks were already released
before cleanup; exact generated Redis keys were absent; the generated schema
was absent; the SSE sinks, Redis client, ORM engine, and checkpointer were
closed. No Docker or provider calls were used. No tests were run and no test
file was changed. The test-tree status fingerprint remains
`76bbecff89faa45970cf08fb188622fc6d51d986f671ee80d267b19abebdc083`.

The earlier boundary incident remains disclosed above: only unqualified
read-only counts were observed against shared public transcript tables
(369 sessions, 10,899 messages), with no row content read and no mutation. It
is not evidence for this acceptance. The completed guarded run performed no
public transcript query and verified generated-schema and exact-key absence.

## Task 6.9 and 8.5 guarded follow-up (2026-11-30)

The complete guarded production-boundary harness was rerun after adding one
deterministic terminal scenario. The terminal graph omits `final_report` and
therefore exercises the existing `FINAL_REPORT_MISSING` invariant; it does not
inject an exception into the service or replace any production repository.
The run used the real schema-scoped LangGraph checkpointer, transcript
repositories, `AgentSaulService`, Redis lease, and `SSERunSink`.

| Clause | Result | Evidence |
|---|---:|---|
| Terminal wire failure | PASS | Exactly one terminal `RUN_ERROR` was emitted with code `FINAL_REPORT_MISSING`; no `RUN_FINISHED` followed it. The AG-UI `RunErrorEvent` protocol schema has no `retryable` field, so the harness observed the production `ErrorEvent` immediately before sink encoding: the same code had `retryable=false`. The fixed client explanation was `The Agent Saul run could not continue.` and contained no fixture/provider detail. |
| Durable terminal classification | PASS | The real transcript projection persisted a typed `turn_closed` outcome of `failed`; the session status was `failed`; the checkpoint reached graph END; two transcript rows had unique ordered `(turn_seq, ordinal)` values and non-empty source checkpoint provenance. |
| No retry and resource release | PASS | The terminal phase was invoked exactly once, the producer completed, no phase exception occurred, the exact Redis lease was absent afterward, and checkpoint/transcript integrity remained true. |
| Cancellation and authorized recovery | PASS | The existing ASGI disconnect, durable cancellation, fresh authorization, retained-checkpoint resume, message lifecycle, and bounded SSE overflow/retry clauses remained green in the same run. |
| Flag rollback / legacy WebSocket | PASS | Enabled console/HTTP surfaces were reached; all seven flag-off paths returned 404 without unrelated durable mutation. The legacy frames were exactly `token`, `token`, `node_start`, `token`, `token`, `token`, `node_end`, `done`; the session completed, the exact lease released, and two synthetic message rows were projected. |

The earlier `agui_8_5` failure was a stale harness expectation, not a
regression from `3631b062` or `891e113e`, and not shared dirty-work
interference. That expectation required a `hitl_interrupt` frame and three
new transcript rows. The rollback graph mode selected by the completed
implementation follows the direct-completion path after `3631b062`, so the
production transcript is the deterministic eight-frame sequence above with
two rows. The focused acceptance expectation now matches that established
rollback contract without weakening flag-off 404s, no-durable-mutation, or
lease-release guarantees.

The authoritative JSON result reported `agui_3_12`, `agui_3_16`, `agui_6_9`,
`agui_8_5`, and `harden_9_7` all true. The terminal scenario safe hash was
`33491799d49c9496c4a3a1da7e08f0ba8f6c2ea5ed08ac7ea7b0b5cd0f2b3ccf`; the
rollback safe hash was
`d38171e6fee5aaa7bd988e2d90521dd2d5a5890902d86071672b8b3867b68038`.
Cleanup reported true for all checks: every scenario lock was released before
cleanup, the generated schema was absent, exact Redis keys were absent, and
the SSE sinks, Redis client, ORM engine, and checkpointer were closed. The
JSON artifact contained only allowlisted structural facts and hashes.

## Final remaining-gate audit (2026-11-29)

Task 2.9 was rerun without permitting formatter writes to the test tree. The
format check reported all 1,240 files already formatted, and `uv run ty check
src/` passed. `uv run ruff check apps/api/src/ tests/` reported 12 diagnostics confined
to pre-existing dirty test files. The full pytest invocation stopped during
collection on two existing blockers: the two `test_metrics.py` modules import
under the same top-level name, and `test_run_projection.py` constructs an
`InterruptOpened` fixture without the now-required `interrupt_id`,
`response_schema`, and `metadata`. No test file was changed: the before/after
test-tree status SHA-256 was
`76bbecff89faa45970cf08fb188622fc6d51d986f671ee80d267b19abebdc083`.
Task 2.9 therefore remains open under the explicit no-test-edit instruction.

Computer-use inventory returned `apps: []` and `browsers: []`. A direct attempt
to open the in-app browser returned `Browser is not available: iab`. Therefore
the manual cancel/resume/error presentation, keyboard and assistive-technology
inspection, responsive viewport and unsent-decision preservation, complete
browser walkthrough, and runtime CSP console inspection cannot be observed.
Tasks 6.9, 6.11, 6.16, 6.17, and 7.4 remain open rather than substituting
source inspection for their stated browser evidence.

No Caddy, Nginx, or HAProxy executable is installed and no API, frontend, or
proxy listener was present on the expected local ports. The repository contains
the already-reviewed Caddy configuration, but the required live unbuffered
long-stream and spoofed-forwarded-header proxy observation cannot be performed
without a proxy surface. Task 7.3 remains open. No Docker was used, and the
already accepted cancellation, overflow, and rollback utility was not rerun.

## Live Caddy SSE and forwarded-header acceptance (2026-11-29)

Task 7.3 is accepted against a temporary loopback-only Caddy 2.11.9 process
and a synthetic ASGI SSE backend. The official release checksum file matched
its published SHA-256, and its SHA-512 entry matched the downloaded Linux AMD64
archive. Nothing was installed system-wide and Docker was not used.

The checked Caddy configuration now gives the Agent Saul run route its own
2,100-second `stream_timeout` and `response_header_timeout`, above the
1,800-second application wall-clock budget. It does not set
`flush_interval -1`: Caddy flushes `text/event-stream` immediately, while the
negative mode would deliberately keep the upstream request alive after a
client disconnect and conflict with response-owned cancellation.

The live HTTPS proxy observation recorded:

- HTTP 200 with `Content-Type: text/event-stream` and
  `X-Accel-Buffering: no`;
- first frame after 0.006 seconds;
- 31 heartbeat comments plus start and terminal data frames;
- terminal delivery after 312.087 seconds, beyond the former 300-second Cloud
  Run timeout;
- a maximum observed inter-frame gap of 12.052 seconds, with no buffered burst
  or proxy timeout.

For the forwarded-header boundary, a request through trusted loopback Caddy
reached the backend with reconstructed `https` even when the client supplied a
conflicting `X-Forwarded-Proto`. A direct request bound to untrusted
`127.0.0.3` and carrying `X-Forwarded-Proto: https` remained `http` at the
backend. This demonstrates that forwarded scheme data is accepted only from
the configured immediate peer. The production Compose topology still uses the
fixed `172.29.254.2` Caddy peer, while Cloud Run's `*` setting remains confined
to managed ingress.

Both temporary listeners and the downloaded release bundle were removed after
the run. No repository test file, environment file, application data, provider,
or shared service was used.


## Task 2.9 verification (2026-11-29)

Independent verification completed the Task 2.9 gate. `ruff format --check`
reported all 1,241 files formatted; Ruff all passed; Ty passed;
`ast-grep scan apps/api/src/` passed; full `uv run pytest` passed with 3,042
passed, 1 skipped, and 92 deselected (exit 0, 272.22 seconds); strict
OpenSpec validation passed; and `git diff --check` passed. Pytest emitted six
warnings, not failures: five upstream Pydantic deprecation warnings and one
unawaited `AsyncMock` warning in the named billing credit test.

## Browser acceptance attempt (2026-11-29)

The canonical `make smoke` first failed because the API was not listening. The
API was started with `make backend BACKEND_HOST=127.0.0.1 BACKEND_PORT=5000`;
startup completed, and a subsequent `make smoke` reused the registry's existing
principal, received the expected registration conflict, refreshed its session,
and returned `health 200`. No credential values were recorded here.

The console production bundle was built with the repository-pinned Bun 1.4.4
command `bun run build`. With the development configuration's
`AGENT_CONSOLE_ENABLED=False`, the first browser request to
`http://localhost:5000/console/` returned the API's JSON 404 envelope, and the
browser console showed one failed-resource 404. This did not serve the console
HTML or its CSP headers.

The API was then restarted with the process-only override
`AGENT_CONSOLE_ENABLED=true`. That startup failed with
`PostgreSQL startup failed`; `/health` did not become available. The failed
process exited. The preview tab opened for this attempt was closed afterward.
No console development server or proxy was started. No AG-UI run, decision,
transcript, tenant switch, keyboard walkthrough, responsive interaction, or
CSP/inline-script check against a served console bundle was performed. Tasks
6.9, 6.11, 6.16, 6.17, and 7.4 remain open; the response 404 is not acceptance
evidence for those clauses.

## Task 7.4 — Built console under the serving CSP (2026-11-29)

The flag-on local API returned the built console at `/console/` with HTTP 200.
The production HTML and all five content-hashed CSS/JavaScript assets loaded
with HTTP 200. The HTML response carried
`Content-Security-Policy: default-src 'self'; script-src 'self'; style-src
'self'; connect-src 'self'; img-src 'self'; font-src 'self'; object-src
'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'` and
`X-Content-Type-Options: nosniff`. A same-origin fetch of the served HTML
confirmed `Cache-Control: no-cache, no-store, must-revalidate`.

The browser console recorded no CSP or inline-script violation. It did record
the expected unauthenticated bootstrap 401, followed by a `/login` 404 because
this API deployment has no login page. This blocked the authenticated console
walkthrough but did not prevent the built SPA and assets from loading under the
serving CSP. Task 7.4 is accepted; tasks 6.9, 6.11, 6.16, and 6.17 remain open.

## Remaining AG-UI browser acceptance attempt (2026-11-29)

The flag-on API became healthy after startup was allowed more than 90 seconds:
`/health` returned HTTP 200 and `make smoke` passed. The existing testing
session was refreshed by the repository target without recording credential or
cookie values. The built console was then served by FastAPI at `/console/`.

The shared preview loaded the application shell and hashed assets, but its
browser profile had no authenticated session. Bootstrap returned HTTP 401 and
the app redirected to `/login`, which returned HTTP 404. A separate Vite
development-server attempt showed the unauthenticated workspace-unavailable
state and returned 404 for the API bootstrap path. No run, interrupt, decision,
tenant switch, transcript page, or synthetic data mutation was performed.
Thus 6.9 and 6.17 have no passing observation; 6.16's required responsive
decision-preservation flow was not reachable.

The preview provided page and accessibility-tree snapshots but no actual
screen-reader runtime. Keyboard traversal of decision controls could not be
performed because the authenticated console was unavailable. Task 6.11 remains
open pending a keyboard-only review and inspection with an actual screen reader.
The `browser_surface` registry gate is open; viewer and cross-tenant persona
metadata remain placeholders because the documented testing-user workflow only
handles the default principal, and the current auth role contract has no
`viewer` role. No unapproved identity or role was created.

### Follow-up authenticated browser attempt (2026-11-29)

The running API was started on loopback with the existing
`AGENT_CONSOLE_ENABLED=True` setting; `.env.development` still has
`MAX_UPLOAD_SIZE=52428800`. `make smoke` passed after startup. The named persona
path in `testing_user.py` provisioned `viewer` and `cross_tenant` through the
production registration, verification, and login endpoints. Both are verified
`UserRole.USER` accounts. Their registry entries have distinct user ids and
distinct `personal:<user_id>` tenant ids, contain live-cookie expiry metadata,
and remain in the gitignored mode-0600 registry. The default-principal behavior
is unchanged. Authenticated bootstrap returned HTTP 200 for both personas.

The T3 preview opened the built console in its isolated Incognito profile. The
preview API has no cookie-import operation, so a one-request loopback helper
replayed the registry-backed access cookie as `HttpOnly; Secure; SameSite=Lax`
and redirected to `/console/`; the token was not placed in page JavaScript or
printed. The browser then confirmed bootstrap HTTP 200. This exposed that
same-origin browser GETs omit `Origin`; the former strict mutation guard rejected
the session-list request before authorization. Read-only session/transcript
GETs now admit an absent `Origin` only with `X-Agent-Console` and, when present,
`Sec-Fetch-Site: same-origin`; any supplied mismatching Origin and any
cross-site Fetch Metadata value remain refused. The AG-UI run POST retains the
strict existing Origin guard.

The session-list request next failed closed with HTTP 500
`INFRASTRUCTURE_ERROR: Unable to resolve tenant document capability` for both
personas. The application could not construct its server-owned document
allowlist, so no document picker, run, stream, interrupt, history page, tenant
switch, or decision control was reachable. No synthetic document or session
state was created. Consequently tasks 6.9, 6.16, and 6.17 remain unchecked: no
cancel/resume or terminal-error behavior was observed, no responsive drawer or
unsent-decision preservation was observed, and the documented end-to-end
walkthrough was not completed.

Read-only diagnosis found PostgreSQL SQLSTATE `42703` (`documents.deleted_at`
does not exist). `alembic current` reports revision `0035`; local heads report
`0039`, and migration `0038_document_soft_deletion` adds that column. The
application is pointed at a cloud Timescale database, while the
`real_client_data` gate is closed, so no migration was run. Resume acceptance
after the owner provides an approved test database at revision `0039` or
explicitly authorizes a safe migration target.

The host has Orca, Speech Dispatcher, AT-SPI registry services, and a graphical
session, but no Orca process was active. The T3 preview exposed only DOM and
accessibility-tree snapshots and did not attach its isolated browser profile to
the host AT-SPI session. Decision controls therefore could not be reached for
keyboard-only or screen-reader acceptance. Task 6.11 remains unchecked. To
unblock it, enable an Orca-connected browser surface for the isolated test
profile (or provide a Linux Firefox session with Orca active and the same
approved test session loaded); a DOM accessibility tree alone is insufficient.

The persona helper and GET-origin guard received focused Ruff/format/Ty checks;
the persona role-mapping unit test passed before the later request to skip
additional tests. These partial observations do not close any of tasks 6.9,
6.11, 6.16, or 6.17. Task 7.4's existing passed evidence remains intact.

### Schema-isolated acceptance preflight (2026-11-29)

The owner authorized a unique disposable schema on the configured development
Timescale/Postgres target, migrations through 0039 within that schema, synthetic
acceptance data, and exact-key cleanup. Before creating the schema, review of
revision 0034 found `_table_exists()` explicitly calls
`to_regclass('public.<table>')`. The stock Alembic chain would therefore inspect
`public`, contrary to the owner boundary. A temporary copy of the Alembic
revision narrowed that check to the current schema and scoped its constraint
lookup there. The isolated migration then stopped before 0039 because the
`vector` type was unavailable on the schema-only search path. The runner dropped
the exact disposable schema and verified it absent; the earlier generated
schema name was also absent on a prefix-scoped schema-name check. No API process,
smoke session, synthetic row, Redis key, graph node, or object was created.
Acceptance remains blocked until the development target can resolve required
extensions without adding `public` as a data lookup path.

The existing `viewer` and `cross_tenant` registry entries were checked without
printing identity or session values: both remain provisioned verified ordinary
users with distinct tenant identities and unexpired sessions. No identity was
created. The console read guard now requires `X-Agent-Console` plus
`Sec-Fetch-Site: same-origin` when a browser GET omits `Origin`; a mismatched
Origin or cross-site metadata is rejected, and the AG-UI run POST still requires
an explicit matching Origin. Seven focused guard/persona tests passed, as did
Ruff, Ty, `ast-grep scan apps/api/src/`, CodeGraph sync, strict OpenSpec
validation, and `git diff --check`.

`make selfcheck` passed Ruff and Ty, then stopped at `lint-imports` before pytest.
It reported existing retrieval-feedback layering violations in
`app.capabilities.ai.evaluation.retrieval_feedback` and
`app.features.documents.application.retrieval.feedback` / `queue`; those files
are outside this acceptance change and were not altered here. Tasks 6.9, 6.16,
and 6.17 remain unchecked because no browser flow was run. Task 6.11 remains
unchecked for the separate Orca/AT-SPI session, and task 7.4's accepted CSP
evidence above is unchanged.

### Shared selector and responsive source recheck (2026-11-30)

Static review confirms `main.tsx` renders `TenantIdentityProvider` and the
`TenantSelector` above both the AG-UI route and `/console/retrieval-feedback`.
The provider clears the active request tenant while loading memberships, only
restores a prior choice found in the live membership response, and rejects
selections absent from that response. An accepted selection updates the shared
request header and dispatches the tenant-change event consumed by both route
surfaces; `fetchConsole` aborts requests from the previous tenant before the
event handlers clear route state. Backend membership authorization remains the
final authority.

The selector tests cover empty, single and multiple membership rendering,
native keyboard-operable selection, status/error announcements, and rejection
of an unlisted tenant. The shared retrieval integration tests cover the tenant
change event, `X-Tenant-Id`/`X-Agent-Console` request headers, and synchronous
abort of an in-flight request. The console check, lint, focused formatting,
production build, and seven focused tests passed on 2026-11-30.

The existing responsive workspace source review still shows adjustable desktop
history, focus-managed narrow drawers, loading/empty/offline/reconnecting
announcements, and bounded theme/reduced-motion preferences. No usable browser
preview was available for this pass, so this does not verify narrow/desktop
rendering or preservation of an unsent decision during a viewport transition.
Task 6.16 remains unchecked pending the live browser walkthrough; task 6.11
also remains open.

### Follow-up scoped browser attempt (2026-11-29)

The development target was reopened only through a uniquely named disposable
schema. Its isolated Alembic revision is 0039; `public.alembic_version` remains
0035. Every SQLAlchemy/asyncpg, psycopg checkpointer, and Alembic connection used
`search_path=<disposable>,public` with the disposable schema first. Catalog
checks resolved `vector` from its extension namespace in `public`, and all
application relations resolved in the disposable schema. `public` was present
only to resolve shared extension objects; no public application table was
queried. No change was made to the global/public Alembic revision.

The documented root testing principal refreshed successfully with `make smoke`
(login and `/health` both returned 200). The browser received its access cookie
through the one-request loopback bridge as HttpOnly, Secure, SameSite=Lax; the
cookie was never exposed to page JavaScript or printed. The console bootstrap
returned 200. The first session-list calls returned 403 because the frontend
omitted the required `X-Agent-Console: 1` marker on read-only requests; the
shared console API request helper now sends that marker, and the rebuilt bundle
loaded the console and empty session history successfully (HTTP 200).

T3 snapshots showed the desktop workspace at 1280x800 and the narrow workspace
at 390x844. At both sizes, authorized scope was empty and run submission stayed
disabled; the narrow layout exposed the session-history drawer, which rendered
its empty state. These checks do not cover an active stream, disconnect and
resume, interrupt decision, unsent decision preservation, history pagination,
tenant switching, or the documented adversarial and keyboard-only journeys.
No authorized document exists in the disposable schema, so those flows could
not be started. Tasks 6.9, 6.16, and 6.17 remain unchecked. Task 6.11 remains
unchecked and out of scope for this browser acceptance.

### Browser surface availability (2026-11-30)

T3 `preview_status` reported `available:false`, `visible:false`, and
`tabId:null`. Unified Computer Use was attempted twice: the initial surface
inventory (`cua.getState()`) and isolated Chrome tab creation both returned the
exact host error `CUA_REPL_ENABLED_SURFACES is required`. No browser tab or
authenticated session was created, and no screen-reader evidence was collected.

The API was available during this check: `/health` returned HTTP 200,
`/console/` returned the static shell, and its referenced JavaScript bundle
returned successfully with both the shared workspace label and retrieval route
present. These HTTP checks establish serving only; they do not establish
rendering or interaction. Task 6.16 remains unchecked until a T3 Preview or
Unified Computer Use browser surface is enabled for the environment.

### Guarded AG-UI browser recovery attempt (2026-11-30)

T3 Preview became available and an owned tab loaded the console. The
development-only fixture/server were started against the existing development
database at public Alembic revision 0039; no migration was run. The secure
loopback cookie bridge authenticated the registered test principal. Tenant
choices, bootstrap, session history, and synthetic document status returned
HTTP 200. The deterministic root-team acceptance document was shown Ready in
the workspace.

The browser transport was instrumented in-page to cancel the first response
after `STEP_STARTED`. The console showed its recoverable stream-ended message
and Resume control. The resume request used the original `RunScope`, contained
no interrupt answer entries, and reused the same `threadId`; this confirms the
wire-contract correction in `RunProvider`. The API returned HTTP 200 and the
stream emitted `TEXT_MESSAGE_END`, but the session-history row for that thread
was `failed`, and the tab redirected after its short-lived test session expired
before a final success state and answer could be recorded. A later clean
attempt stalled during pre-run scope/session handling. Closed PostgreSQL
transaction errors were logged during the disconnect cleanup path. Therefore
the retryable recovery success clause is still unproven and task 6.9 remains
unchecked.

A separate browser run of `controlled terminal` rendered the synthetic answer
and a persistent `LOCK_LOST` explanation stating that the run would not be
retried automatically. This verifies the terminal-error presentation clause,
but does not close 6.9 without the retryable success observation above.

The focused fixture/server/run-contract/interrupt/resume tests passed (44
tests). Console typecheck, lint, formatting check, and production build passed.
The build emitted the existing two Zod/Rollup annotation warnings. Fixture
cleanup removed only manifest-owned data: 3 documents, 3 chunks, 47 synthetic
history sessions, 87 synthetic history messages, 15 checkpoint threads, 2
memberships, 1 tenant, and 1 exact Redis lease key; no object or graph data
remained. The public schema stayed at 0039. The guarded API process was stopped;
the shared Vite listener was left running. The owned Preview tab is left open.

6.17 handoff: the deterministic fixture supplies plan approval/edit, human
review, terminal/retry, adversarial rendering, and 40 seeded history sessions
for pagination. The remaining browser walkthrough must observe plan edits,
human-review override, reload at an interrupt, history pagination, tenant
switch invalidation, adversarial rendering, and keyboard-only operation. A
real screen-reader inspection remains gated on an available assistive
technology surface; do not infer that evidence from the Preview accessibility
tree. Tasks 6.11, 6.16, and 6.17 remain open.

## Owner responsive de-scope and desktop browser acceptance (2026-11-30)

Owner decision: responsive/narrow/mobile UI is no longer a product or
acceptance requirement; desktop rendering is sufficient. Narrow/drawer source
is preserved as best-effort behavior and was not deleted. Responsive clauses
are removed as acceptance and archive blockers. Task 6.16 is closed on the
de-scope plus verified desktop layout, not as a mobile pass.

Runtime ownership for this pass: one generated fixture namespace
`agui_accept_20261129_94be007394fc509e` with a private mode-0600 manifest
outside the repository; one guarded acceptance server on `127.0.0.1:5011`
with `AGENT_CONSOLE_ENABLED=true`; one owned T3 Preview tab opened with
`reuseExistingTab=false`. Authentication used the guarded
`/__acceptance/session` bridge, which sets only an HttpOnly, Secure,
SameSite=Lax cookie from `ensure_test_session()`, and the documented
`testing_user.py` refresh. No credential or cookie value was read into the
page, a log, or this record. The pre-existing shared Vite listener on 5173
and all unrelated dirty checkout work were left untouched.

Observed by criterion (desktop only):

- **6.16 desktop layout:** at 1440/1892 CSS px the workspace rendered a
  two-column grid (`1000.8px 320px`) with a sticky sidebar, and the narrow
  drawer triggers were `display:none`. Theme `dark`, reduced motion `true`,
  and a resized 480px panel were applied and persisted under
  `agent-console-presentation-v1` containing only `{theme, reducedMotion,
  sidebarWidth}`; they survived a reload. No narrow-viewport, drawer, or
  unsent-decision-across-viewport result is claimed.
- **6.17 start/stream:** preflight accepted the scoped document, successive
  synthetic tokens appeared in the assistant region, and the progress rail
  showed `Analysis in progress` with matched step/completed entries and a
  Cancel control. The plan interrupt arrived as a complete descriptor (plan
  id/version, editable action/description, one step) with the header
  `Reviewer decision: plan approval`.
- **6.17 plan edit:** a step description was changed, a step was added, step 1
  was moved down (move-up became disabled at the top), and a step was removed.
  Removing every step and submitting `Modify and approve` was **not** blocked
  client-side; the server then refused the resume with a terminal
  `NOT_PAUSED` explanation. This contradicts the earlier static claim that an
  empty modified plan is stopped before resume.
- **6.17 keyboard-only:** with focus in the decision feedback textarea, Tab
  landed on `Approve plan` and Enter submitted it; the gate announced
  `Decision pending server confirmation…`.
- **6.17 cancel/resume handoff:** an early cancel of the `cancel resume`
  stream exposed `Resume this session`; activating it announced
  `Reconnecting to the same session. The server will restore its checkpoint.`,
  reopened the Cancel control, and streaming restarted. The private manifest
  recorded a second run on the same thread id with no new interrupt answer.
  This is UI handoff evidence only; no backend durability proof is repeated.
- **6.17 reload at interrupt:** reloading a decision surface reconstructed a
  clean workspace with no stale gate, no selected documents, an empty query,
  and empty history, while the presentation preferences persisted. A new
  scoped run remained available.
- **6.17 history pagination:** history loaded 30 of 47 scoped sessions;
  `Load more sessions` appended the remainder, removed the loader, and
  reported `More sessions loaded.`; opening a session showed its transcript
  with selection preserved after pagination.
- **6.17 tenant-switch invalidation:** switching from the acceptance team
  tenant to the registered personal tenant cleared the selected document, the
  56-character draft, all session rows, the open transcript selection, and
  the decision gate, and reported the workspace change.
- **Loading/empty/offline wording:** observed `Preparing your review
  workspace`, `Loading session history…`, `No records in scope yet`, and
  `Waiting for a run to begin.` The offline/reconnecting history branch was
  not triggered and remains source-path evidence only.
- **Terminal error presentation:** `NOT_PAUSED` rendered as `This run stopped
  with NOT_PAUSED. It will not be retried automatically.`

Blocked / not claimed:

- Human-review override and adversarial rendering were not observed. Browser
  resumes of a plan interrupt failed with `NOT_PAUSED` because the checkpoint
  had no pending interrupt at resume time, so the fixture never reached the
  human-review gate or the adversarial token stream. Resumable checkpoint:
  confirm resume checkpoint identity on the guarded server, repeat the
  approve path, then inspect the review fieldset and SafeMarkdown DOM for the
  inert `<img>`, the rejected `javascript:` href, and the safe
  `rel="noopener noreferrer"` link.
- No screen-reader result is claimed; task 6.11 remains out of scope.
- The terminal frame took roughly 38 s because pause persistence is slow on
  the configured cloud database; shorter client waits produced `stream ended
  unexpectedly` and are not acceptance evidence.

Verification gates for this pass: `bun check --threads 4` (17 files),
`bun run lint`, `bun fmt --check`, and `bun run build` passed;
`uv run pytest tests/unit/operations/test_agui_browser_fixtures.py
tests/unit/operations/test_agui_browser_server.py -q` → 10 passed;
`openspec validate ag-ui-copilotkit-console --type change --strict` → valid;
`git diff --check` on the five changed AG-UI artifacts → passed.

Cleanup for this pass: the owned Preview tab was closed; both guarded
listeners (the acceptance server on 5011 and the diagnostic server on 5012)
were stopped and their processes verified gone. Fixture cleanup deleted only
manifest-owned rows — 3 documents, 3 chunks, 49 history sessions,
93 history messages, 2 memberships, 1 tenant and 22 checkpoint threads —
and reported zero remaining Redis keys. The shared Vite listener on 5173 and
all unrelated dirty checkout files were untouched. No repository test, source,
or environment file was changed by this pass.

### Assistive-technology surface probe (2026-11-30)

Task 6.11 was probed for real assistive-technology evidence without editing
application source. The host's screen-reader stack partly works:

- `orca --replace --debug-file /tmp/opencode/orca-debug.log` started, registered
  on the dedicated a11y bus as AT-SPI client `:1.709`, and its debug file
  recorded the exact speech-presenter text, e.g.
  `SPEECH PRESENTER: Adjusted text: 'Screen reader on.'`. When a tree is
  reachable, Orca's spoken text is capturable as text on this host.
- `org.a11y.atspi.Registry` is present on the a11y bus
  (`unix:path=/run/user/1000/at-spi/bus`), but its cache returned
  `a((so)(so)(so)a(so)assusau) 0` — zero registered applications.

The browser surfaces are the blocker:

- T3 Preview was opened with `reuseExistingTab:false` in the registered
  `Firefox` profile (`profile-a100ec94-b61f-45ff-8762-d327ca01b3c2`). Process
  inspection found only Playwright `chrome-headless-shell` processes
  (`--headless --remote-debugging-pipe`, `chromium_headless_shell-1208`); no
  Firefox process and no browser client in the AT-SPI registry. The profile
  name does not change the engine, so Orca cannot attach to the T3 Preview
  surface.
- Real system Firefox (`/snap/firefox/9263`, snap-confined) started with a
  throwaway profile and registered bus name `:1.711`, but Orca's
  `org.a11y.atspi.Accessible` `GetRole` / `GetRoleName` calls were refused:
  `atspi_error: An AppArmor policy prevents this sender from sending this
  message to this recipient ... destination=":1.711" ...
  label="snap.firefox.firefox (enforce)"`. With zero applications in the
  registry cache, no accessibility tree was traversable and no announcement
  was observed.

Keyboard traversal was exercised only on a synthetic loopback probe page (two
native buttons plus a `role="status" aria-live="polite"` region) in the owned
Preview tab: `document.activeElement.id` was `approve`; `Enter` changed the
status to `Plan approved`; `Tab` moved focus to `reject`. This is programmatic
keyboard/DOM evidence. It is not screen-reader output and is not evidence for
the console's decision controls, which were not reachable without an
authenticated run.

No spoken announcement was observed for any required 6.11 case — decision
controls, pending/streaming/reconnecting/error statuses, plan and review
outcomes, conflict/terminal messages, focus changes, drawers, or tenant
context. Task 6.11 stays unchecked.

Unblock signal: provide an AT-visible browser session with the authenticated
console loaded — either a non-confined (APT/deb) Firefox with Orca attached
(`orca --debug-file <log>`) plus the existing development fixture and secure
loopback cookie bridge, an AppArmor rule allowing unconfined AT clients to call
`org.a11y.atspi.Accessible` on snap Firefox, or a T3/CUA browser surface that
genuinely registers with AT-SPI. Then drive keyboard-only traversal and read
the exact spoken text from Orca's debug file. A DOM accessibility tree or ARIA
snapshot alone is insufficient.

Cleanup: the owned Preview tab was closed; the throwaway loopback HTTP server,
Orca and Firefox processes were stopped; probe files and the empty
speech-dispatcher config directory were removed. The pre-existing Vite listener
and unrelated dirty work were untouched.

## Task 6.17 completion: interrupt-resume root cause and full desktop walkthrough (2026-11-30)

The prior blocker was real, but not a console/API resume-authorization defect.
It was a checkpoint write-order defect in the owned Agent Saul service plus a
strict-payload leak in the console's review fieldset. Both are fixed; every
remaining 6.17 criterion was then observed in the browser.

### Root cause — budget bookkeeping consumed the pending interrupt

Traced with an in-memory graph, then confirmed against the live Postgres
checkpointer and the guarded server. When a node calls `interrupt()`, LangGraph
stores the pending interrupt in the checkpoint's `__interrupt__` **pending
write**. `_emit_hitl_prompt` immediately called `_persist_budget_pause`, which
used `CompiledStateGraph.aupdate_state({"budget_ledger": paused})`.
`aupdate_state` applies a value *as if a node ran*: it creates a new checkpoint,
resolves the pending task and drops the `__interrupt__` write. The interrupt id
already shown to the reviewer then no longer exists in the checkpoint. The next
reconnect read `aget_state(...).tasks == []`, so `_gate_and_reconcile` emitted
terminal `NOT_PAUSED` ("Thread has no pending interrupt to resume"). Confirming
facts from the guarded run before the fix: raw checkpoint `tasks: []`,
`budget_ledger.suspended=True`, `active_started_at=None`, `plan_approved=False`.
`as_node`, `task_id` and re-applying the saved write to the new checkpoint were
all measured and do not preserve the task; the only correct path is a write to
the existing checkpoint.

This is a production defect, not a fixture artifact: `build_saul_graph` compiles
a plain `StateGraph` with the same checkpointer and the same `aupdate_state`
API. The earlier guarded rollout acceptance resumed an `active` in-process run
after cancellation (no HITL interrupt to drop), so it never exercised this
boundary. The strict contract from a01e5b90 and task 6.9 is unchanged: resume
still carries only the bounded interrupt answer, `to_command()` still discards
client state, and fresh live authorization plus checkpoint identity are still
validated before any `Command(resume=...)`.

### Fix (two minimal changes)

- `apps/api/src/app/features/agent_saul/application/service.py`: added
  `_write_checkpoint_channels`, which deep-copies the current checkpoint,
  replaces only the requested channel, bumps that channel's version, writes it
  back with `checkpointer.aput`, and restores the saved `pending_writes`
  verbatim. `_persist_budget_pause` and `_persist_budget_resume` now use it
  instead of `aupdate_state`. Measured on `AsyncPostgresSaver`: interrupt id
  unchanged, `next=('gateway',)`, step unchanged, ledger paused, and resume
  advanced to `human_review` with a fresh interrupt.
- `apps/console/src/DecisionGate.tsx`: the "Approve review" payload spread the
  UI-only `reason_max_length` into each override. The server's
  `AgentReviewOverride` uses `extra="forbid"`, so the first browser override
  was refused with `reason_max_length is not allowed.` The UI-only field is now
  stripped with the other presentation fields before submission.

### Runtime ownership for this pass

One generated namespace `agui_accept_20261129_b06b33b3964a9033`, one private
mode-0600 manifest at `/tmp/opencode/agui617-a1/manifest.json`, one guarded
server on `127.0.0.1:5231` with `AGENT_CONSOLE_ENABLED=true` and
`LIVE_BASE_URL=http://127.0.0.1:5231`, and one owned Preview tab opened with
`reuseExistingTab=false`. Authentication used `/__acceptance/session`, whose
bridge calls `ensure_test_session()` and sets only an HttpOnly, Secure,
SameSite=Lax cookie; no credential, cookie value or principal field was read
into the page, a log, a traceback or this record. The shared Vite listener on
5173 was untouched.

### Observed by criterion (desktop; evidence from this pass plus the recorded earlier pass)

- **start/stream/plan gate:** `Ctrl+Enter` in the review brief started a scoped
  run; the plan gate showed `Reviewer decision: plan approval`, plan id/version
  and the editable step.
- **plan edit:** step 1 description edited, a second step added with its own
  description, feedback entered, `Modify and approve` submitted; the server
  accepted it and streamed the analysis turn. Move-up was disabled at the top
  and move-down became enabled after the add.
- **review gate and override:** the run reached
  `Reviewer decision: human review required` with finding
  `risk:acceptance-risk-1`, original label `high`, opaque evidence handle, and
  allowed outcomes `low/medium/high/critical`. Override label `low`, reason
  code `browser-acceptance-override`, a comment and decision feedback were
  submitted; the gate closed, the progress rail reported `Run complete`, and no
  validation error remained.
- **reload at a live interrupt:** reloading while the plan gate was displayed
  produced a clean workspace — no gate, no selected document, empty query and
  empty history — while `agent-console-presentation-v1` still held only
  `{theme, reducedMotion, sidebarWidth}`.
- **offline/reconnecting:** with 30 history rows loaded, a controlled one-shot
  rejection of the `/api/v2/agent-saul/sessions?` fetch produced
  `More sessions could not be loaded. Retry when the service is online.` and a
  `Retry history` button. Restoring the fetch and clicking retry produced
  `Reconnecting to session history…` then `Session history loaded.` A normal
  `Load more sessions` then reported `More sessions loaded.` and removed the
  loader (58 rows in this pass: 47 seeded plus this pass's run sessions).
- **SafeMarkdown adversarial rendering:** the assistant region's DOM contained
  no `<img>` element (the `<img src=x onerror=alert(1)>` token was inert text,
  so no fetch), zero anchors with a `javascript:` href (the unsafe Markdown
  link stayed literal text), and exactly one safe anchor
  `href="https://example.invalid/evidence" target="_blank"
  rel="noopener noreferrer"`.
- **keyboard-only, cancel/resume handoff, tenant switch, terminal wording,
  30→47 pagination and preferences:** observed in the earlier pass recorded
  above and unchanged by these fixes.

### Verification gates for this pass

- New focused regression tests: 3 passed —
  `uv run pytest tests/unit/features/agent_saul/application/test_budget_checkpoint_preserves_interrupt.py -q`.
  They pin stable native interrupt identity, unchanged checkpoint step, correct
  paused/active ledger, successful resume, and fail-closed lease behaviour.
- `uv run pytest tests/unit/operations/test_agui_browser_fixtures.py tests/unit/operations/test_agui_browser_server.py -q` → 10 passed.
- `uv run ruff check` and `uv run ruff format --check` on the changed backend
  sources/tests → clean; `uv run ty check` on the changed backend files → clean.
- Console from `apps/console/`: `bun check --threads 4`, `bun run lint`,
  `bun fmt --check`, `bun run build` → all passed.
- `openspec validate ag-ui-copilotkit-console --type change --strict` → valid;
  `git diff --check` on the changed artifacts → passed.
- `uv run pytest tests/unit/features/agent_saul -q` → 427 passed, 2 failures in
  `test_ws_projection_golden.py`. Those two were reproduced with the original
  committed `service.py` and are pre-existing unrelated working-tree state; no
  golden fixture was edited in this pass.

### Cleanup for this pass

The owned Preview tab was closed; the guarded server on 5231 was stopped and
its process and listener verified gone. Fixture cleanup deleted only
manifest-owned rows: 3 documents, 3 chunks, 56 sessions, 124 messages,
2 memberships and 1 tenant, 25 checkpoint threads, and zero remaining Redis
keys; the manifest was removed. The pre-existing Vite listener on 5173 and all
unrelated dirty checkout work were untouched.

### Deterministic production-console accessibility harness (2026-11-30)

**Scope statement.** This pass is deterministic *production-console accessibility
acceptance*, not backend integration acceptance. It serves the real built
console (`apps/console/dist`) and the public HTTP/SSE/auth/tenant/session/
interrupt contracts from a standalone in-memory contract server. It imports no
application feature code and contacts no PostgreSQL, Neo4j, Redis, object
storage, or provider. Backend lifecycle remains accepted separately by task 6.9
and the guarded rollout utility. Authentication uses a synthetic local
HttpOnly `Secure` `SameSite=Lax` cookie set through a same-origin bridge; no
registry identity or credential is read or exposed.

**Harness.** `tools/operations/live_measurement/agui_a11y_harness.py` is the
deterministic contract server (unique loopback ports 5041/9566 defaults,
scenario selection by synthetic query token, ordered AG-UI SSE frames with
`plan_approval`/`human_review_required` interrupts, non-retryable
`FINAL_REPORT_MISSING`, retryable stream drop, offline history, and paginated
history/transcript). `tools/operations/live_measurement/agui_a11y_walkthrough.py`
launches official non-confined Mozilla Firefox 161.0 (SHA256 verified against
Mozilla's published `SHA256SUMS`), sets `MOZ_ENABLE_WAYLAND=0` so Firefox owns
an XWayland window, attaches Orca with a debug speech file, drives real keyboard
events through Firefox's WebDriver BiDi `input.performActions`, and captures the
exact `SPEECH PRESENTER: Adjusted text: '…'` utterances. It fails closed when a
required spoken assertion is missing. Focused contract tests live in
`tests/unit/operations/test_agui_a11y_harness.py` (26 tests).

**Spoken evidence, by criterion** (exact Orca utterances observed in the final
attempt; a criterion passes only when the expected token occurs in a real
`SPEECH PRESENTER` line, never in a DOM/ARIA snapshot):

- `tenant_context`: `Workspace`, `Choose a workspace to load tenant-scoped data.`
  (selection announcement not spoken in this attempt — see blocker).
- `plan_decision_controls`: `Reviewer decision: plan approval`, `Action`,
  `Plan step 1`, `Description`, `Modify and approve`.
- `plan_step_editors`: `Plan step 1`, `Description`, `Move step 1 down`,
  `Remove`, `Add step`, `Plan step 2`.
- `plan_edit_approve_outcome`: `Modify and approve`,
  `Decision pending server confirmation…`,
  `The server accepted the decision; waiting for the run outcome.`
- `plan_reject_outcome`: `Feedback (required to reject)`,
  `Reject with feedback`.
- `review_override_controls`: `Override label`,
  `Finding 1: a11y-finding-1 · high`, `Reason code`, `Comment`,
  `Decision feedback`, `Approve review`.
- `review_override_outcome`: `The server accepted the decision; waiting for the
  run outcome.`, `Run complete`.
- `status_pending`: `Decision pending server confirmation…`,
  `The server accepted the decision; waiting for the run outcome.`,
  `Preparing review…`.
- `status_streaming`: `Analysis in progress`.
- `status_error`: `Run needs attention`.
- `status_completed`: `Run complete`.
- `status_offline`: `Session history is offline. Retry when the service is
  online.`
- `focus_transitions`: `Action`, `Plan step 1`, `Description`,
  `Move step 1 down`, `Remove`, `Copy answer as plain text`,
  `Resume this session`.

**Not passing (blocker).** Three normative utterances were exposed in Orca's
accessibility-event stream (`CLIPBOARD PRESENTER` / `EVENT MANAGER` text-changed
records) but never reached `SPEECH PRESENTER: Adjusted text` in repeated bounded
attempts, so the fail-closed predicate correctly rejected them:

1. `tenant_context` — `Current workspace: AGUI A11Y Workspace.` was spoken in
   earlier attempts but not in the final one (AT-focus drift under the shared
   desktop session).
2. `status_reconnecting` — `Reconnecting to the same session. The server will
   restore its checkpoint.` is present in the AT event stream but is not spoken
   when the corresponding live region changes.
3. `terminal_explanation` — the fixed safe alert text
   (`This run stopped with FINAL_REPORT_MISSING. It will not be retried
   automatically.`) is present in the DOM and AT tree, and was confirmed by
   programmatic focus, but Orca did not utter it.

The harness demonstrates that the console exposes these states to assistive
technology; this desktop's Orca instance does not consistently vocalize those
specific aria-live/alert transitions while Firefox holds focus. Because the
acceptance contract requires spoken output for every criterion, task 6.11
remains unchecked. Unblock signal: an Orca configuration or session in which
aria-live/alert text-changed events are routed to the speech presenter (rather
than only the clipboard/event presenters) while Firefox has focus; then rerun
the harness and require all criteria to pass.

Cleanup: the harness terminates its Firefox, Orca, and contract-server
processes and removes profiles, logs, and temporary listeners in a `finally`
block. Probe artifacts from earlier diagnostics were removed separately; no
system package, AppArmor, or sudo change was made.

### 15/15 Orca speech acceptance (2026-11-30)

The three blocked utterances were re-investigated after
`595d74fb fix(console): persist runtime accessibility announcements`. The real
console was rebuilt with `bun install --frozen-lockfile && bun run build` and
served by the standalone database-free harness; the deterministic walkthrough
drove official SHA256-verified non-confined Mozilla Firefox 161.0 on XWayland
(`DISPLAY=:0`, `MOZ_ENABLE_WAYLAND=0`, `GTK_MODULES=gail:atk-bridge`) with Orca
50.3 attached and speech-dispatcher/espeak-ng as the speech system. The
fail-closed predicate remained unchanged: a criterion passes only when its
tokens occur in an actual `SPEECH PRESENTER: Adjusted text: '…'` line.

**Result: PASS, 15/15, `orca_attached: true`, `failures: []`.** Exact evidence
for the three previously missing criteria:

- `tenant_context`: `SPEECH PRESENTER: Adjusted text: 'Current workspace: AGUI
  A11Y Workspace.'` (also `Choose a workspace to load tenant-scoped data.`).
- `status_reconnecting`: `SPEECH PRESENTER: Adjusted text: 'Reconnecting to the
  same session. The server will restore its checkpoint.'`
- `terminal_explanation`: `SPEECH PRESENTER: Adjusted text: 'This run stopped
  with FINAL_REPORT_MISSING. It will not be retried automatically.'`

The other twelve criteria retained their distinctive spoken tokens:
`Workspace`, `Approve plan`, `Plan step 1` / `Description`,
`Decision pending server confirmation…`, `Reject with feedback`,
`Override label` / `Reason code` / `Approve review`, `Run complete`,
`Analysis in progress`, `offline`, `Run needs attention`,
`Copy answer as plain text` / `Resume this session`.

**Config and driver matrix** (same Orca profile throughout:
`~/.local/share/orca/user-settings.conf` — `enableSpeech: true`,
`speechVerbosityLevel: 1`, `enableKeyEcho: true`, `onlySpeakDisplayedText:
false`, `enableFlashMessages: true`, profile `Default`; no Orca setting was
changed):

| Run | Console | GNOME animations | Walkthrough | Result |
|---|---|---|---|---|
| initial reproduction | before `595d74fb` | on (`true`) | original | 0/15 — Orca spoke only its startup lines; GLib idle event consumer never ran (zero `Dequeued` events) while GNOME Shell emitted 10,229 `state-changed:showing` events and 10,583 events were dropped as "multiple instances in short time" |
| diagnostic | before `595d74fb` | off (`false`) | original | 14/15 — only `status_reconnecting` missing |
| harness fix | before `595d74fb` | off (`false`) | fixed | 15/15 |
| harness fix | before `595d74fb` | on (`true`, baseline) | fixed | 15/15 |
| decisive | rebuilt from `595d74fb` | on (`true`, baseline) | fixed | **15/15** |

**Diagnosis of the three blockers.** They were not one defect. The workspace
announcement was environmental: Orca's event manager coalesces same-type events
per application within 100 ms, and the desktop event flood starved the idle
callback that dequeues events for scripts, so no live-region text reached the
speech presenter. The reconnecting announcement also had a harness choreography
bug: `speak_element("status_error", …)` focuses the status paragraph and
toggles browse mode, so the following `ENTER` was delivered to that paragraph,
not to `Resume this session`; `resumeDropped()` never ran and the message never
entered the AT tree. The walkthrough now refocuses the Resume button before the
activation key and waits on observed Orca output (bounded 12 s poll) instead of
a fixed 2 s pause. Production `595d74fb` complements this by committing the
reconnect message with `flushSync` before resume-state removal and routing it
through a persistent polite live region. The terminal alert text was exposed as
AT `text-changed:insert:system` on role `notification`; with a persisting
assertive live region it is classified `TextEventReason.LIVE_REGION_UPDATE` and
handed to the speech presenter (`Dequeued` → `WEB: Event is from live region` →
`SPEECH PRESENTER: Adjusted text: …`).

**Gates for this pass:** `uv run pytest tests/unit/operations/test_agui_a11y_harness.py -q`
→ 26 passed; `uv run ruff format --check` and `uv run ruff check --no-cache`
on the changed walkthrough → clean; `uv run ty check` on the changed walkthrough
→ clean; `bun run build` → passed; `openspec validate ag-ui-copilotkit-console
--strict` → valid; `git diff --check` → passed.

Cleanup was performed by the harness `finally` block (Firefox, Orca, contract
server, profile and logs); the temporary work directory and all captured
evidence were removed after recording the utterances above. No production
source was edited by this pass.

## Archive-readiness recheck (2026-11-30)

An independent review found that `evaluate_evidence` accepted a multi-token
criterion when only one expected utterance appeared. For example,
`plan_decision_controls` could pass after `Approve plan` alone, without spoken
evidence for `Reject with feedback` or `Modify and approve`. The predicate now
requires every configured token to occur in actual `SPEECH PRESENTER: Adjusted
text:` evidence, and the unit suite pins rejection of partial evidence.

The real walkthrough was rerun with the production console and the deterministic
loopback server using official Firefox 161 and Orca. It timed out waiting for
the synthetic `human review required` heading before evidence evaluation; the
captured Orca log contained only its startup utterance, `Screen reader on.` No
15/15 result is claimed under the stricter contract. Task 6.11 is reopened
until a complete real browser + Orca run proves every configured token. The
failed attempt cleaned up its browser and Orca processes; its diagnostic files
were removed after inspection.

### Strict all-token revalidation remains blocked (2026-11-30)

The deterministic harness was hardened after the archive-readiness recheck:
bounded speech polling replaced fixed pauses, the resumed phase holds its
`starting` status for four seconds, the harness bounds GNOME Shell's AT-SPI
event flood for the run and restores the previous animation setting, and
focused-button captures were added for the leading control in each gate.
Focused gates pass: 30 harness/walkthrough unit tests, Ruff, and Ty.

Two decisive real Firefox 161 + Orca runs were made against the rebuilt
production console:

1. Focusing `Approve plan` before the nine-tab traversal moved Orca's locus of
   focus out of the web document into the browser page tab; the subsequent
   DOM focus actions produced no speech and the run timed out waiting for the
   `human review required` heading. The focus step was moved after the
   traversal for the second run.
2. The full sequence completed (`orca_attached: true`, `failures` below), but
   the corrected all-token predicate still failed. Missing spoken evidence,
   with zero occurrences anywhere in the captured Orca log:
   - `tenant_context`: `AGUI A11Y Workspace`
   - `plan_edit_approve_outcome` / `status_pending`: `Decision pending server confirmation`
   - `review_override_controls`: `Reject review`
   - `review_override_outcome` / `status_completed`: `Run complete`

   `Sending your decision` and `Preparing review` were spoken and captured.
   During this run Orca dequeued 434 events while GNOME Shell emitted 52,262
   `state-changed:showing` events and 27,087 were dropped as multiple
   instances. The four missing utterances correspond to live-region/status
   transitions that Orca did not vocalize in this session, not to absent DOM
   controls: the run reached the review gate, the completed run state, and the
   offline history state. This is Orca speech routing under AT-SPI event
   pressure, compounded in two cases by focus choreography (the focused
   `Reject review` button and the `aria-busy` status paragraph were not
   spoken). No expected token was weakened or removed.

Task 6.11 stays unchecked. The fail-closed predicate is unchanged: every
configured token must occur in a real `SPEECH PRESENTER: Adjusted text:`
utterance. Unblock signal: an Orca/AT-SPI session in which these four
live-region and focused-control announcements are reliably vocalized while
Firefox holds web-document focus, followed by one fresh decisive run.

### Private AT-SPI session feasibility and decisive matrix (2026-11-30)

A tiny real probe under a private Xvfb display, private `dbus-daemon` session,
and private `at-spi-bus-launcher`/AT-SPI registry confirmed the isolation seam:
verified non-confined Firefox 161 registered as an AT application, Orca
attached, a real BiDi `Tab` put keyboard focus on the probe button, real
`Enter` changed the live region, and its text was spoken as
`SPEECH PRESENTER: Adjusted text: 'Decision pending server confirmation'`.
The probe log had 2 `state-changed:showing` events, 0 drops, and zero GNOME
Shell or Remote Desktop events. The walkthrough now runs all seven segments in
one such private session and restores the desktop state afterwards.

One decisive seven-segment matrix was run against the rebuilt console at
`3cd4d6fd`. All segments attached Orca (`orca_attached: true`) and private
session counts stayed bounded: 10–18 `state-changed:showing`, 18–115 drops,
and zero GNOME Shell or Remote Desktop events per segment (versus 8k+ showing
and 27k drops on the host session). The corrected all-token predicate still
failed:

- `status_pending`: spoken evidence lacked `Preparing review`.
- `status_streaming`: no `SPEECH PRESENTER` evidence for `Analysis in progress`.
- `status_offline`: no `SPEECH PRESENTER` evidence for `offline`.
- `terminal_explanation`: no `SPEECH PRESENTER` evidence for `will not be retried automatically` or `FINAL_REPORT_MISSING`.

None of these tokens appears in any segment's speech log. The DOM states were
reached: the progress pane switched through its statuses, the terminal alert
was present and focused, and the offline segment drove `Retry history` while
still offline to reach the `historyStatus` wording containing `offline`. The
failure is Orca speech routing for those specific status/live-region changes,
not DOM/AT exposure and not a weakened predicate. The previously blocked
utterances (`AGUI A11Y Workspace`, `Decision pending server confirmation…`,
`Reject review`, `Run complete`) were spoken in this run. Task 6.11 stays
unchecked; no token was removed and no archive action was taken.

### Normative 6.11 scope correction and single scoped run (2026-11-30)

Independent review corrected the acceptance matrix to the task/spec contract.
`CRITERIA` now contains only the normative 6.11 evidence: `accessible approval
controls` (spec `agent-console-frontend`) requires keyboard-operable
approve/reject/modify controls, each plan step editor, decision-specific
`Decision pending server confirmation` and submission confirmation
(`Sending your decision`, `The server accepted the decision`), a decision-level
submission error `role=alert`, and spoken accessible names for both approve and
reject (the non-colour-only requirement). Every accepted normative token now
carries provenance: segment, selector/action, enabled and focus state, and the
exact `SPEECH PRESENTER` line; incidental full-log matches never credit a
normative control.

The following expectations were split into a non-gating `DEFERRED_CRITERIA`
matrix with recorded owners; none gates 6.11:

| Token | Owner |
|---|---|
| `Analysis in progress` | 6.2 / 6.4 / 6.17 — Streaming turn presentation / Progress visible |
| `Preparing review` | 6.1 / 6.16 — Document-scoped session start and responsive workspace loading |
| `offline` | 6.9 / 6.16 — Authentication, degradation and reconnect |
| `Reconnecting` | 6.9 / 6.17 — Retryable interruption |
| `Run complete` | 6.9 / 6.17 — Streaming terminal state |
| `Run needs attention` | 6.9 — Retryable failure |
| `AGUI A11Y Workspace` | 6.10 / 6.17 — Authenticated context bootstrap and invalidation |
| terminal retry text and `FINAL_REPORT_MISSING` | 6.9 / 6.17 — Non-retryable terminal error |
| `Resume this session`, `Copy answer as plain text` | 6.9 and 6.13 — Reconnect and safe rich-content rendering |

The database-free harness gained a deterministic `A11YDECISIONERROR` scenario:
phase 0 emits the plan interrupt, and the resume is refused with HTTP 409 and
the safe stable message `Decision submission was refused by the server.`. The
console surfaces that refusal as the DecisionGate `role=alert`, which the
walkthrough must prove in real Orca speech; no run-level `RUN_ERROR` is
substituted.

One decisive private-session matrix (plan, review, reject, error segments) was
run against the rebuilt console at `3cd4d6fd`. It failed before any speech: all
four segments raised `focus could not be verified`, so the first normative miss
is `plan_decision_controls` (no speech captured). Root cause is a harness
serialization defect: `focus_verified` returned a JavaScript object, but BiDi
`script.evaluate` yields a remote-object handle rather than a value, so the
focus/enabled state was never observed. The post-run fix serializes the state
with `JSON.stringify` and parses it in Python, with a focused unit test; it was
not re-validated by another matrix because the run budget was one attempt.
Task 6.11 stays unchecked and no archive action was taken.

## Independent 6.11 final re-check (2026-11-30)

An independent test agent ran **exactly one** private-session normative 6.11 matrix with the existing harness
(`tools/operations/live_measurement/agui_a11y_walkthrough.py --attempts 1 --keep`), after rebuilding the real console
from the working tree (`bun --bun vite build`, 5 content-hashed chunks). No source, harness, token, criterion, or
threshold was altered. The only runners were the script's `plan`, `review`, `reject`, and `error` segments; the
non-gating `DEFERRED_CRITERIA` never entered the verdict. This closes the serialization defect recorded above: the
matrix produced criterion evidence and a fail-closed verdict rather than a focus-verification timeout.

**Verdict: PASS.** `evidence.json` reports `failures: []` and `orca_attached: true`; all four segments reported
`error: null`. Independently re-running the fail-closed predicate confirmed every token of all 10 scoped `CRITERIA`
occurs in a real `SPEECH PRESENTER: Adjusted text:` line and zero non-speech lines were admitted. `plan_decision_controls`
proved all three approve/reject/modify controls spoken (the non-colour-only requirement), `plan_step_editors` spoke each
step's label/action/description, both pending and server-accepted decision utterances were spoken, the `review_override_*`
criteria spoke both approve and reject accessible names, and `decision_submission_error` spoke the refused-resume
`role=alert` verbatim. No token was weakened, deleted, or credited from an incidental full-log match.

**Commits under test** (all verified ancestors of HEAD): target-mapping `8b404d63` (HEAD), harness timestamp
re-attribution `af132994`, production decision-error announcement `cb17a627`, pending-announcement fix `3cd4d6fd`, and
private AT-SPI session infrastructure `8ebaa0e6`. The harness script, harness server, harness unit test, both
`DecisionGate` files, and both ledgers were clean in the working tree before the run; only the two ledgers are changed
by this re-check.

**Session / noise counts.** Official Firefox 161.0 (Mozilla-tarball SHA256 verified, non-confined,
`MOZ_ENABLE_WAYLAND=0`) driven by real WebDriver BiDi keyboard events, Orca attached 4/4 segments. Private session:
X display `:90`, private `dbus-daemon --session`, private `at-spi-bus-launcher --a11y=1 --screen-reader=1`; GNOME
animations forced `false` for the run and restored to `true` afterwards. Total captured `SPEECH PRESENTER` lines were
31 (plan), 28 (review), 21 (reject), 17 (error) = 97; of these, 31 carry normative action provenance and 3 are
non-gating deferred lines (`decision_submission_copy`, `status_pending_progress`, `status_completed` — each 1; all other
deferred criteria 0). The current harness does not emit AT-SPI event-drop counters, so isolation is evidenced by the
private stack, 4/4 attachment, zero segment errors, and the bounded logs above rather than by a host-event count.

**Clock invariant.** All 31 provenance records satisfy `assert_clock_axis`: trigger epochs lie within the current wall
clock (run window 1796012666.978–1796013095.593, i.e. 2026-11-30 04:24:26.978–04:31:35.593 UTC) and every utterance
epoch is within 24 h of its reference; there were zero clock-axis violations. Windows are reconstructed as disjoint by
`set_animations`/`speak_focused` sequencing — each `ActionWindow` closes at the next action's `trigger_at` — and every
utterance falls inside `[trigger_at, boundary_at)`: zero window/attribution violations. 24 of 31 records were recovered
from the closed log by `finalize_action_attribution` (`late_reattributed: true`), attributing Orca's delayed flush by
original utterance time rather than by log offset; 7 were live-attributed.

Exact action→speech provenance (segment, action, focus/enabled from `focus_verified`, trigger→utterance epoch,
closed-log flag, and the real speech line):

| Criterion | Segment | Action | focus/enabled | trigger→utterance (epoch s) | closed-log | Real Orca speech line |
|---|---|---|---|---|---|---|
| plan_decision_controls | plan | `verified_focus+orca_speech` | True/True | 1796012740.361→1796012740.580 | False | SPEECH PRESENTER: Adjusted text: 'Reject with feedback' |
| plan_decision_controls | plan | `verified_focus+orca_speech` | True/True | 1796012715.913→1796012716.075 | True | SPEECH PRESENTER: Adjusted text: 'Approve plan' |
| plan_decision_controls | plan | `verified_focus+orca_speech` | True/True | 1796012740.808→1796012740.914 | True | SPEECH PRESENTER: Adjusted text: 'Modify and approve' |
| plan_decision_controls | plan | `verified_focus+orca_speech` | True/None | 1796012794.572→1796012794.652 | True | SPEECH PRESENTER: Adjusted text: 'The server accepted the decision; waiting for the run outcome.' |
| plan_decision_controls | error | `verified_focus+orca_speech` | True/True | 1796013071.201→1796013071.418 | True | SPEECH PRESENTER: Adjusted text: 'Approve plan' |
| plan_step_editors | plan | `verified_focus+orca_speech` | True/True | 1796012715.583→1796012715.665 | False | SPEECH PRESENTER: Adjusted text: 'Description' |
| plan_step_editors | plan | `verified_focus+orca_speech` | True/None | 1796012666.978→1796012667.158 | True | SPEECH PRESENTER: Adjusted text: 'Plan step 1' |
| plan_step_editors | plan | `verified_focus+orca_speech` | True/True | 1796012691.312→1796012691.401 | True | SPEECH PRESENTER: Adjusted text: 'Action' |
| plan_edit_approve_outcome | plan | `verified_focus+orca_speech` | True/None | 1796012765.178→1796012765.293 | False | SPEECH PRESENTER: Adjusted text: 'Decision pending server confirmation…' |
| plan_edit_approve_outcome | plan | `verified_focus+orca_speech` | True/None | 1796012765.457→1796012765.565 | False | SPEECH PRESENTER: Adjusted text: 'Sending your decision. The session stays pending until the server resumes it.' |
| plan_edit_approve_outcome | plan | `verified_focus+orca_speech` | True/None | 1796012794.572→1796012794.652 | True | SPEECH PRESENTER: Adjusted text: 'The server accepted the decision; waiting for the run outcome.' |
| plan_reject_outcome | reject | `verified_focus+orca_speech` | True/True | 1796013009.724→1796013009.933 | True | SPEECH PRESENTER: Adjusted text: 'Feedback (required to reject)' |
| plan_reject_outcome | reject | `verified_focus+orca_speech` | True/True | 1796013034.123→1796013034.263 | True | SPEECH PRESENTER: Adjusted text: 'Reject with feedback' |
| review_override_controls | review | `verified_focus+orca_speech` | True/True | 1796012826.444→1796012826.653 | True | SPEECH PRESENTER: Adjusted text: 'Override label' |
| review_override_controls | review | `verified_focus+orca_speech` | True/True | 1796012851.091→1796012851.197 | True | SPEECH PRESENTER: Adjusted text: 'Reason code' |
| review_override_controls | review | `verified_focus+orca_speech` | True/True | 1796012875.418→1796012875.524 | True | SPEECH PRESENTER: Adjusted text: 'Decision feedback' |
| review_override_controls | review | `verified_focus+orca_speech` | True/True | 1796012899.761→1796012899.888 | True | SPEECH PRESENTER: Adjusted text: 'Reject review' |
| review_override_controls | review | `verified_focus+orca_speech` | True/True | 1796012924.047→1796012924.151 | True | SPEECH PRESENTER: Adjusted text: 'Approve review' |
| review_override_outcome | review | `verified_focus+orca_speech` | True/None | 1796012953.545→1796012953.651 | True | SPEECH PRESENTER: Adjusted text: 'Run complete' |
| review_override_outcome | review | `verified_focus+orca_speech` | True/None | 1796012977.912→1796012978.004 | True | SPEECH PRESENTER: Adjusted text: 'The server accepted the decision; waiting for the run outcome.' |
| status_pending | plan | `verified_focus+orca_speech` | True/None | 1796012765.178→1796012765.293 | False | SPEECH PRESENTER: Adjusted text: 'Decision pending server confirmation…' |
| status_pending | plan | `verified_focus+orca_speech` | True/None | 1796012765.457→1796012765.565 | False | SPEECH PRESENTER: Adjusted text: 'Sending your decision. The session stays pending until the server resumes it.' |
| status_pending | plan | `verified_focus+orca_speech` | True/None | 1796012794.572→1796012794.652 | True | SPEECH PRESENTER: Adjusted text: 'The server accepted the decision; waiting for the run outcome.' |
| decision_submission_error | error | `verified_decision_alert_focus+orca_speech` | True/None | 1796013095.593→1796013095.895 | True | SPEECH PRESENTER: Adjusted text: 'HTTP 409: {"success":false,"error":{"message":"Decision submission was refused by the server.","code":"DECISION_REFUSED"}}' |
| focus_transitions | plan | `verified_focus+orca_speech` | True/True | 1796012740.361→1796012740.580 | False | SPEECH PRESENTER: Adjusted text: 'Reject with feedback' |
| focus_transitions | plan | `verified_focus+orca_speech` | True/None | 1796012666.978→1796012667.158 | True | SPEECH PRESENTER: Adjusted text: 'Plan step 1' |
| focus_transitions | plan | `verified_focus+orca_speech` | True/True | 1796012715.913→1796012716.075 | True | SPEECH PRESENTER: Adjusted text: 'Approve plan' |
| focus_transitions | plan | `verified_focus+orca_speech` | True/True | 1796012740.808→1796012740.914 | True | SPEECH PRESENTER: Adjusted text: 'Modify and approve' |
| focus_transitions | review | `verified_focus+orca_speech` | True/True | 1796012899.761→1796012899.888 | True | SPEECH PRESENTER: Adjusted text: 'Reject review' |
| focus_transitions | review | `verified_focus+orca_speech` | True/True | 1796012924.047→1796012924.151 | True | SPEECH PRESENTER: Adjusted text: 'Approve review' |
| focus_transitions | reject | `verified_focus+orca_speech` | True/True | 1796013034.123→1796013034.263 | True | SPEECH PRESENTER: Adjusted text: 'Reject with feedback' |

**Cleanup.** The harness terminated its contract server, private AT-SPI launcher, private D-Bus daemon, and private
Xvfb in its `finally` block and restored GNOME animations to their prior `true` value. Post-run checks found no owned
Firefox/Orca/Xvfb/private-DBus/private-AT-SPI processes and no `X90` socket; the only remaining dbus/at-spi processes
are host-session ones started 2026-11-29 19:39, before this run. The temporary work directory
(`/tmp/opencode/agui-a11y-6111-recheck`, including the verified Firefox tarball, four Orca debug logs, and
`evidence.json`) is removed after this record is written; only the two ledger files are committed. No other task,
archive, or file was modified.
