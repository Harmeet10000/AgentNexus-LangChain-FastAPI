# Agent Saul AG-UI rollout acceptance

Run this manually from the repository root against the configured development
services:

```bash
ENVIRONMENT=development uv run python tools/operations/live_measurement/agui_rollout_acceptance.py --i-understand-dev-only --json
```

The runner refuses to start without the explicit acknowledgement and an
`ENVIRONMENT` value of `development` or `test`. It prints one allowlisted JSON
object and exits nonzero until every requested rollout clause passes.

Each invocation creates one random `agui_accept_<hex>` PostgreSQL schema and
tracks every scenario's exact random Agent Saul lock key. The transcript tables
use SQLAlchemy schema translation into that schema; the production LangGraph
checkpointer is opened with that schema as its `search_path`. Before querying,
the runner asserts `current_schema()`, `search_path`, and
`current_schemas(false)`, checks the checkpointer and ORM pool connections, and
verifies ORM compilation targets the generated schema. Raw checkpointer SQL
uses validated, quoted schema identifiers. The runner uses the production
`ThreadLock` implementation. Cleanup closes the checkpointer, releases owned
leases, closes clients, drops only the generated schema, then verifies that
schema and every exact scenario key are absent. It performs no Redis scan,
broad delete, database reset, or provider call.

## Current evidence

The authoritative guarded run (`final-07`) on 2026-11-28 completed all five
non-browser scenarios and exited **0**. It used one generated PostgreSQL
schema, the production LangGraph checkpointer and `ThreadLock`, schema-translated ORM access, real
transcript repositories/UOWs, real SSE sinks, and the actual legacy WebSocket
route. The model and graph nodes were deterministic synthetic implementations;
no paid provider, browser, Docker, or external tenant data was used.

The scenario evidence is recorded in the OpenSpec acceptance record. Summary:

- **3.12:** an actual `RunEventSourceResponse` received ASGI disconnect after
  response streaming and service-producer startup. The service durably wrote
  `cancelled`, held then released the exact lease, preserved checkpoint ID and
  values, and left no producer or graph task running. A retained checkpoint
  was then resumed with the first fresh live authorization read at the phase
  boundary. It returned role revision 2, matching the service context. The
  resumed phase used a new assistant message ID and completed its message
  lifecycle.
- **3.16:** the real `SSERunSink` used a 24-frame queue and five-second
  deadline. The client stopped after the first step; the sink reached 24
  queued frames, emitted an ordered 21-token prefix, recorded
  `consumer_overflow`, and durably cancelled/released the service phase. The
  accepted resume changes the pause checkpoint’s `budget_ledger`; the hash and
  checkpoint ID observed at the first streamed step stayed unchanged through
  overflow cancellation. The acceptance predicate uses the sink's overflow
  telemetry plus its propagated overflow exception as evidence that the
  configured `fail_after(5)` send deadline expired. The measured wait after
  the client prefix is diagnostic because its timer starts after some of that
  deadline may already have elapsed. A new authorized service phase on the
  same thread completed successfully.
- **8.5:** flag-on and flag-off app rebuilds exercised the HTTP surfaces. The
  console returned 200 while enabled; the seven console/AG-UI/session/
  transcript/export paths returned 404 when disabled. The legacy WebSocket
  completed its synthetic run and projection. Before/after schema-scoped
  hashes showed only the expected synthetic session, messages, and checkpoint
  rows changed; prior synthetic rows stayed unchanged.
- **9.7:** a v7 checkpoint was read through the production read graph and
  hydrated to the current schema. The compatibility retrieval adapter ran; a
  queued document reported `not_ready` and service preflight refused the
  read-only run. Tenant/session, transcript provenance, audit, chunk
  provenance, and queued-document hashes stayed unchanged. Only the synthetic
  legacy checkpoint and its blob were added.

PostgreSQL access is fail-closed. Before checkpointer setup, the runner asserts
that `current_schema()`, `search_path`, and `current_schemas(false)` resolve
only to the generated schema. It verifies the checkpointer pool, asserts the
SQLAlchemy pool connections, and compiles ORM table objects through the active
`schema_translate_map`. Raw application SQL uses explicit validated quoted
schema identifiers. There are no `public` fallbacks or Redis scans. Cleanup
verified the generated schema absent, every invocation-generated exact Redis
key absent, all scenario leases released before cleanup, and all clients,
engines, sinks, and the checkpointer closed.

Operational disclosure retained: an earlier harness iteration issued
unqualified, read-only aggregate counts for `public.chat_sessions` and
`public.chat_messages` (369 and 10,899). It read no row content and made no
mutation. That was outside the authorized generated-schema boundary and is not
acceptance evidence. Its generated schema and exact Redis key were cleaned and
verified absent. The completed run used the schema guards above and did not
query public transcript tables.

The final-07 JSON showed all AG-UI acceptance checks and harden 9.7 true, and
all exact-key/schema/resource cleanup checks true. Its 9.7 before/after counts
and hashes are recorded in the acceptance record. The JSON file was captured
outside the repository and removed after review. No tests were run or test
files changed.

Browser-only acceptance remains open. The guarded utility exits 0 only when
all five required non-browser scenarios and exact cleanup checks pass.

The full acceptance record and prior probes are in
[`static-acceptance.md`](../../openspec/changes/ag-ui-copilotkit-console/static-acceptance.md).
