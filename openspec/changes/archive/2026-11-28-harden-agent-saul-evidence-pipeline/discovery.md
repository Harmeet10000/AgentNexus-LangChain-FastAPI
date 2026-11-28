# Event discovery for Saul evidence hardening

## Actors

- The authenticated document owner submits a document and reads its status.
- The ingestion worker processes the queued document. The terminal handler notifies authorized clients.
- The Saul orchestrator and delegated roles work within one server-derived run scope.
- A human reviewer resumes a paused thread. Live tenant membership determines their authority.

## Commands and events

| Command | Event or outcome | Stable identity | Producer |
|---|---|---|---|
| Complete or fail queued ingestion | Document ingestion reached a terminal state | Outbox event ID derived from tenant, document, version, status, attempt, and task ID | Ingestion worker or terminal failure handler |
| Pause Saul for human input | Saul run paused for review | Thread ID. The existing WebSocket frame has no independent durable event ID | Saul graph projection |
| Resume a paused run | Revalidate the thread, tenant, and current reviewer before continuing | Thread ID and persisted checkpoint | Saul session service |

The terminal event carries status and non-content processing context. The
existing review frame carries its interrupt type and payload. The resume
command retains its compatibility fields. Its reviewer role cannot grant
authority.

## Policies and read models

- A committed terminal transition emits an outbox event. Repeated delivery of
  the same attempt uses the same event ID. The authorized document status
  response remains the durable source of truth.
- A suspended run can wait for human input. Every resume revalidates scope
  and reviewer authority against live membership before evidence is read.
- Document status exposes fidelity warnings before analysis. Evidence reads
  derive their scope from tenant, document, version, and contract identity.
- Keep real-client data and deletion rollout on hold pending the recorded
  legal/security decision. Use synthetic and approved evaluation fixtures.

## Open decisions

L1 provider review, the staged migration and rollback evidence, and the
recovery and retention lifecycle remain open in the task ledger.
