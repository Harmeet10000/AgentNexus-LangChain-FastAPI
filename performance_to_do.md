# Agent Saul performance and production-readiness TODO

Assessment date: 2026-12-04

## Current score

### Overall: 7.2/10

This is a strong architectural foundation with meaningful live-path evidence, but it is not yet a 10/10 product because the terminal success contract has not been proven end to end. The workflow has reached the final stages, but no live run has yet demonstrated all of the following in one successful execution:

```text
validated grounding
  -> final report created
  -> report persisted to memory
  -> done event emitted
  -> later turn recalls the persisted memory
```

The distinction matters: reaching a node is workflow coverage; producing a durable, user-visible success is outcome proof.

## Score breakdown

| Area | Score | Why it received this score | What a 10/10 requires |
| --- | ---: | --- | --- |
| Architecture and layering | 8.5/10 | Gateway, Q&A, orchestration, specialists, grounding, human review, persistence, and transport have clear seams. The graph is checkpointed and scoped. | Prove the seams under restart, worker migration, provider failure, and fresh-database bootstrap. |
| Interrupt and resume workflow | 8/10 | Clarification, plan approval, human review, and resume were exercised in the live WebSocket flow. | Add repeatable tests for reconnect, duplicate resume, stale interrupt, worker restart, and client disconnect at every interrupt. |
| Retrieval and deep research | 8/10 | Retrieval, ingestion, evidence handles, deep research, risk, and compliance were all reached in a live run. | Measure quality, latency, cost, partial coverage, and failure recovery with deterministic evaluation fixtures. |
| Grounding and safety | 8/10 | The system fails closed instead of inventing a final report. The evidence-handle/source-label contract mismatch was identified and corrected. | Add explicit contract coverage for valid handles, descriptive labels, forged handles, cross-thread handles, stale checkpoints, and quote mismatches. |
| Memory | 6.5/10 | Conversation-scoped recall now uses Upstash Redis correctly and an empty-session recall completed without the previous filesystem or schema errors. | Prove successful report write, read-after-write, tenant isolation, idempotency, retry behavior, and second-turn recall after process restart. |
| Provider resilience | 6/10 | Gemini 503 failures are now classified as retryable provider outages instead of opaque internal errors. | Add bounded retries, provider-aware timeouts, circuit breaking, resumable node failure handling, and a deterministic provider-failure acceptance test. |
| Terminal correctness | 6/10 | The system correctly refuses to emit `done` without a validated final report. However, no successful `done` event has been observed yet. | Prove exactly-once terminal projection: final report, persistence fact, `done` event, transcript status, and reconnect behavior all agree. |
| Deployment and migration readiness | 6.5/10 | Development Postgres, Redis, Cognee, Graphiti, Neo4j, and the LangGraph checkpointer start successfully. Migration `0040` was applied to the development database. | Bootstrap a clean database from zero, define Cognee migration ownership explicitly, test rollback/upgrade paths, and verify deployment startup without manually repaired state. |
| Observability | 7.5/10 | Node starts, memory status, risk/compliance status, grounding decisions, finalization blocks, and provider errors are visible. | Add metrics, traces, run-level correlation, latency/cost budgets, alert thresholds, and dashboards for success versus blocked versus provider-failed runs. |
| Product acceptance confidence | 5.5/10 | The chain has deep live-path coverage, but the decisive successful terminal run remains blocked by Gemini availability and has not proven memory persistence. | Make the acceptance deterministic locally, then run a provider-available live smoke test that proves the full terminal contract. |

## What is already working well

1. The workflow is not a superficial happy-path mock. A live run reached gateway, Q&A, clarification, planning, ingestion, normalization, segmentation, entity extraction, relationship mapping, risk analysis, compliance, grounding, human review, resume, finalization, and the memory node.

2. Human-in-the-loop boundaries are real. The application pauses, persists state, re-resolves authorization on resume, and does not treat an interrupt as an ordinary model message.

3. The grounding gate is conservative. When the evidence contract was not satisfied, the system blocked finalization rather than emitting a confident but unsupported report.

4. Conversation memory is now connected to the intended infrastructure. Recall uses Upstash Redis over TLS and is scoped to the current conversation instead of accidentally falling through to a non-existent local cache path.

5. The application has a meaningful checkpoint boundary. A provider exception does not silently become a successful graph completion, and the terminal error can be distinguished from a legitimate `done` event.

## Priority 0: required to reach a genuine 10/10

### 1. Prove the complete terminal success contract

Current state: incomplete. The first deep run reached `persist_memory`, but finalization was blocked by the evidence-contract defect. The next run stopped earlier because Gemini returned repeated 503 errors.

Why this matters:

- A graph reaching `finalization` is not proof that a `FinalReport` exists.
- A `persist_memory` node starting is not proof that memory was written; the current run explicitly logged that persistence was skipped when no final report existed.
- A WebSocket closing cleanly is not proof that the client received the durable terminal event.

Required work:

- Run one provider-available live acceptance with the exact workflow below.
- Capture the final checkpoint state, transcript rows, memory write result, and wire frames using the same correlation ID.
- Verify that the `done` event is emitted only after finalization and memory persistence have succeeded.
- Verify that reconnecting after the `done` event returns the same terminal result rather than replaying an active run.

Acceptance criteria:

```text
first_done == true
final_report != null
finalization_provenance != null
persist_memory outcome == success
memory write result == success
terminal transcript status == completed
wire terminal event == done
second turn memory_prefetch_status in {available, empty}
```

### 2. Prove memory write, read-after-write, and idempotency

Current state: recall is verified; write is not.

Why this matters:

Memory has two independent failure surfaces:

1. The read path can be healthy while writes are skipped or failing.
2. A write can succeed while the next turn cannot retrieve the item because partition, session, tenant, or cache scope is wrong.

Required work:

- Emit a bounded success/failure telemetry event from `persist_memory`.
- Record a stable memory operation key derived from tenant, thread, report identity, and finalization identity.
- Make retries idempotent so a reconnect or worker retry cannot duplicate the same final report.
- Run a second conversational turn after successful completion and assert that the first report is recalled from the correct conversation/tenant partition.
- Restart the API between write and read to prove the result is not only held in process memory.
- Add a negative tenant-isolation check.

Acceptance criteria:

- One successful report write is observable.
- A second turn recalls the report after process restart.
- Replaying the same persistence operation does not create a duplicate logical memory entry.
- A different tenant receives zero results for the same query.

### 3. Make the end-to-end acceptance deterministic

Current state: the live test is expensive and provider-dependent; a complete run takes several minutes and Gemini availability has repeatedly interrupted it.

Why this matters:

An acceptance test that depends on an external model being healthy is useful as a smoke test but unsuitable as the only regression proof. It makes code changes look broken when the provider is degraded and makes genuine regressions difficult to isolate.

Required work:

- Add a deterministic model adapter or recorded structured-response fixture for the full graph.
- Keep the live Gemini run as a separate smoke test, clearly labelled as provider-dependent.
- Preserve realistic model outputs, including interruptions, evidence handles, descriptive citation sources, not-assessable compliance, and a verified grounding result.
- Assert every event and checkpoint invariant, not only that the process exited with code zero.
- Add a failure fixture for malformed structured output and a provider 503.

Acceptance criteria:

- The deterministic full-chain test completes quickly and repeatedly.
- It proves the `done` event, final report, memory write, and second-turn recall.
- A provider failure produces a typed retryable outcome without an opaque `INTERNAL_ERROR`.
- The live smoke test remains separate so provider availability is visible rather than hidden.

### 4. Turn provider failure into a resumable product behavior

Current state: a Gemini 503 is classified as `MODEL_PROVIDER_UNAVAILABLE`, but the run still stops at the transport boundary. The user receives a better error, but there is not yet a durable node-level retry/resume contract.

Why this matters:

The current provider error is no longer mysterious, but a production assistant should distinguish:

- retrying the same model call safely;
- retrying the graph from a checkpoint;
- asking the user to retry the entire turn;
- refusing permanently because the input or evidence is invalid.

Required work:

- Define retry policy by failure class: timeout, rate limit, 5xx, malformed output, authorization, and content rejection.
- Add exponential backoff with jitter and a hard per-node attempt budget.
- Persist the last safe checkpoint before a provider call.
- Ensure a retry cannot duplicate evidence writes, memory writes, transcript rows, or human-review interrupts.
- Expose retry-after metadata where the provider supplies it.
- Add a circuit breaker or health state so a sustained provider outage fails quickly rather than consuming the whole run budget.

Acceptance criteria:

- A simulated 503 retries within the configured budget and then emits a typed retryable result.
- A reconnect resumes from the last safe checkpoint without re-running completed side effects.
- A malformed structured response is not retried indefinitely.
- Provider-specific behavior is isolated behind a model capability/error adapter so adding another model does not require graph changes.

### 5. Establish clean-database migration ownership

Current state: the development database works after application migration `0040`, while Cognee’s independent migration chain is deliberately disabled because it conflicts with the application’s public Alembic ledger.

Why this matters:

The current fix is valid for the existing development database, but a clean deployment may not have the same Cognee tables. “Works on the repaired database” is not the same as “bootstraps from zero.”

Required work:

- Prefer a separate Cognee database or schema with an independent migration ledger.
- If shared physical Postgres is retained, document and automate the exact order of application and Cognee bootstrap operations.
- Add a clean database integration environment that starts with no Cognee tables.
- Verify startup, first memory write, first memory read, upgrade, and rollback behavior.
- Keep migration `0040` additive and idempotent.

Acceptance criteria:

- A clean database can be provisioned from repository instructions alone.
- No manual `alembic_version` edits are required.
- Cognee memory can write and read on the clean environment.
- Application migrations and Cognee migrations cannot accidentally advance each other’s ledger.

## Priority 1: required for production confidence

### 6. Make the terminal event an explicit durable invariant

Define the terminal state machine instead of relying on an implicit graph ending:

```text
RUNNING
  -> WAITING_FOR_HUMAN
  -> FINALIZING
  -> REPORT_PERSISTED
  -> COMPLETED
```

The `done` event should be emitted only on the transition to `COMPLETED`. Persist the terminal status and finalization identity before sending the event. If the socket disconnects after persistence but before delivery, reconnect should project `COMPLETED` from durable state rather than re-running the graph.

### 7. Add evidence-contract regression coverage

The fixed bug should become a permanent contract test. Cover at least:

- valid `evidence_id` with a descriptive `source` label;
- legacy citation where `source` itself is the evidence handle;
- unknown evidence ID;
- forged source-only handle;
- evidence from another run;
- evidence from another thread;
- evidence from another checkpoint;
- wrong document or contract index;
- invalid quoted span;
- graph-indexed-only policy with a non-indexed reference.

The purpose is not to make the gate permissive. It is to ensure the gate checks the authoritative identity field rather than conflating it with presentation metadata.

### 8. Separate liveness, readiness, and dependency health

The deep health endpoint has sometimes taken roughly two to three seconds and temporarily reported Postgres as degraded while the API still accepted authenticated requests. That makes the operational meaning ambiguous.

Required work:

- Keep `/live` lightweight and process-only.
- Use `/ready` for dependencies required to accept new runs.
- Keep `/health` diagnostic and include per-dependency failure categories, latency, timeout, and last-success timestamp.
- Define whether Cognee is required for startup or allowed to degrade because memory is fail-open.
- Set alert thresholds based on actual run budgets rather than a single boolean.

### 9. Add run-level metrics and a performance budget

Track, at minimum:

- time from session creation to first event;
- time spent waiting at each interrupt;
- latency and retry count per model call;
- retrieval latency and evidence count;
- deep-research fanout and read count;
- grounding pass/reject/not-assessable counts;
- memory read/write success and failure counts;
- final `done`, typed failure, provider failure, and cancellation rates;
- token usage and estimated cost by stage.

Set explicit budgets for a normal run. A workflow that takes eight minutes because the provider retries silently is operationally different from a workflow that takes eight minutes because the graph is doing useful research.

### 10. Test restart and disconnect behavior at every boundary

Exercise process termination and client disconnect during:

- Q&A;
- planner approval;
- ingestion;
- specialist analysis;
- grounding;
- human review;
- finalization;
- memory persistence.

For each point, verify that:

- the thread lease is released or expires safely;
- no duplicate side effect is created;
- the checkpoint is readable by a successor process;
- the client sees a resumable or terminal state;
- authorization is re-resolved on resume.

### 11. Keep the model abstraction capability-driven

The previous prefilling failure demonstrated why model behavior must not be inferred from a model name alone. Maintain an explicit capability matrix for:

- prefilling support;
- structured output support;
- tool calling;
- streaming;
- temperature/top-k/top-p behavior;
- maximum context and output limits;
- retryable error vocabulary.

At model construction time, validate requested features against capabilities and either adapt or fail with a named configuration error. Adding a new model should require a provider adapter/configuration entry, not edits across graph nodes.

## Priority 2: operational polish

### 12. Add a failure-injection and chaos acceptance suite

Inject Redis timeout, Postgres timeout, Cognee unavailable, Graphiti unavailable, provider 503, malformed model output, stale checkpoint, duplicate resume, and lost lease. The expected result for each failure should be documented as one of:

- retryable typed error;
- human-review escalation;
- fail-closed terminal failure;
- safe degradation, such as memory prefetch being empty.

### 13. Document the operator runbook

The runbook should explain how to diagnose:

- no `done` event;
- `GROUNDING_NOT_VERIFIED`;
- `MODEL_PROVIDER_UNAVAILABLE`;
- memory prefetch degraded;
- memory persistence skipped;
- stale or incompatible checkpoints;
- Postgres/Redis health degradation;
- migration mismatch.

Every runbook entry should include the log event to search for, the durable state to inspect, the safe retry action, and the condition that requires human intervention.

### 14. Add production load and cost tests

Measure concurrent runs with realistic document sizes. Pay particular attention to:

- memory per crawler/agent worker;
- concurrent Gemini calls;
- Postgres checkpointer pool limits;
- Redis connection limits;
- evidence registry/checkpoint size;
- human-review backlog;
- cost per completed run and per failed run.

Do not raise concurrency based only on coroutine counts. Each specialist and provider retry can multiply external calls and memory pressure.

### 15. Define versioned compatibility rules for checkpoints

When `LegalAgentState`, evidence references, prompts, or model output schemas change, document:

- which checkpoints remain resumable;
- which checkpoints must be refused;
- whether a migration exists;
- how long old checkpoints remain supported;
- how a user recovers from an incompatible checkpoint.

This prevents a future module from silently crashing when it encounters a checkpoint written by an older graph version.

## Definition of 10/10

The system earns 10/10 only when all of these are true:

- [ ] A deterministic full-chain acceptance completes repeatedly.
- [ ] A provider-available live smoke test emits the final `done` event.
- [ ] The final report exists with finalization provenance.
- [ ] The final report is persisted exactly once.
- [ ] A second turn recalls the persisted report after process restart.
- [ ] Tenant and thread isolation are proven for memory and evidence.
- [ ] Provider 503s produce bounded, retryable, model-agnostic behavior.
- [ ] A reconnect resumes from a safe checkpoint without duplicating side effects.
- [ ] A clean Postgres environment bootstraps all required application and Cognee state.
- [ ] Migration ownership is explicit and independently verifiable.
- [ ] Grounding contract tests cover both descriptive source labels and authoritative handles.
- [ ] Terminal status is durable before the terminal event is sent.
- [ ] `/live`, `/ready`, and `/health` have distinct operational meanings.
- [ ] Run-level metrics and alerts exist for completion, failure, latency, cost, and memory.
- [ ] Failure injection covers provider, database, cache, checkpoint, lease, and transport failures.
- [ ] The operator runbook can diagnose every typed failure without reading application code.
- [ ] Load tests demonstrate acceptable latency, memory, connection usage, and cost.

## Recommended execution order

1. Prove final report → memory write → `done` → second-turn recall with a provider-available live run.
2. Build the deterministic acceptance harness so the terminal contract is no longer dependent on Gemini availability.
3. Add provider retry/resume semantics and failure injection.
4. Prove clean-database bootstrap and settle Cognee migration ownership.
5. Add terminal durability, metrics, health semantics, restart tests, load tests, and the operator runbook.

If steps 1–4 are complete, the setup should move from approximately 7.2/10 to approximately 9/10. The final point comes from operational proof: repeatability, observability, recovery, and documented ownership rather than adding more graph nodes.

## Final engineering judgment

The current setup is ahead of a typical prototype because its hard boundaries are real: authorization, checkpointing, evidence scope, human review, and fail-closed grounding are implemented rather than merely described. It is below a 10/10 production system because the most important business promise—“a complete approved analysis becomes a durable result and the client receives `done`”—has not yet been demonstrated under a provider-available run.

The next improvement should therefore be outcome proof and deterministic repeatability, not another specialist module.

