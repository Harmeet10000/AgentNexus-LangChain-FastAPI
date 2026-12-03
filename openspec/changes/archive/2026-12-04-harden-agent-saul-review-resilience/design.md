# Design: Harden Agent Saul review resilience acceptance

## Context

See [proposal.md](proposal.md). The active `expand-console-api-coverage` spec already defines the six outcomes. Current implementation also re-reads citation evidence on open through the owner-authorized evidence route, clears the excerpt on read failure, aborts stale reads when identity/session/scope changes, and restores page position when the drawer closes. This change adds only evidence for cases that remain unobserved after the active browser lane.

## Goals / Non-Goals

**Goals:**
- Carry the six-case disposition and identify only evidence gaps not covered by the active acceptance tasks.
- Preserve the existing browser lane's scope and avoid repeating its broad journeys.

**Non-Goals:**
- Change frontend behavior, backend projections, endpoint contracts, or the active change's tasks 3.4/3.5.
- Infer a reason for an unavailable citation, per-page OCR coverage, or report finalization from data that does not expose it.

## Decisions

### D1: Reuse the active change's requirements and observations
**Choose:** reference `expand-console-api-coverage` requirements and tasks over new capability claims. **Why:** the six user-visible outcomes already have acceptance scenarios there; new claims would duplicate them. A future browser pass should cover only what the active task's evidence record leaves unobserved.

## Six-case disposition

| Edge case | Existing coverage | Future frontend-only gap | Backend-dependent fact |
|---|---|---|---|
| P0 — Citation source or authorization changes after display | `agent-console-frontend`: “A citation or coverage fact is unavailable”; “A grounded finding has an authorized cited excerpt”. The evidence drawer performs a fresh owner-authorized read per open and suppresses excerpts on failure. | Unique conditional gap: only if the active evidence does not show a citation displayed, its source/authority changing, and a subsequent reopen. Verify no stale excerpt and no invented cause. | Exact replacement/deletion/revocation reason and provenance are not promised by the read contract; do not label the cause. |
| P0 — Disconnect at a decision boundary | `agent-console-frontend`: “A connection loss is reconciled before recovery is offered”; task 3.4 explicitly covers disconnect reconciliation and no replay. | Already covered by expand task 3.4; do not repeat it here. Add evidence only if that task's record lacks the decision-boundary timing, without replaying the write. | Whether a decision was durably committed is authoritative only through the existing server outcome/current read, not local submission state. |
| P0 — Findings reviewed vs report finalized/failed/unavailable | `agent-console-frontend`: “Report and transcript are available with both facts verified”; “Report read or either fact is unavailable”. Task 3.4 explicitly requires these independent facts. | Already covered by expand task 3.4; reuse its evidence and do not schedule a second report journey. | Legacy review/finalization provenance may remain unavailable; no inference from terminal status, transcript, or summary. |
| P1 — Decision resolved in a second tab | `agent-console-frontend`: “Restored interrupt was resolved elsewhere”; task 3.4 covers stale/resolved interrupts. | Unique conditional gap: only if the active record does not demonstrate a different tab resolving the interrupt while the original tab is stale. Never resubmit the stale answer. | Current open interrupt IDs/context come from the authorized session read; the browser cannot decide resolution from another tab's local state. |
| P1 — Mixed searchable/scanned pages and truthful OCR/coverage | `agent-console-frontend`: “A citation or coverage fact is unavailable”; report coverage presents only server-returned statuses. | No acceptance task: current projections cannot demonstrate per-page searchable/scanned coverage, and the existing unavailable-state scenario is sufficient. | Per-page OCR/searchability and granular coverage provenance are absent; requires a future backend contract decision outside this change. |
| P1 — Long stream/mobile reading position, jump, evidence focus | `agent-console-frontend`: “Evidence drawer changes while the reader is above the live edge”; expand tasks 3.4 and 3.5 explicitly cover this behavior at narrow/wide layouts. | Already covered by expand tasks 3.4 and 3.5; reuse their evidence and do not add another visual/focus pass. | No new backend fact required. |

## Risks / Trade-offs

- [The approved browser fixture may not support source revocation or a second-tab resolution] → Record the missing fixture capability as a limit; do not substitute live records or claim an unobserved result.
- [Re-running active acceptance could interfere with in-progress lanes] → Start only after task 3.4's current browser run is complete and reuse its evidence when sufficient.

## Migration Plan

Not applicable; planning and acceptance-only follow-up.

## Blast Radius

| Symbol/module | Callers | Dependents |
|---|---|---|
| No source symbols changed | None | None |

## Async Semantics

No async flow changes. Any browser observations use the existing `agent.observeAgent` operation and owner-authorized reads; no new delivery semantics or channel is introduced.
