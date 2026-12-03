# Tasks: Harden Agent Saul review resilience acceptance

## 1. Deferred browser evidence

- [ ] 1.1 After `expand-console-api-coverage` tasks 3.4 and 3.5 finish, audit their acceptance records against the six-case disposition in `design.md`. Reuse all covered evidence. In the already approved lane, observe only an uncovered citation reopen after source/authorization change or a stale first tab after a different tab resolves its interrupt; never replay a write or infer an unavailable cause. Implements: `expand-console-api-coverage` / `agent-console-frontend` scenarios “A citation or coverage fact is unavailable” and “Restored interrupt was resolved elsewhere”; Channel: `agent` · Operation: `observeAgent`.
      verify: acceptance record cites the authoritative read and visible state for each genuinely uncovered assertion, or records why fixture support is absent; no repeat of task 3.4/3.5 journeys, live user data, tests, or model calls.

## 2. Acceptance Gate

- [x] 2.1 Validate the follow-up change strictly
      verify: `openspec validate harden-agent-saul-review-resilience --type change --strict` — all artifacts pass, exit 0.

## Task Dependency Graph

- **Wave 1:** 1.1
- **Wave 2:** 2.1
