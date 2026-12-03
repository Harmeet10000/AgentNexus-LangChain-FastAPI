# Tasks: migrate-console-to-tanstack-router

## 1. Baseline and router foundation

- [x] 1.1 Before changing shared route/navigation sources, review `expand-console-api-coverage`'s final route inventory and accepted browser record, then reconcile feature behavior with `console-api-workspace` and `agent-console-frontend`. Archive status is not a gate. Keep router-specific invariants here; do not copy feature workflow requirements or modify baseline-owned files during its active browser lane.
      Implements: design D7 · Requirement: CRN-01
      verify: reviewed baseline artifacts identify the exact route/auth/capability behaviors that this change consumes; no overlapping behavior is left with conflicting ownership.
- [x] 1.2 Add compatible TanStack Router and Vite route generation dependencies, create the typed router instance/context and generated route-tree integration, preserve the `/console/` Vite base, and make the normal check/build fail or report a diff when generated route output is stale. Never hand-edit the generated route tree.
      Implements: ADR-001; Requirement: CRN-01
      verify: `cd apps/console && bun check --threads 4 && bun run build` — generated route types resolve and the production bundle builds
- [x] 1.3 Keep one shared session coordinator, implement the pathless workspace guard and validated `return_to` handoff, and preserve callback/token URL scrubbing and designated one-time account inputs. Disable implicit protected-data preloads; route intent preloading may load code only. Invalidate navigation context on identity epoch changes and ensure stale in-flight loaders cannot commit.
      Implements: CRN-03 (S1-S2); CRN-04 (S1-S3)
      verify: `cd apps/console && bun check --threads 4` — route context, params, and search contracts type-check without adding a second identity owner

## 2. Route ownership and navigation

- [x] 2.1 Create thin file routes for every route-map entry, including all feature detail routes, account/OAuth handoffs, `/auth` legacy fallback, and unknown-route behavior; keep page workflows in their feature-owned modules. Preserve the legacy URL in place without an implicit redirect/history replacement, and test exact route-map parity against the accepted console baseline.
      Implements: CRN-01 (S1-S2)
      verify: `cd apps/console && bun run build` — route generation succeeds and each mapped destination is included in the production app
- [x] 2.2 Migrate internal navigation to typed route links and route-aware history/focus behavior; preserve native external, modified-click, download, and same-origin semantics; apply workspace and retrieval-feedback capability gates. Define new-navigation top scroll and back/forward saved-scroll behavior. On mobile Sheet navigation, focus route content after closing; on dismissal without navigation, preserve Radix focus return to its trigger.
      Implements: CRN-02 (S1-S3); CRN-05 (S1-S2)
      verify: `cd apps/console && bun check --threads 4 && bun run lint && bun fmt --check` — navigation and capability changes pass the documented static frontend checks
- [x] 2.3 Add root and route-level pending, error, and not-found boundaries and lazy-load eligible feature pages without moving or duplicating Agent Saul run ownership.
      Implements: ADR-001; CRN-06 (S1-S2); CRN-01
      verify: `cd apps/console && bun run build` — route chunks build under same-origin asset paths and the Agent Saul route mounts the existing run owner

## 3. Acceptance and validation

- [x] 3.1 Run the console's existing static checks and production build; do not add or rewrite tests as part of this migration plan.
      Implements: CRN-01 through CRN-06
      verify: `cd apps/console && bun check --threads 4 && bun run lint && bun fmt --check && bun run build` — all commands exit zero
- [x] 3.2 Verify the built app through the production same-origin `/console/` mount with a browser acceptance record covering every route-map path, malformed and unknown paths, direct detail reloads, anonymous return targets, OAuth/email-token handoffs and URL scrubbing, workspace and feedback-only capabilities, back/forward history, focus, CSP/assets, and Agent Saul run/identity transitions.
      Implements: CRN-01.S1-S2, CRN-02.S1-S3, CRN-03.S1-S4, CRN-04.S1-S3, CRN-05.S1-S3, CRN-06.S1-S2
      verify: `cd apps/console && bun run build` — then load the built bundle through the production FastAPI mount and record each browser acceptance outcome with no CSP or route-load failures
- [x] 3.3 Strictly validate the finalized route delta and artifact set before archive.
      Implements: CRN-01 through CRN-06
      verify: `openspec validate migrate-console-to-tanstack-router --type change --strict` — all artifacts and route scenarios validate with exit 0

## Task Dependency Graph

- **Wave 1:** 1.1
- **Wave 2:** 1.2
- **Wave 3:** 1.3
- **Wave 4:** 2.1
- **Wave 5:** 2.2
- **Wave 6:** 2.3
- **Wave 7:** 3.1
- **Wave 8:** 3.2
- **Wave 9:** 3.3
