# Change: Migrate Console Routes to TanStack Router

**Class:** L

## Why

The console has grown beyond the hand-written pathname parser and global history listener that currently compose its screens. Migrating route matching, URL state, and navigation to typed routes will make direct links, nested layouts, and route-level boundaries explicit while keeping the existing same-origin authorization model and URL behavior intact.

## What Changes

- Replace the console's custom path parsing, navigation interception, and route switch with TanStack Router file-based routes and generated route-tree typing.
- Establish a root router context and feature-owned route modules that compose existing feature pages through workspace layouts and pathless authorization groups.
- Preserve every current `/console` route, supported resource detail URL, account/auth handoff, capability gate, direct load, redirect return target, and browser history behavior.
- Preserve cookie-only FastAPI authority, URL secret scrubbing, CSP-compatible same-origin serving, accessibility focus behavior, and Agent Saul's existing `RunProvider` and identity-epoch ownership.
- Keep route-system invariants separate from the feature behavior specified by `expand-console-api-coverage`. Start overlapping route integration after its console route contract and browser acceptance are reviewed and reconciled; archive status is not an additional prerequisite.

## Capabilities

### New Capabilities

- `console-route-navigation` — Typed console routes preserve supported navigation and handoff behavior while assigning route composition to the appropriate feature and layout boundaries.

### Modified Capabilities

None. This follow-up specifies the route-system contract independently and leaves the active baseline's capability deltas unchanged.

## Impact

- **Code**: `apps/console/src/main.tsx`, current `routes/Workspace.tsx` and `routes/navigation.ts`, `layouts/workspace/`, feature-owned pages and auth/session APIs, Vite configuration, and console package/build configuration.
- **APIs**: No backend endpoint or response contract changes. The existing FastAPI `/console` static mount and auth callback behavior remain authoritative.
- **Dependencies**: Add the TanStack Router React runtime and Vite file-route generation plugin/configuration after confirming version compatibility with the repository's pinned Vite and React stack.
- **Async flows**: None introduced or changed. Existing identity/session and Agent Saul run lifecycles retain their current owners and semantics.
