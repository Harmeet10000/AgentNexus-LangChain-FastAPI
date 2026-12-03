# Design: migrate-console-to-tanstack-router

## Context

See proposal.md for motivation and `specs/console-route-navigation/spec.md` for the user-visible contract. Today `main.tsx` starts the console directly in `Workspace`; `routes/navigation.ts` parses the pathname, intercepts clicks and `popstate`, and owns URL cleanup helpers; `routes/Workspace.tsx` owns session resolution and composes the current feature pages. Vite builds to the `/console/` base. FastAPI serves the optional SPA under a restrictive same-origin CSP and owns `/console` canonicalization and OAuth redirects.

The local production template already uses file routes, a generated route tree, a typed router registration, and a Vite plugin (`src/routes`, `src/routeTree.gen.ts`, `src/router.tsx`, `vite.config.ts`). Its application auth and request behavior are examples of organization only; its bearer-token, local-storage, Axios refresh, and client-authority choices are not compatible with this console.

TanStack's current React documentation recommends file-based route generation for file-owned routes, generated route-tree typing, pathless layouts for shared route behavior, validation at URL boundaries, and route-level pending/error/not-found handling. References: [File-Based Routing](https://tanstack.com/router/latest/docs/framework/react/guide/file-based-routing), [Route Trees](https://tanstack.com/router/latest/docs/framework/react/guide/route-trees), [Authenticated Routes](https://tanstack.com/router/latest/docs/framework/react/guide/authenticated-routes), [Search Params](https://tanstack.com/router/latest/docs/framework/react/guide/search-params), [Code Splitting](https://tanstack.com/router/latest/docs/framework/react/guide/code-splitting). These are the framework's primary sources for this plan; where this design chooses a specific route layout or validation policy, that is a local choice for the console's current scale and security boundary.

## Goals / Non-Goals

**Goals:**

- Make route paths, path parameters, search state, layouts, and link destinations statically checked and visible in a generated route tree.
- Keep route modules thin: they define URL contract and layout/guard composition, while feature-owned pages retain feature UI and workflows.
- Make deep links, history, redirects, focus handling, route fallbacks, and independent deployment capabilities explicit.

**Non-Goals:**

- Replacing the account/session protocol, API clients, authorization rules, or Agent Saul run transport/state owner.
- Changing FastAPI static serving, OAuth redirect policy, CSP, auth cookie behavior, or API endpoints.
- Adding SSR, route-level backend data loaders, TanStack Query, a second cache, or a parallel client-side authorization model.
- Reworking feature page internals or creating a generic route registry in addition to the generated tree.

## Decisions

### D1: Use Vite file-based route generation and typed router registration

**Choose:** TanStack's Vite route plugin, generated route tree, and module augmentation of `Register` over a hand-maintained code route tree or continued pathname switch.
**Why:** The console has a manageable but expanding route set and already has a local template demonstrating this generator shape. The route tree remains generated output; route files are the source of truth. Pin compatible router/plugin versions with the existing React and Vite versions, configure the plugin before the React plugin as required by the selected plugin release, and keep the generated tree out of hand edits. Preserve `base: "/console/"` and configure the router base path for `/console` so development and production resolve the same route IDs.

### D2: Let route files own URL mapping and features own pages

**Choose:** Thin route modules that validate URL inputs and render feature pages over moving feature UI into route files or adding another central route-to-component switch.
**Why:** This follows the established `features/<feature>/pages` ownership and avoids putting business workflows in generated-route discovery code. Use explicit route folders for multi-route features and route-level exceptions, with the following target organization:

```text
src/
  main.tsx                         # providers, router, global notifications
  router.tsx                       # createRouter, basepath, typed context/register
  routeTree.gen.ts                 # generated; never edited by hand
  routes/
    __root.tsx                     # root shell, router-level error/pending/not-found
    account.tsx                    # public account and sign-in handoff
    auth/
      route.tsx                    # auth route parent/outlet
      index.tsx                    # legacy /auth account handoff alias
      callback.tsx                 # OAuth callback handoff
      error.tsx                    # OAuth error handoff
      $.tsx                        # legacy unknown-auth fallback to account
      link/
        confirm.tsx                # one-time link confirmation handoff
    verify-email.tsx               # email token handoff
    reset-password.tsx             # reset token handoff
    _workspace.tsx                 # pathless session-resolved workspace layout
    _workspace/
      index.tsx                    # overview
      administration.tsx           # administration page
      search.tsx                   # search page
      retrieval-feedback.tsx       # independently capability-gated page
      documents/
        index.tsx                  # documents page
        $documentId.tsx            # document detail
      agent-saul/
        index.tsx                  # Agent Saul page, mounts existing RunProvider
        $sessionId.tsx             # session deep link
      crawler/
        index.tsx                  # crawler page
        $crawlId.tsx               # crawler job deep link
      billing/
        index.tsx                  # billing page
        $subscriptionId.tsx        # billing detail
  features/                         # existing feature-owned pages and APIs
  layouts/workspace/                # existing workspace frame and shared shell
  lib/http/                         # existing cookie-only HTTP and outcome boundary
```

The root route owns only application-wide composition and default router boundaries. `_workspace` is pathless and owns the shared session guard and workspace shell; its URL segment is omitted. Public account and one-time auth handoff routes remain outside that guard. Each route module passes validated params and the existing identity/capability data into its feature-owned page. `RunProvider` is mounted only by the Agent Saul route and remains the sole AG-UI run state owner.

### D3: Resolve session once, guard through shared session coordination, and preserve return intent

**Choose:** A pathless workspace guard that awaits the existing session coordinator and redirects anonymous visits to `/console/account?return_to=<validated-local-path>` over checking session independently in each route loader or treating route metadata as access control.
**Why:** One shared identity/session owner prevents route changes from racing refresh-token rotation or creating divergent authenticated state. Reuse the existing cookie-only `/api/v2/auth/me` and refresh flow, abort/identity epoch semantics, event handling, and unavailable/restricted distinction. The guard may control what UI is rendered, but FastAPI continues to authorize every API operation. Validate `return_to` against the same supported local route shapes and opaque ID constraints accepted by the current backend allowlist; reject external origins, unsupported routes, search credentials, fragments, extra segments, and malformed IDs. After sign-in, confirm the live session before navigating to the validated target. Preserve the existing account handoff's `return_to` spelling. Preserve `/console/auth` and unknown `/console/auth/*` compatibility behavior by routing those paths to the account view, while only known callback and link-confirmation routes read designated handoff inputs.

The guard must not create an identity cache beside the existing session coordinator. Router context may carry the current resolved session for the active navigation, but identity change, sign-out, cross-tab notification, `pageshow` revalidation, or an authorization epoch change must invalidate that context and prevent older navigation work from committing. Do not add TanStack Query, route-loader identity caching, or feature-data preloads. Keep protected routes free of API-reading loaders; if a future route loader is introduced, it must await the shared guard before any protected read and bind its result to the current identity epoch. Configure route preloading so intent/hover can warm route code only, never execute protected reads.

### D4: Validate URL values at the route boundary, narrowly

**Choose:** Explicit param parsers and per-route `validateSearch` schemas over raw `window.location` reads or one permissive schema shared by every route.
**Why:** Detail IDs are opaque path segments with a deliberately narrow character set; account routes have a few distinct one-time query/fragment inputs. Validate the router-decoded parameter value once without applying a second URI decode, and reject path separators, dot segments, malformed or empty values, and exact per-route field violations. Reject or drop unknown sensitive fields according to the existing scrub rules while preserving non-sensitive workspace search/hash behavior where supported. Keep `token` only on reset/verification query routes and `action_token` only in the OAuth link-confirmation fragment. The OAuth callback must ignore `refresh_token` URL data. Run URL cleanup before the router starts matching/rendering, using history replacement, and retain the existing designated exceptions for one-time account forms.

### D5: Keep shell, capabilities, and navigation behavior explicit

**Choose:** A root-level router outlet plus the existing workspace frame inside `_workspace`; capability gates are route-aware and render the existing unavailable state over hiding or deleting feature routes at build time.
**Why:** Feedback-only deployments load a distinct allowed surface and handoff paths under the same `/console/` bundle. Route matching must not assume the workspace capability exists just because the SPA is mounted. Use TanStack `Link` for internal destinations, preserving ordinary anchors for external checkout/provider destinations, downloads, and links where native semantics are intentional. Keep the skip link/content focus target and move focus only after an actual route/history transition. Retain scroll-to-top behavior for route changes while allowing the router's history-aware scroll restoration where it matches existing behavior; acceptance must check detail navigation and back/forward scroll/focus behavior.

On route navigation from the mobile workspace Sheet, close the Sheet and move focus to the rendered route content target after the route transition. Radix's default focus restoration to the menu trigger remains correct for dismissal without navigation (Escape, outside click, or close button); it must not race and override the route-content focus after a navigation. Keep per-history-entry scroll restoration for back/forward where the browser/router has a saved position, and start a new route navigation at the top as the current console does. Legacy `/console/auth` and unknown `/console/auth/*` routes render the account handoff in place without canonicalizing the visible path or replacing the browser history entry; known OAuth/link routes keep their designated handoff URL semantics.

### D6: Give route boundaries one pending, error, and not-found policy

**Choose:** Root-level pending, error, and not-found presentations with route-specific overrides only for account handoffs or feature recovery over scattered suspense fallbacks in the workspace switch.
**Why:** Router-level fallback behavior keeps direct loads and lazy feature transitions predictable. Session guard pending renders the existing workspace skeleton; unavailable session state is a recoverable application state rather than a raw route error. Unexpected route failures get an error boundary with a safe retry/reload action, and unknown paths get the current unavailable page treatment. Lazy-load large feature pages at route boundaries with router-supported component splitting so shell and route metadata stay small; do not split or reinstantiate shared session coordination or `RunProvider` while a run is active.

### D7: Integrate against a reviewed console API coverage baseline

**Choose:** Require the active baseline's console route contract and browser acceptance to be reviewed before integrating overlapping routes; do not require a manual archive event. Router work may proceed earlier only in files and behavior slices that do not conflict with active browser acceptance. Never edit or duplicate the active baseline's feature workflows from this change.
**Why:** The baseline defines feature pages, auth boundaries, capability behavior, and production browser acceptance. Its verified route contract and accepted behavior are the needed inputs; archiving merely relocates those artifacts and adds no technical guarantee. Feature behavior remains owned by the baseline's `console-api-workspace` and `agent-console-frontend` requirements. This change owns route matching, typed URL validation, history/focus behavior, and route composition. Reconcile overlap against the accepted baseline before changing a shared route/navigation source, and link task-level acceptance to the exact baseline requirements rather than copying their scenarios.

### Official guidance and local conventions

TanStack's file naming, pathless route, guard, search validation, generated typing, and code-splitting advice is taken from the official docs linked above. The local template supplies a familiar folder organization and Vite plugin precedent, but its code-based feature/auth decisions are not copied. No additional Tanner Linsley-specific source is needed because the official current Router documentation directly documents the recommendations being applied.

## Risks / Trade-offs

- [The Vite plugin or route conventions may not match the installed Vite/TypeScript versions] → [Pin mutually compatible package versions and require generated-tree typing, dev build, and production build before migration acceptance.]
- [A route guard can be mistaken for an authorization boundary] → [Keep every permission decision and data operation server-authorized; guard only controls route presentation and preserves return intent.]
- [OAuth, emailed token, and query scrubbing can be broken by router normalization] → [Run startup scrubbing before router construction and verify each designated handoff and ordinary-route cleanup against the FastAPI callback and the existing contracts.]
- [Code splitting can remount a stateful run provider] → [Mount the existing provider at the Agent Saul route boundary only and verify active run/resume/cancel and identity-change lifecycle through route changes.]
- [Route paths can drift from FastAPI's static fallback and redirect allowlists] → [Keep the explicit route table in the spec and verify direct production loads for all supported paths and capability variants.]

## Migration Plan

1. Review the active `expand-console-api-coverage` route inventory, completed static checks, and accepted browser result for overlapping route behavior. Archive is not a prerequisite; do not change active feature files or shared route sources during its browser acceptance.
2. Add the compatible Router runtime and Vite generator, create typed router context and generated route tree, then migrate route modules in slices while retaining feature page ownership. Build/check must regenerate or detect drift in the generated route tree; never hand-edit generated output.
3. Move the current session coordination into one shared router-accessible owner, preserve account handoff semantics, and introduce safe redirect return-target validation.
4. Migrate internal links and feature detail navigation, then remove the custom route parser/click interception only after each mapped destination uses the router.
5. Validate with Bun static checks/lint/build and a production-mount browser acceptance matrix covering direct loads, details, auth handoffs, capabilities, browser history, focus, CSP, and run-owner lifecycle.
6. Roll back by reverting router integration and restoring the prior `main.tsx` → `Workspace` composition while retaining the unchanged FastAPI mount and feature pages. No server/API rollback is required.

## Open Questions

None. Runtime/plugin version compatibility is an implementation check resolved against the pinned frontend stack and the official plugin compatibility guidance; it does not change the selected route architecture or external behavior.

## Blast Radius

| Symbol/module | Callers | Dependents |
|---|---|---|
| `apps/console/src/main.tsx` | Browser entry from Vite's `index.html` | Existing `Workspace`, global toaster, styles, notification clearing; becomes router/provider composition root |
| `apps/console/src/routes/Workspace.tsx` | Imported by current `main.tsx` | Current session resolution, identity-change broadcast, route switch, capability gate, tenant provider, workspace frame, feature pages, Agent Saul `RunProvider`; responsibility moves to pathless route plus shared session owner |
| `apps/console/src/routes/navigation.ts` | `Workspace.tsx`, `WorkspaceFrame.tsx`, current feature links | Path parsing, history interception, URL scrub, capability detection, route hrefs; replace consumers with router APIs and a narrow capability source |
| `apps/console/src/layouts/workspace/WorkspaceFrame.tsx` | `Workspace.tsx` | Sidebar links, active route presentation, workspace content focus target; convert link destinations to typed route links while preserving shell/accessibility |
| `apps/console/src/features/account/api/session.ts` | `Workspace.tsx`, account feature | Cookie identity resolution, refresh-lock, URL scrub, identity schema; shared session coordinator and startup scrub remain its behavior owner |
| `apps/console/src/features/account/api/contracts.ts` | Account page and account tests | Account route handoff and OAuth URL validation; route modules use its contract or move only URL schema functions without duplicating them |
| Feature page modules under `apps/console/src/features/*/pages/` | Current route switch | Their own workflow state; remain owned by their feature and become route component imports |
| `apps/console/src/features/agent-saul/components/RunProvider.tsx` | Current Agent Saul route branch in `Workspace.tsx` | Agent Saul run, resume, abort, identity epoch; remains sole owner, mounted only within Agent Saul route |
| `apps/console/src/features/agent-saul/api/runClient.ts` | `RunProvider.tsx` | Same-origin AG-UI request transport and tenant header; unchanged |
| `apps/console/vite.config.ts` and `apps/console/package.json` | Console dev/build | `/console/` base, plugins, chunking, dependency set; add route generation without changing same-origin path/CSP assumptions |
| `apps/api/src/app/platform/http/console_static.py` and auth router | Production SPA and OAuth handoffs | `/console` canonical redirect, fallback/asset routing, CSP, handoff allowlists and callbacks; unchanged and used as compatibility constraints |

## Async Semantics

No async interfaces are introduced or changed. Existing session and Agent Saul request lifecycles retain their current owners, delivery behavior, ordering, expiry, and retry semantics.
