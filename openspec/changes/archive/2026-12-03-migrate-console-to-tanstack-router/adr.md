# ADRs: migrate-console-to-tanstack-router

## ADR-001: Use generated file-based routes as the console route source of truth

- **Status:** proposed
- **Date:** 2026-12-02
- **Supersedes:** none

### Context

The console has multiple nested workspace destinations and account handoffs, but currently maintains routing behavior through a custom parser, a document-wide click listener, a `popstate` subscription, and a central route switch. The local production React template already uses TanStack Router file routes, a generated route tree, typed router registration, and the Vite generator plugin. The console's security, URL, and same-origin deployment contracts require route behavior to remain explicit and independently reviewable.

### Decision

Use TanStack Router's file-based route source and generated typed route tree for the console. Route files own path/search validation, layout and guard composition, and route-level fallbacks. Feature packages continue to own feature pages and workflows. The generated tree is build output and is never maintained by hand.

### Alternatives

- Keep the custom parser and add more route branches: rejected because path contracts and layout/guard relationships remain implicit and hand-maintained.
- Create a code-based TanStack route tree: rejected because the repository's local template and the console's route ownership benefit from file-level discovery and generation.
- Introduce another router or a custom route manifest: rejected because it duplicates the typed route-tree and generator responsibilities without solving a separate integration need.

### Consequences

- Route filenames and generated output become architectural inputs; changes must be checked for generated-tree consistency and type correctness.
- A compatible Router/plugin dependency pair is added to the pinned frontend toolchain.
- The server mount and FastAPI authorization remain unchanged, and UI guards do not grant server authority.
- Future additions should remain feature-owned, typed route modules rather than growing a second route registry.

## ADR Review Verdict

- [x] Every durable decision in design.md is captured here, or no durable decision exists
- [x] Every superseded decision names its prior change and ADR id
- [x] No repository-level ADR file was created
