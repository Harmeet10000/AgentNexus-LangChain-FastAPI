# Shared package admission and ownership

`packages/` is for independently owned, reusable capabilities. A new package
must have one authoritative source of truth, at least two real consumers or a
clear need to publish it independently, and a named owner for its versioning,
compatibility policy, and verification. Package checks belong with the package
and must cover the compatibility promises it makes to consumers.

Packages must not import an application's composition root. They may expose
interfaces and reusable implementations; each application wires those pieces
at its own boundary. This keeps package dependency direction stable and lets
consumers evolve without importing another application's startup graph.

## Deferred: `packages/contracts`

Do not create `packages/contracts` yet. The console currently maintains
handwritten REST types. Defer the package until generated types from the
backend-authoritative OpenAPI document replace those console types and the docs
site consumes the same generated artifact. That shared generated artifact must
be the single source of truth before contracts are admitted here.
