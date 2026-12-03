# Architectural decisions for the console

## ADR-001 Authoritative state and typed outcomes

- **Status** proposed
- **Date** 2026-12-01

### Context

The browser coordinates multiple cancelable workflows. A response can arrive after a request is superseded or after the active identity changes.

### Decision

Feature adapters decode backend contracts and return typed outcomes. Workflow state is modeled with discriminated variants and exhaustive transitions. Observations are admitted by identity epoch, resource, and attempt. Effect TS owns scoped cancellation and scheduling when workflows require coordinated lifetimes. The existing AG-UI client owns its transport.

### Alternatives

Independent flags are easy to add but allow contradictory state. Applying Effect TS to all view code would introduce a runtime dependency where a pure transition already expresses the invariant.

### Consequences

All async completion paths need a scope and a known owner. Backend reads remain the authority for ambiguous or stale mutation results. A browser protocol or caller distinction belongs in the API inventory.

## ADR Review Verdict

- [x] The durable decision in design is captured here.
- [x] No superseded decision or repository-level ADR applies.

## ADR-002 Effect v4.1.7 adoption

- **Status** accepted for this change
- **Date** 2026-12-02

### Decision

Retain the already-pinned `effect@4.1.7` and add no Effect integration package.
The zero-byte declarations were in the local install tree, not the healthy
published artifact. The frozen install did not replace that unchanged tree, so
the exact SRI-verified npm tarball was overlaid into ignored `node_modules`.
Use native Effect Schema and Result at migrated response boundaries to decode
unknown data; map decoder failure to the existing typed `protocol` outcome
(or `ambiguous` for a mutation). `Outcome` remains the only UI boundary result.
Use core `Effect` and
`Scope` only for coordinated asynchronous lifetimes, and `Clock`/`Schedule`
when a workflow needs bounded injectable timing. Keep plain TypeScript unions
for workflow state, `fetchConsole` as the cookie/tenant HTTP security boundary,
and `@ag-ui/client` as the only run/resume transport owner. The full
package-by-package disposition is in [effect-v4-package-audit.md](effect-v4-package-audit.md).

### Consequences

Compiler-visible state, runtime payload validation, and temporal request
correctness are separate guarantees. Types do not validate network bytes;
schema decoding does not order responses or grant authority; cancellation and
request correlation do not prove server authorization. The backend remains
authoritative for identity, tenant membership, and permissions.
