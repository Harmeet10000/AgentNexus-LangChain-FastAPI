# SESSION HANDOFF — 2026-11-29

This file now contains only work that still requires another session, an owner,
or an external environment. Historical implementation detail lives in Git,
OpenSpec archives, runbooks, and evaluation reports instead of being repeated
here.

## Completed and authoritative elsewhere

- `harden-agent-saul-evidence-pipeline` is complete at **86/86**, synced to the
  main specifications, and archived at
  `openspec/changes/archive/2026-11-28-harden-agent-saul-evidence-pipeline/`.
- Contextual preambles remain **default off** after the measured judgment-class
  regression. Section hydration remains **default on** for the MVP behind its
  reversible flag. The reports and durable backlog notes are under `evals/` and
  `tests/performance/todo.md`.
- Phase 2 migration, Phase 3 ingestion, recoverable deletion, cancellation,
  bounded SSE overflow, flag rollback, legacy checkpoint hydration, managed
  crawler, billing reconciliation, and retrieval-feedback backend acceptance
  have recorded evidence in their OpenSpec artifacts and runbooks.
- The development upload limit of **50 MiB** is an explicit owner decision. It
  is not an accidental configuration value.
- Repository-wide OpenSpec validation passed after the hardening archive.

## Active OpenSpec changes

### AG-UI console — 69/75

Authoritative ledger:
`openspec/changes/ag-ui-copilotkit-console/tasks.md`.

Remaining:

1. **2.9 full repository gate.** Ruff format and `ty` pass. Ruff reports 12
   diagnostics in pre-existing dirty test files, and pytest collection stops on
   duplicate `test_metrics.py` module names plus a stale `InterruptOpened`
   fixture. The current owner instruction forbids modifying tests, so this gate
   cannot be closed without a later explicit test-edit approval.
2. **6.9, 6.11, 6.16, 6.17 and 7.4 browser acceptance.** The current Computer
   Use inventory exposes no apps or browsers. These tasks require a real browser
   for reconnect/error handling, keyboard and assistive-technology behavior,
   responsive-state preservation, the complete walkthrough, and runtime CSP
   inspection.

Task 7.3 is complete: a verified temporary Caddy 2.11.9 served a 312-second
HTTPS SSE stream beyond the old 300-second boundary, with incremental frames,
trusted proxy reconstruction, and spoofed-forwarded-header rejection.

### Retrieval-feedback console — 15/17

Authoritative ledger:
`openspec/changes/add-retrieval-feedback-console/tasks.md`.

Remaining tasks **5.3** and **6.3** require the unavailable browser surface.
They cover keyboard/assistive states, tenant-memory clearing, uncertain capture
retry, queue paging/filtering, promotion/rejection, reviewer conflicts, tenant
switching, and flag-off UI behavior. Backend, PostgreSQL, API, evaluation, and
feature-flag acceptance are complete.

Neither active change may be archived until its remaining acceptance tasks are
genuinely observed.

## External or owner-only gates

These are not safe autonomous code tasks:

- **Resend delivery:** verify a sending domain in owner-controlled DNS and use
  the approved from-address. Test mode cannot prove delivery to arbitrary
  recipients. The durable backlog entry is in `tests/performance/todo.md` and
  prior runtime evidence is in `docs/server-smoke-2026-11-15.md`.
- **Razorpay hosted checkout:** a person must complete the existing Test Mode
  OTP/human-verification step. Automation must not bypass it. A durable staging
  webhook hostname remains an operator/deployment responsibility.
- **Legal SME adjudication:** the answer corpus remains candidate data until a
  qualified SME adjudicates the judgment-dependent labels. The public status is
  documented in `README.md` and the retrieval-evaluation specification.
- **Real-client data and deletion rollout:** remain closed until explicit
  legal/security approval. Synthetic lifecycle acceptance is complete; this is
  a governance gate, not missing deletion code.

## Resume conditions

Resume work only when at least one of these conditions changes:

1. A browser/app surface becomes available.
2. The owner explicitly permits repairing the pre-existing test files.
3. A verified Resend domain/from-address is supplied through the normal secret
   and deployment path.
4. A human completes the existing Razorpay Test Mode verification.
5. A qualified legal SME is available for adjudication.

Until then there is no safe autonomous task left in this handoff. Do not mark
the browser, full-suite, provider, or SME gates complete from source inspection
alone.

> **For the chosen ones:** A handoff should preserve unresolved authority
> boundaries, not replay the chronology of old sessions. Code completion,
> runtime acceptance, operator rollout, and human/legal approval are separate
> state machines; collapsing them into one “done” flag is how mature systems
> acquire fictional evidence.
