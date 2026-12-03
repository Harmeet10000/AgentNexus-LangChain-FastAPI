# Change: Harden Agent Saul review resilience acceptance

**Class:** S

## Why

The active `expand-console-api-coverage` change already defines the six requested failure cases and their safe UI outcomes. This follow-up captures only any remaining browser acceptance evidence after the active review lanes finish, so it does not duplicate or weaken those requirements.

## What Changes

- Add a narrow follow-up acceptance task for edge timing and position cases that the existing browser run did not exercise.
- Record which of the six cases are already specified, which need frontend-only browser evidence, and which depend on server projections that do not exist.
- Do not change application behavior or API contracts in this follow-up.

## Capabilities

No new or modified capability. The active `expand-console-api-coverage` change already specifies the relevant user-visible behavior. This follow-up is acceptance planning only; `skip_specs: true` is intentional.

## Impact

- **Code**: None in this change; future acceptance evidence concerns `apps/console/src/features/agent-saul/`.
- **APIs**: Existing owner-authorized evidence, current-interrupt, transcript, and report reads only.
- **Dependencies**: None.
- **Async flows**: No changes; browser acceptance observes existing AG-UI and read operations.
