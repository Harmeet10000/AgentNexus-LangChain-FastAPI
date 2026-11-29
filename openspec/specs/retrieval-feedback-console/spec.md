# retrieval-feedback-console Specification

## Purpose

This capability gives search users and tenant reviewers a same-origin console workflow for recording and reviewing retrieval feedback under the existing capture and audit privacy boundary.

## Requirements

### Requirement: Search results expose explicit feedback capture controls

The console SHALL let an authorized user record accept, reject, and
citation-clicked signals for a served search result using a server-issued,
result-specific capture context. The context SHALL bind tenant, user, query,
served identifiers, evidence policy, and served-response identity; it SHALL be
tamper-evident and expire within 30 minutes. Capture SHALL require live
authorization and SHALL revalidate the current document allowlist. Each action
SHALL have a stable per-action idempotency key, prevent duplicate submission
while in flight, and show explicit success, retryable failure, or terminal
failure state. An uncertain retry SHALL reuse the same key. The browser SHALL
NOT supply served IDs or evidence policy. Capture SHALL not add answer or
evidence text to the request or stored feedback fact.

#### Scenario: User captures an answer signal

- **WHEN** a user selects accept or reject on a served result
- **THEN** the console submits the result context, signal kind, and the action’s
  stable idempotency key
- **AND** the server resolves the query, served identifiers, and evidence policy
  from the context under current authorization
- **AND** shows a success receipt or a clear failure state

#### Scenario: User records citation interaction

- **WHEN** a user clicks a displayed citation
- **THEN** the console records a citation-clicked signal once for that result action
- **AND** it does not transmit citation text or evidence body

#### Scenario: A served result is captured only while its context is valid

- **WHEN** a result context is altered, expired, cross-principal, or names a
  document outside the user's current allowlist
- **THEN** the server rejects capture before appending a fact
- **AND** the token alone does not authorize queue or review access

#### Scenario: Capture response is interrupted

- **WHEN** the network fails after a capture may have reached the server
- **THEN** the console offers retry with the same idempotency key
- **AND** shows the original receipt if the server already accepted the action

### Requirement: Reviewer queue is discoverable and content bounded

The console SHALL show a reviewer-only pending feedback queue with signal kind,
status, date-range filters, stable cursor pagination, and a bounded page size. It
SHALL show only captured fields allowed by the feedback contract, SHALL indicate
loading, empty, stale, and retryable states, and SHALL keep selection stable while
pages or filters are updated.

#### Scenario: Reviewer browses a pending queue

- **WHEN** an authorized reviewer opens the retrieval feedback route
- **THEN** the console lists pending items for the current tenant with kind, query,
  served IDs, evidence policy, and capture time
- **AND** it provides filters and bounded pagination without rendering answer or
  evidence content

#### Scenario: Reviewer refreshes during concurrent queue changes

- **WHEN** a new signal or decision changes the queue while the reviewer is paging
- **THEN** subsequent pages remain stable or the console explicitly restarts the
  affected page sequence
- **AND** the console does not silently duplicate or skip a selected decision target

### Requirement: Reviewer decisions are typed and auditable

The console SHALL allow only a currently authorized tenant reviewer to submit
promote or reject decisions by `signal_id`. Promotion SHALL require the expected
chunk/document identifiers and required case classification; every decision SHALL
capture a reason, reviewer provenance, and an explicit success or conflict result.
The console SHALL prevent repeat submission after completion and resolve an
uncertain retry by querying current status or presenting the server conflict.

#### Scenario: Reviewer promotes a pending signal

- **WHEN** the reviewer completes the required expectations, classification, and
  reason and confirms promotion
- **THEN** the console submits a typed promotion for that `signal_id`
- **AND** shows the immutable decision receipt and removes the item from pending

#### Scenario: Reviewer rejects a pending signal

- **WHEN** the reviewer enters a reason and confirms rejection
- **THEN** the console submits a typed rejection for that `signal_id`
- **AND** shows the immutable decision receipt and removes the item from pending

#### Scenario: Another reviewer wins a concurrent decision

- **WHEN** the server reports that a decision was already recorded
- **THEN** the console does not retry a different decision automatically
- **AND** refreshes the item state and explains that the signal is no longer pending

### Requirement: Console access preserves same-origin security and tenant isolation

The feedback console SHALL use the existing production console origin and live
authentication/authorization context. Mutating requests SHALL enforce the
application’s same-origin CSRF protections. The server SHALL derive tenant and
reviewer authority from authenticated membership, ignore client-supplied tenant
authority, and keep all queue, capture, and review operations within that scope.
The feedback route and commands SHALL remain separate from Agent Saul run,
interrupt, and resume commands.

#### Scenario: Unauthenticated or non-reviewer access is denied

- **WHEN** an unauthenticated user or a user without the live reviewer role opens
  the queue or submits a decision
- **THEN** the request is denied without exposing signal details

#### Scenario: Client attempts cross-tenant access

- **WHEN** a client supplies another tenant identifier or a cursor from another
  tenant
- **THEN** the server uses the authenticated tenant and denies or resets the cursor
- **AND** no cross-tenant signal data is returned

#### Scenario: Cross-origin mutation lacks valid CSRF proof

- **WHEN** a cross-origin page submits a capture or review mutation without valid
  same-origin CSRF proof
- **THEN** the server rejects the mutation before appending a feedback fact

#### Scenario: Retrieval review is independent of Agent Saul interrupts

- **WHEN** a reviewer opens or submits a retrieval feedback decision
- **THEN** the request is addressed only by retrieval `signal_id`
- **AND** no Agent Saul interrupt ID or AG-UI run state is required or changed

### Requirement: Feedback console is opt-in, observable without content leakage, and operable

The feedback console and its new queue surface SHALL be disabled by default behind
a feature flag and SHALL disappear when the flag is off. Telemetry SHALL be
redacted and limited to operation outcome, latency, safe tenant-scoped correlation,
and non-content identifiers; it SHALL exclude queries, evidence, and answer text.
The UI SHALL expose decisions and errors accessibly, support keyboard operation,
and recover from reconnectable failures without duplicating capture or review
mutations.

#### Scenario: Feature flag is off

- **WHEN** the feature flag is unset or disabled
- **THEN** the feedback console and new queue surface are unavailable
- **AND** existing capture/review behavior remains unchanged

#### Scenario: Redacted telemetry records a queue or decision outcome

- **WHEN** a queue read or feedback mutation succeeds or fails
- **THEN** operational telemetry records the outcome without query, answer, or
  evidence content

#### Scenario: Reviewer uses the console with keyboard and assistive technology

- **WHEN** a reviewer navigates the queue and completes a decision without a pointer
- **THEN** all controls are reachable and operable by keyboard
- **AND** pending, success, conflict, and error states are programmatically exposed

#### Scenario: Retryable connection loss occurs during review

- **WHEN** a decision response is lost after submission
- **THEN** the console rechecks the decision state before offering another mutation
- **AND** it never converts an already-recorded decision into a different decision
