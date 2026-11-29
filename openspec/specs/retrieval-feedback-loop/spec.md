# retrieval-feedback-loop Specification

## Purpose

Define the capture-and-promote contract that turns user signals on retrieval quality
into reviewed additions to the golden set — the compounding mechanism that keeps the
measurement baseline honest as usage grows.

## Requirements

### Requirement: Retrieval signals are captured with query context

The system SHALL capture user signals on authorized served search results
(accept/reject and citation interactions) together with the query, served
chunk/document identifiers, and evidence policy in effect. The server SHALL
issue a result-specific, expiring, tamper-evident capture context bound to the
authenticated tenant and user. Capture SHALL resolve query, identifiers, and
evidence policy only from this context, then recheck live document authorization.
The context SHALL NOT itself grant authorization. Signals SHALL be captured
without answer or evidence bodies. The capture client SHALL bind one idempotency
key to one user action and reuse it for retries, so a retry after an uncertain
response returns the original signal instead of appending a duplicate.

#### Scenario: A signal identifies what was served, not just that something was

- **WHEN** a user accepts or rejects a served result
- **THEN** the capture request carries the server-issued context for that exact
  result and a stable idempotency key
- **AND** the captured record names the query, served identifiers, and evidence
  policy resolved from that context
- **AND** the record contains no content beyond what the audit contracts already
  retain

#### Scenario: A browser cannot invent served identifiers or policy

- **WHEN** a client changes a signed context or submits arbitrary identifiers or
  evidence policy instead of a context
- **THEN** the server rejects the request without appending a feedback fact
- **AND** a valid context is also rejected when expired, bound to another
  authenticated principal, or outside the current document allowlist

#### Scenario: A citation interaction is captured without evidence content

- **WHEN** a user opens a citation from a served search result
- **THEN** the captured signal identifies the served query and permitted identifiers
- **AND** the signal contains no citation text or evidence body

#### Scenario: A capture retry reuses its idempotency key

- **WHEN** the same user action is retried with its original idempotency key
- **THEN** the system returns the original signal identity and status
- **AND** only one capture fact is visible in the tenant queue

### Requirement: Signals promote to the golden set only under review

A captured signal SHALL be promotable into the retrieval golden set only as a
*candidate* that a review step accepts or rejects; promotion SHALL record its
provenance signal. Unreviewed signals SHALL NOT alter the golden set or any gate
computed from it. Review decisions SHALL be immutable and tenant scoped; exactly
one promotion or rejection SHALL win under concurrent submissions. A decision
SHALL retain the reviewer identity and reason. Engineering promotion SHALL leave
`legal_sme_entailment="pending-sme"`.

#### Scenario: A rejected answer becomes a measured query

- **WHEN** a user rejects an answer and review accepts the derived query as a golden
  case
- **THEN** the golden set gains the query with its expected identifiers and a
  provenance note linking the originating signal
- **AND** the measurement gate's next run includes it

#### Scenario: Unreviewed signals never move the gate

- **WHEN** signals accumulate without review
- **THEN** the golden set and every CI gate computed from it are unchanged

#### Scenario: Concurrent reviewer decisions preserve the first decision

- **WHEN** two authorized reviewers submit decisions for the same pending signal
- **THEN** at most one decision is appended
- **AND** the losing request receives a conflict without changing the winning decision

#### Scenario: A review decision records its actor and reason

- **WHEN** a reviewer promotes or rejects a signal
- **THEN** the immutable decision records the live reviewer identity, tenant, decision,
  reason, and signal provenance

#### Scenario: An engineer-promoted case remains pending legal SME review

- **WHEN** `FeedbackReviewRecorded` records a promotion and the case enters an
  evaluation refresh
- **THEN** the projected case has `legal_sme_entailment="pending-sme"`
- **AND** it is marked as a candidate rather than a legally adjudicated case

### Requirement: Pending feedback is queryable as a tenant-scoped reviewer queue

The system SHALL expose pending captures to authorized reviewers through a read
model scoped to the tenant in the live authorization context. The queue SHALL
support filters for signal kind, status, and captured date range; SHALL return a
stable order by capture timestamp and signal ID; and SHALL use deterministic
cursor pagination with a page size no greater than 100 items. Queue responses SHALL contain only
the captured query and identifiers, signal kind, evidence policy, captured time,
and review status needed for operator triage; they SHALL NOT include answer or
evidence content. Cursors SHALL be bound to the tenant and active filters.

Scale: requested queue page | Meter: items returned | MUST: at most 100.

#### Scenario: A reviewer lists pending signals within the selected tenant

- **WHEN** an authorized reviewer requests a queue page
- **THEN** every returned item belongs to the reviewer’s server-authorized tenant
- **AND** pending items are ordered by captured time then signal ID

#### Scenario: `FeedbackSignalCaptured` becomes visible in its tenant queue

- **WHEN** `FeedbackSignalCaptured` is appended for a tenant
- **THEN** the queue read model exposes the signal as pending to reviewers authorized
  for that tenant
- **AND** it is not visible to reviewers in another tenant

#### Scenario: Queue filters and cursors remain deterministic

- **WHEN** a reviewer requests subsequent pages with the same filters and cursor
- **THEN** the system applies kind, status, and captured date filters before pagination
- **AND** rows are neither duplicated nor skipped by concurrent appends

#### Scenario: A cursor cannot widen tenant or filter scope

- **WHEN** a reviewer reuses a cursor with another tenant context or different filters
- **THEN** the system rejects the cursor or starts a fresh first page
- **AND** it never returns rows outside the current authorized scope

#### Scenario: `FeedbackReviewRecorded` removes the signal from pending

- **WHEN** `FeedbackReviewRecorded` is appended for a pending signal
- **THEN** the queue read model no longer returns that signal as pending
- **AND** its immutable decision remains available as audit provenance

#### Scenario: Legacy captures remain discoverable

- **WHEN** a tenant queue includes a capture created before the queue projection existed
- **THEN** the record is listed using the documented deterministic compatibility rule
- **AND** missing legacy values are not fabricated as user-provided content

### Requirement: Evaluation refresh consumes promoted feedback as a frozen candidate projection

The evaluation refresh SHALL add only signals with an explicit promotion decision
to the next evaluation input or export. It SHALL retain deterministic provenance
to the originating signal and SHALL NOT mutate a checked-in source golden set or
change a production gate automatically. Rejected, pending, or malformed signals
SHALL have no effect on the input golden set.

#### Scenario: `PromotedFeedbackProjected` adds a deterministic candidate

- **WHEN** `PromotedFeedbackProjected` is produced for a valid promotion during
  evaluation refresh
- **THEN** the next evaluation input includes one candidate with stable case ID and
  provenance linked to the signal
- **AND** the source golden set remains unchanged

#### Scenario: Rejected and unreviewed signals do not enter the evaluation input

- **WHEN** an evaluation refresh reads captures with rejected, pending, or invalid
  review facts
- **THEN** none of those captures are added to the evaluation input
- **AND** gate thresholds and production rollout decisions remain unchanged
