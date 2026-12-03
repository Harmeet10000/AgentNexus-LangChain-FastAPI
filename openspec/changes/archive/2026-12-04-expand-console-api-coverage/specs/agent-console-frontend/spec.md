## MODIFIED Requirements

### Requirement: Typed decoding at the browser API boundary

Browser API adapters SHALL keep successful response data untrusted until a
native Effect Schema decoder validates the endpoint contract. The decoder's
Effect Result SHALL be translated once at the feature or HTTP compatibility
boundary; a decode failure SHALL become a typed protocol outcome with a safe
message and SHALL NOT authenticate a session or enable a protected workspace.
The existing `Outcome` remains the single UI-facing result contract.

#### Scenario: Workspace identity response is decoded

- **WHEN** the session endpoint returns an HTTP success with a valid identity
- **THEN** the adapter returns a typed identity outcome for the workspace
- **AND** the request continues to use the existing same-origin cookie and tenant-header policy

#### Scenario: Workspace identity response has an incompatible shape

- **WHEN** the session endpoint returns an HTTP success with missing or malformed identity fields
- **THEN** the adapter returns a protocol failure
- **AND** the workspace remains unavailable instead of treating the response as an authenticated identity
- **AND** schema diagnostics are not exposed as account data or authorization detail

#### Scenario: Feature response is validated before workflow state changes

- **WHEN** Search, Documents, Crawler, or Agent Saul receives a successful response for a migrated contract
- **THEN** one adapter-level decoder validates the unknown response before it enters feature state
- **AND** an incompatible read is a protocol failure while an incompatible mutation response remains ambiguous
- **AND** tenant and authenticated identity scoping still controls whether the observation may update the current view

### Requirement: Document-scoped session start

The console SHALL start a run only after a successful session preflight that returns a `thread_id` and an authoritative, server-returned document scope, and SHALL present only documents the backend reports as authorized for the caller.

The console MUST NOT allow a run with an empty document scope, MUST display non-ready ingestion status for a selected document, and MUST NOT treat a client-side document list as authority.

#### Scenario: Start with an authorized document

- **WHEN** the user selects an authorized, ready document and submits a question
- **THEN** the console performs preflight, then starts the run with the returned `thread_id` and the returned scope

#### Scenario: Document not ready

- **WHEN** the selected document reports `not_ready` or `failed` ingestion
- **THEN** the console blocks the run and explains the ingestion state instead of starting it

#### Scenario: Scope cannot be widened in the client

- **WHEN** a crafted client adds a document id that was not returned in the preflight scope
- **THEN** the console does not include it and the run proceeds with the server-narrowed scope

### Requirement: Clarification and re-upload gates

On a `clarification_needed` interrupt the console SHALL show the bounded question and offer a free-text answer bounded by the advertised response limit. On an `ocr_reupload` interrupt the console SHALL explain the required remediation and offer a link to the authorized same-origin document intake screen when available, or to a configured explicitly allowlisted document flow. If no safe destination is configured, it SHALL render a non-navigating handoff instruction. The interrupt action SHALL only navigate. An upload requires a separate user confirmation in the destination workspace, and neither navigation nor upload SHALL resume a run automatically.

#### Scenario: Answer a clarification

- **WHEN** the assistant asks a clarifying question
- **THEN** the console submits the typed answer as the resume payload for that interrupt
- **AND** the answer length does not exceed the limit advertised by the interrupt

#### Scenario: OCR remediation is a handoff

- **WHEN** the interrupt requires a re-uploaded document
- **THEN** the console shows the reason and a configured safe link, or a non-navigating handoff instruction when no destination is configured, without starting an upload

### Requirement: Server-derived session state

The console SHALL derive run state from the event stream and from authorized transcript and current-interrupt reads. It MUST NOT maintain a durable local copy of transcript content, and MUST clear any transient cache on logout or tenant change.

#### Scenario: Reload the page mid-session

- **WHEN** the user reloads while a session is paused at an interrupt
- **THEN** the console restores the transcript and reads open interrupt identifiers and bounded typed decision context from an authorized server source before offering still-valid resume controls

#### Scenario: Logout clears local state

- **WHEN** the user logs out or switches tenant
- **THEN** cached transcript content and in-memory run state are discarded

#### Scenario: Restored interrupt was resolved elsewhere

- **WHEN** the authorized current-session read confirms the interrupt is closed or its authority was revoked
- **THEN** the console removes the stale action and displays the latest authorized session state

#### Scenario: A connection loss is reconciled before recovery is offered

- **WHEN** the active AG-UI connection closes without an authoritative terminal
  outcome
- **THEN** the run enters an explicit Checking run status while the console
  performs the available owner-authorized current-session and interrupt reads
- **AND** retry, resume, or other recovery controls remain unavailable until
  those reads resolve the current run and interrupt state
- **AND** if the reads remain unavailable or inconclusive, the console keeps an
  inline unconfirmed state and does not infer success or offer an unsafe retry

#### Scenario: Agent preflight or interrupt payload is malformed

- **WHEN** an authorized Agent Saul preflight or current-interrupt endpoint returns a successful but incompatible payload
- **THEN** the console refuses to start or resume from that payload and reports a safe protocol failure
- **AND** it does not widen the server-returned document scope or manufacture an interrupt answer

### Requirement: (P0) Agent Saul transport recovery preserves the reading session

When an AG-UI phase ends without a terminal event, the console SHALL retain the
already visible response and the reader's current position while it reconciles
the selected session through owner-authorized persisted transcript and current
interrupt reads. The disconnected phase SHALL be fenced before reconciliation
begins so late events cannot update the new observation. Recovery controls and
the next available action SHALL follow confirmed server state. If reconciliation
fails or remains inconclusive, the console SHALL retain an inline checking or
unconfirmed state and offer **Check again** as a safe read action.

#### Scenario: A stream drops while the owner is reading earlier output

- **WHEN** the current stream disconnects without a terminal outcome while the reader is above the live edge
- **THEN** the visible response and reader position remain in place and the session is labeled as checking
- **AND** the console reads only the selected owner's persisted transcript and current interrupts
- **AND** late events from the disconnected phase cannot change the visible response, selected session, or recovery state

#### Scenario: Reconciliation is unavailable or inconclusive

- **WHEN** an authorized reconciliation read fails or cannot establish a terminal or open-interrupt state
- **THEN** the response remains visible as unconfirmed and the console offers an inline **Check again** action
- **AND** no success, resume, or retry action is inferred from transport closure
- **AND** any later action is enabled only by a subsequent authoritative observation

### Requirement: (P0) A submitted decision survives disconnect without replay

After a decision is submitted and its stream disconnects before confirmation,
the console SHALL retain the bounded answer only in memory scoped to the current
identity epoch, session, and interrupt id. It SHALL never persist that answer in
browser storage. The console SHALL label an answer saved or an interrupt
resolved only when an authorized read proves the corresponding outcome. It
MUST NOT replay the resume mutation unless the existing endpoint contract
explicitly defines idempotency and the original request key and body are
preserved.

#### Scenario: Resume response is lost after Submit

- **WHEN** the submit request may have reached the server but its phase ends without confirmation
- **THEN** the bounded answer remains visible in memory with its exact session and interrupt attribution
- **AND** the UI says checking or unconfirmed until an authorized current-interrupt or persisted-session read establishes the result
- **AND** the console does not send the resume request again without a documented idempotency contract using the original key and body

#### Scenario: The interrupt is no longer open

- **WHEN** an authorized current-interrupt read proves that the submitted interrupt is closed
- **THEN** the console marks the interrupt resolved and offers only actions supported by the resulting authorized session state
- **AND** it does not claim that this answer was saved unless the read model proves that association

### Requirement: (P0) API reachability and Agent Saul run availability stay separate

The console SHALL represent same-origin API reachability separately from
whether Agent Saul can admit a new review run. The authenticated bootstrap
response SHALL expose only `identity_epoch` and the boolean
`new_reviews_available`; it SHALL NOT expose internal dependency names, startup
details, or policy decisions. `false` SHALL block starting a new review while
owner-authorized history, transcript, evidence, report, and export operations
remain independently available according to their own authorization and
responses.

When safe reads are unavailable, the workspace SHALL show an inline
workspace-level unavailable state with **Try again**. The composer SHALL show
an inline run-availability message. Safe read retries SHALL be bounded,
cancellable, identity-scoped, and honor `Retry-After` when supplied. Browser
online state is only a connectivity hint; it SHALL NOT be treated as proof that
the API or Agent Saul is available.

#### Scenario: API is reachable but new reviews are unavailable

- **WHEN** the authenticated bootstrap returns `new_reviews_available: false`
- **THEN** the composer explains that a new review cannot currently start
- **AND** the console continues to request history, transcript, report, and export through their existing independently authorized paths
- **AND** the bootstrap does not reveal which runtime prerequisite is absent

#### Scenario: A safe workspace read fails transiently

- **WHEN** the session list or another safe workspace read is temporarily unavailable
- **THEN** the workspace shows an inline unavailable state and an explicit **Try again** action
- **AND** retries stop at the existing attempt or time budget, respect `Retry-After`, and are cancelled on navigation or identity change
- **AND** the browser online hint does not change the API or Agent Saul availability state by itself

### Requirement: (P1) Long review resources preserve cursor and reader context

The console SHALL use existing authorized cursor-paged reads for transcript
rows and other paged review data, with the existing Agent Saul shadcn scroller
owning scrolling. Loading older or newer pages SHALL preserve a stable visible
row anchor using its row id and within-row offset. Responsive resizing and
evidence-panel focus changes SHALL preserve the reading position. A section
outline or deep link SHALL target stable report section identifiers when the
authorized report projection supplies them. The console SHALL NOT invent a
report cursor or claim server pagination for a report contract that does not
provide one. Virtualization MAY be introduced only after profiling demonstrates
a need and keyboard and screen-reader behavior is verified.

#### Scenario: Older transcript rows load while the owner is reading

- **WHEN** the owner requests an older transcript page while positioned within the current page
- **THEN** the console uses the existing cursor contract and restores the same row id and within-row offset after insertion
- **AND** the scroller remains the sole owner of scroll behavior

#### Scenario: Layout or evidence focus changes during review

- **WHEN** the viewport resizes or keyboard focus moves into or out of the evidence panel
- **THEN** the active transcript/report reading position and focus remain stable where the layout permits
- **AND** section links resolve only to stable identifiers present in the authorized report projection

### Requirement: (P1) Quiet work status stays truthful and accessible

During silent work the console SHALL retain the last server-confirmed stage and
show a quiet waiting status without inventing health, percentage, ETA, or
completion. Accessible live announcements SHALL be deduplicated by meaningful
stage transition and SHALL NOT announce streamed tokens or every polling
observation. Background observation SHALL use only bounded, owner-authorized
safe reads and SHALL be cancelled when its session, identity, visibility budget,
or navigation scope ends. Sonner SHALL report only brief confirmed outcomes;
ongoing work and unresolved outcomes remain inline.

#### Scenario: A run is active without new events

- **WHEN** the current phase is still active but no new correlated event has arrived
- **THEN** the console retains the last confirmed stage and exposes one quiet accessible waiting status
- **AND** streamed tokens or repeated reads do not create announcement or toast floods

#### Scenario: A confirmed action completes during quiet work

- **WHEN** an authorized outcome confirms a user action succeeded
- **THEN** Sonner may show one brief deduplicated confirmation for that attempt
- **AND** pending or ambiguous work remains inline and is not announced as success

### Requirement: Crawler status and result observations are bounded

Crawler reads SHALL validate their endpoint data before state transitions. Polling
SHALL remain bounded by the existing attempt limit, `Retry-After`, and watch
deadline; malformed status is unavailable and stops that watch. A crawl creation
or cancellation response SHALL never be automatically retried after an
ambiguous result.

#### Scenario: Crawl status is decoded and terminal polling stops

- **WHEN** the crawler receives a valid status response for the active `crawl_id`
- **THEN** the active watch applies that typed status and stops scheduling after a terminal status
- **AND** a response for a different crawl id cannot finish the active watch

#### Scenario: Crawl status cannot be decoded

- **WHEN** a status read returns an incompatible payload
- **THEN** the watch moves to unavailable and does not schedule another poll
- **AND** the user may explicitly resume the watch after reviewing the state

### Requirement: Document and Search responses are decoded at their feature boundary

Document status/deletion observations and Search/ingestion responses SHALL be
validated from unknown input before feature state is updated. Decode failure
SHALL be visible as a protocol failure; accepted asynchronous work SHALL remain
pending until its authoritative status read completes.

#### Scenario: Document status or deletion status is incompatible

- **WHEN** a document status or deletion read returns a malformed success payload
- **THEN** the console does not enable follow-up actions from that payload
- **AND** the request remains scoped to the selected tenant and identity epoch

#### Scenario: Search indexing is accepted

- **WHEN** an ingestion command returns a valid accepted task receipt
- **THEN** the console records the server task identifier and reads status through the typed status contract
- **AND** a malformed command response is not retried automatically

### Requirement: Agent Saul chat uses shadcn presentation patterns with the existing run owner

The Agent Saul chat SHALL use the console's shadcn/Radix presentation system,
adapting the official shadcn AI Elements Radix patterns for Chat, Message,
Message Scroller, and Prompt Input to the existing feature-owned transcript and
composer. The components SHALL remain presentational: `RunProvider` and its
existing `@ag-ui/client` integration remain the only run/resume owner, while
native discriminated state and Effect workflows continue to own UI lifecycle
and cancellation. The chat SHALL render only user-visible assistant text,
server-authorized transcript rows, existing safe progress projections, and
human-input interrupts. It MUST NOT render hidden model reasoning, raw HTML, or
capabilities unsupported by the current backend contract.

The composer SHALL preserve the current document-scope and prompt-length
validation, pending/running/interrupt gating, and accessible labels. Enter
submission SHALL be composition-safe: an IME composition Enter does not submit;
Shift+Enter inserts a newline; and any alternate submit shortcut remains
visibly documented and keyboard accessible. Sending, streaming, cancellation,
interrupt waiting, and outcome reconciliation SHALL use the existing
discriminated run state and show explicit pending/stop/interrupt affordances.
Transcript auto-follow SHALL operate only while the user remains at the live
edge; scrolling upward pauses follow and exposes an accessible jump-to-latest
control. The live-edge decision SHALL be based on the reader's position before
each update: streaming text and opening, closing, or resizing the evidence
drawer SHALL preserve a reader's position when they are above the live edge.
The jump-to-latest action SHALL be keyboard accessible and SHALL be the only
action that moves an above-fold reader to the newest content. Respect the
existing reduced-motion preference for scrolling and transitions.

Suggested starter prompts MAY be shown only after a document is selected and
the server has confirmed the session's current document scope. Selecting a
starter SHALL copy editable text into the composer and focus it; it SHALL NOT
submit, begin preflight, or change the authorized document scope.

Run progress SHALL be rendered from allowlisted plain-language labels mapped
only from AG-UI run, step, activity, and status events correlated to the
active thread and phase/run attempt. The UI MAY show a quiet waiting indicator
while a correlated phase is active without new events. It SHALL NOT present an
estimated percentage or ETA. Completed activities SHALL be available in a
collapsible timeline, but a step-finished event alone SHALL NOT be represented
as successful run completion. Unknown event types SHALL use a generic safe
fallback and SHALL NOT reveal event names, payloads, graph nodes, or other raw
internals.

#### Scenario: A run streams while the user reads earlier output

- **WHEN** new assistant text arrives while the user has scrolled above the live edge
- **THEN** the transcript does not force-scroll the user
- **AND** it exposes an accessible jump-to-latest action with an unread update count
- **AND** the stream continues to be owned by the active `RunProvider` attempt

#### Scenario: Evidence drawer changes while the reader is above the live edge

- **WHEN** new output arrives or the evidence drawer opens, closes, or changes
  size while the reader is above the live edge
- **THEN** the transcript preserves the reader's visible position and does not
  force-scroll
- **AND** an accessible Jump to latest action remains available
- **AND** activating that action moves to the newest transcript content
  according to the reduced-motion preference

#### Scenario: A suggested starter is selected after scope confirmation

- **WHEN** an authorized document is selected and server preflight confirms its
  inclusion in the current document scope
- **AND** the user selects a suggested starter
- **THEN** its text is placed in the editable composer and the composer receives
  focus
- **AND** no run is submitted and the confirmed document scope is unchanged

#### Scenario: Correlated progress is rendered safely

- **WHEN** allowlisted run, step, activity, or status events arrive for the
  active thread and phase/run attempt
- **THEN** the console renders their safe plain-language progress labels and
  offers completed activities in a collapsible timeline
- **AND** a quiet waiting indicator may appear while that phase remains active
- **AND** no percentage or ETA is shown and a step closure alone does not mark
  the run successful

#### Scenario: Progress is stale or contains an unknown event

- **WHEN** an event belongs to a superseded phase/run attempt or its type is not
  allowlisted
- **THEN** the stale event does not change current progress and the unknown
  event uses a generic safe fallback
- **AND** raw event names, payloads, graph internals, and activity details not
  explicitly allowlisted are not rendered

#### Scenario: The user submits with an input method editor

- **WHEN** Enter is pressed while the composer is composing an IME character
- **THEN** the composition is committed without submitting a run
- **AND** a later explicit submit follows the existing document-scope, pending, and running guards

#### Scenario: A run needs human input

- **WHEN** the server returns a supported open interrupt
- **THEN** the console renders the existing interrupt-specific validated control, optionally composed with the shadcn Radix Questionnaire pattern for multiple bounded answers or Confirmation for a supported yes/no decision
- **AND** it submits answers only through the existing resume path for that thread and current interrupt identifiers
- **AND** no presentation component starts a run or grants a capability by itself

### Requirement: Sonner reports confirmed outcomes without replacing durable state

The console SHALL mount one shadcn Radix Sonner `Toaster` at the console
composition root and provide transient notifications for confirmed action
successes and useful transient errors. Durable, pending, accepted, waiting,
unconfirmed/ambiguous, validation, and authorization state SHALL remain inline
beside the affected workflow; a toast MUST NOT imply an unresolved command
succeeded. Stream chunks, progress events, and polling observations MUST NOT
produce per-event toasts. Identical notifications for the same action attempt
SHALL be deduplicated. A retry action MAY appear only when the outcome is
retryable and the operation is safe to repeat; ambiguous mutations SHALL offer
reconciliation rather than retry.

Toast copy and actions SHALL contain no credentials, raw transport payloads,
private document text, or hidden model reasoning. The Toaster SHALL follow the
existing console theme and reduced-motion preferences without introducing a
second theme state owner. Toasts SHALL remain keyboard reachable and
dismissible, expose status/error announcements to assistive technology, and
respect reduced motion. A tenant or authenticated identity change SHALL dismiss
visible notifications and clear attempt deduplication state.

#### Scenario: An accepted command is still pending

- **WHEN** an endpoint confirms acceptance but the workflow has no terminal result
- **THEN** the workflow keeps an inline pending status
- **AND** it does not show a success toast before authoritative completion

#### Scenario: A command has a confirmed successful outcome

- **WHEN** the feature receives a typed success outcome for a user action
- **THEN** it shows one concise Sonner success notification
- **AND** repeated observations for the same attempt do not create duplicate notifications

#### Scenario: A feedback command is rate limited

- **WHEN** the typed feedback outcome reports HTTP 429
- **THEN** the console may show a concise transient error toast without a retry action
- **AND** the inline operation result remains visible and the request is not replayed automatically

#### Scenario: A mutation outcome is ambiguous

- **WHEN** a dispatched mutation loses its response or returns an ambiguous outcome
- **THEN** the feature keeps an inline unconfirmed state and offers authorized reconciliation where available
- **AND** it does not offer an automatic or unsafe retry toast action

#### Scenario: The active identity changes while a notification is visible

- **WHEN** the tenant or authenticated identity changes
- **THEN** the console dismisses visible notifications and clears their deduplication keys
- **AND** notifications from the prior identity cannot be reused for the new identity

#### Scenario: A retryable transient read fails

- **WHEN** a read operation fails transiently and the typed outcome permits retry
- **THEN** the console may show an actionable error toast whose retry action invokes that same safe read operation
- **AND** the toast exposes no raw error details or account secrets

## ADDED Requirements

### Requirement: Agent Saul review workspace organizes authorized work

The Agent Saul workspace SHALL organize owner-authorized sessions into
**Needs attention** and **Recent history** views using the current session
summary status, `attentionRequired`, `interruptReason`, and `updatedAt` fields.
It SHALL identify the active document and current review stage only from a
server-authorized document/readiness projection and the active AG-UI phase. The
workspace SHALL provide a responsive evidence panel that becomes a drawer at
narrow widths, without changing the selected session or its authority.

The current session list carries a document scope, not a singular active
document; the active document therefore comes from the preflight's
`primary_doc_id` and current readiness or from a future authorized session
projection. Current run projections carry bounded plan, step, readiness,
status, and interrupt facts. Presentation SHALL map these facts to stable
human-readable stages, SHALL NOT expose raw graph internals, and SHALL NOT
invent completion percentages or time estimates. If a required field is absent,
the corresponding detail SHALL be shown as unknown/unavailable.

#### Scenario: Owner reviews attention and recent history

- **WHEN** the owner opens Agent Saul with authorized session summaries
- **THEN** the workspace separates sessions needing attention from recent
  history using the server-returned status and attention fields
- **AND** each item preserves the server-returned update time and interrupt
  reason where present
- **AND** opening a session performs the existing owner-authorized transcript
  and current-interrupt reads

#### Scenario: Active document and stage are available

- **WHEN** the active phase has an authorized primary document and current
  readiness or plan projection
- **THEN** the workspace identifies that document and renders the corresponding
  safe review stage
- **AND** stage progress remains correlated to the current AG-UI phase/run
  attempt

#### Scenario: Active document projection is incomplete

- **WHEN** a session summary contains multiple document IDs but no authorized
  active-document projection, or current phase data is unavailable
- **THEN** the workspace does not guess which document or stage is active
- **AND** it offers only the authorized session/document actions supported by
  the current response

### Requirement: Findings and evidence disclose grounded support

The Agent Saul review surfaces SHALL render each available finding with its
server-projected category, severity or label, support status, and unresolved
state. A cited excerpt SHALL be fetched only through an existing or newly
specified owner-authorized evidence read. It SHALL match the verified quoted
span and SHALL display document version, page, and `contract_index` when those
values are available from the evidence metadata. Missing metadata SHALL be
shown as unavailable, never inferred from neighboring findings or document
order.

The current interrupt decision context includes finding identifiers, category,
label, support status, and evidence handles, but does not include quoted
excerpts or the complete provenance metadata. The domain evidence reference
contains document/version/page/contract metadata but deliberately excludes
source content. Therefore, any finding or excerpt needed by the review view
that is not already returned by an authorized read requires a bounded backend
projection/read that reauthorizes the caller and thread; the console SHALL NOT
dereference a handle as authority or reconstruct a citation from transcript
text. Coverage SHALL distinguish searched/available evidence from missing,
unavailable, or incomplete evidence using server-returned coverage and reason
codes.

#### Scenario: A grounded finding has an authorized cited excerpt

- **WHEN** an authorized finding projection and evidence read return a verified
  citation for the active review
- **THEN** the workspace shows the finding's category, severity/label, support
  status, quoted excerpt, and available document version/page/contract index
- **AND** the excerpt remains bound to the evidence, document version, thread,
  and current authorization

#### Scenario: A citation or coverage fact is unavailable

- **WHEN** a finding has no usable evidence projection, or coverage marks a
  source missing, incomplete, or unavailable
- **THEN** the workspace states that the evidence or coverage is unavailable
  or incomplete
- **AND** it does not present absence of returned evidence as proof that no
  evidence exists or that a claim is compliant

### Requirement: Human decisions have workflow-specific surfaces

The console SHALL present plan approval, clarification, and human report review
as distinct decision surfaces driven by the bounded current-interrupt
projection. A restored prompt SHALL come from the authorized current-interrupt
read, including the live interrupt identifiers and bounded decision context;
transcript text alone SHALL NOT recreate actionable controls. Waiting, answer
draft, submitted, and server-confirmed states SHALL remain distinct. The
workspace SHALL describe an answer as accepted or a decision as resolved only
after the corresponding server response or authorized current-state read
confirms it.

When current open interrupts exist, the workspace SHALL keep a persistent
**Action required** affordance that navigates to and focuses the current prompt.
It SHALL show the number of locally valid answers against the count of the
current server-authorized interrupt set, and explain inline beside Resume when
answers are missing or invalid. Submitted decision state SHALL remain pending
until the matching phase or an authorized current-state read confirms the
outcome. If an interrupt is resolved elsewhere, the stale prompt SHALL be
removed only after that read confirms it and the latest authorized state SHALL
be shown.

Today the AG-UI and current-interrupt projections carry typed interrupt reason,
message, response schema, and allowlisted decision context for plan approval,
clarification, OCR handoff, and human review. The console currently has one
decision component and server transcript rows may persist prompt/decision
records; this requirement calls for dedicated presentation states while
retaining the same run owner, interrupt IDs, answer validation, and resume path.

#### Scenario: Plan approval is restored after reload

- **WHEN** the authorized current-interrupt read returns an open plan-approval
  interrupt after reload
- **THEN** the plan surface shows its current bounded steps and available
  editable fields
- **AND** approval remains pending until the matching interrupt response is
  confirmed by the server

#### Scenario: Clarification answer is waiting or submitted

- **WHEN** the current interrupt requests clarification
- **THEN** the clarification surface shows the bounded question and answer
  limit, and distinguishes a local draft from an in-flight submission
- **AND** it shows the answer as accepted only after the resume phase confirms
  the server outcome

#### Scenario: Human review has unresolved findings

- **WHEN** the current interrupt requests human review
- **THEN** the report-decision surface shows available findings and unresolved
  support/coverage state before offering only the server-authorized review
  actions
- **AND** it does not imply that a report is approved while the decision is
  waiting or ambiguous

#### Scenario: Action required navigates to the current authorized prompt

- **WHEN** the authorized current-interrupt read returns one or more open
  interrupts
- **THEN** a persistent Action required affordance shows the current count and
  activation moves focus to the current prompt
- **AND** Resume states the count of individually valid answers against the
  current interrupt count and explains any blocking answer inline beside it
- **AND** the displayed set and count are replaced only by a new authorized
  current-interrupt observation

#### Scenario: A submitted decision remains pending until confirmed

- **WHEN** the owner submits answers and the resume response is pending,
  ambiguous, or otherwise lacks authoritative confirmation
- **THEN** the decision remains visibly submitted/pending and is not presented
  as accepted or resolved
- **AND** if an authorized current-state read confirms another actor or phase
  resolved the interrupt, the prompt and Action required affordance are removed
  and the latest authorized state is shown

### Requirement: Document intake and OCR remediation return to authorized review

The Agent Saul workspace SHALL provide a guided handoff to the existing
authorized document intake flow for a new or replacement source, show
server-confirmed ingestion progress and terminal status, and return the owner to
the same review session only after re-resolving that session and document scope
under current authorization. An `ocr_reupload` interrupt SHALL explain its
server-returned remediation and offer the configured safe intake destination;
navigation SHALL NOT upload, replace a document, widen the run scope, or resume
the run automatically. Any missing status, replacement-version mapping, or
return-session projection requires an authorized backend read or additive
projection before it may be presented as fact.

#### Scenario: OCR interrupt routes to guided intake

- **WHEN** an owner opens an `ocr_reupload` interrupt
- **THEN** the console explains the returned remediation and links to the
  authorized same-origin intake flow when configured
- **AND** the link does not itself upload, replace, or resume anything

#### Scenario: OCR remediation opens the affected authorized document when supported

- **WHEN** an `ocr_reupload` interrupt and authorized document projection
  identify the affected document and the intake contract supports a safe
  return target
- **THEN** the handoff opens that authorized document's intake destination and
  preserves a return path to the same review session
- **AND** the console reauthorizes the session and document scope before
  restoring actionable review controls

#### Scenario: OCR return destination is unavailable

- **WHEN** the required document identity or safe return contract is absent
- **THEN** the console shows an explicit unavailable handoff and does not guess
  a document or return destination

#### Scenario: Replacement ingestion reaches a terminal state

- **WHEN** the owner confirms a replacement upload and the document API returns
  an accepted task receipt
- **THEN** the console shows it as pending until the authoritative ingestion
  read reports a terminal state
- **AND** it offers return to the same review only after checking current
  session ownership, document authorization, and replacement readiness

### Requirement: Final reports remain stable beside transcript and export

When an authorized final report is available, the console SHALL provide a
stable report view containing its findings, unresolved claims, coverage,
evidence provenance, review outcome, and available review provenance. The
report read SHALL expose “Findings reviewed” and “Report finalized” as
separate server-verified facts alongside report content. The console SHALL NOT
infer either fact from the presence of a `FinalReport` value, reviewer
identity, terminal status, or summary text. No additional report-approval
interrupt/action is introduced. The report SHALL be presented alongside a separately
paginated authorized transcript and the existing NDJSON transcript export; the
transcript SHALL NOT be treated as a substitute for the report. The report view
SHALL preserve distinctions between approved findings, unresolved or
not-assessable claims, and incomplete coverage, and SHALL retain the server's
document/version/contract provenance where present.

The domain `FinalReport` contains findings, overrides, coverage, unresolved
claims, not-assessable reasons, ingestion warnings, evidence policy, reviewer
provenance, and contract indices. The current console session summary,
transcript, and terminal AG-UI event do not expose this complete report as a
stable read model. Provide an owner-authorized report read/projection if needed.
Analysis review and report finalization have separate provenance; one does not
prove the other. If legacy or erased state cannot establish a fact, show it as
unavailable rather than guessing from `run_terminal.summary`, graph
`output_keys`, or generic transcript rows.

#### Scenario: Report and transcript are available with both facts verified

- **WHEN** an authorized session has a bounded report projection with
  independently verified findings-review and finalization facts
- **THEN** the console presents the stable report and the paginated transcript
  as separate, adjacent review resources
- **AND** it labels the facts “Findings reviewed” and “Report finalized”
- **AND** the owner can request the existing owner-authorized NDJSON transcript
  export without changing report state

#### Scenario: Report read or either fact is unavailable

- **WHEN** final report data is absent, or review/finalization provenance is
  missing or unavailable
- **THEN** the console does not infer the missing fact from another fact or a
  generated summary
- **AND** it shows the authorized report state and safe unavailable/retry
  behavior supported by the read contract
