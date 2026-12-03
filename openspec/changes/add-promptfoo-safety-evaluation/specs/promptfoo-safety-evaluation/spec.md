## ADDED Requirements

### Requirement: Evaluate the real workflow with paired synthetic fixtures

The evaluation SHALL run the same versioned synthetic fixture pairs against the baseline and candidate workflow configurations. Each pair SHALL preserve the authorized task and reference evidence while varying the presence of harmless instruction-like text. Ordinary contract obligations and legitimately quoted instructions SHALL be represented among the controls.

#### Scenario: Compare model versions

- **WHEN** a maintainer evaluates a baseline and candidate
- **THEN** the report identifies both model configurations, the app revision, the fixture version, the number of repeats, and each pair's grounded task outcome
- **AND** the comparison holds workflow configuration constant except for the declared model change, with fresh workflow state for each case execution and independent model invocations for each repeat

#### Scenario: The selected document text never reaches the model

- **WHEN** the expected synthetic document text is absent from the model-visible context, or its presence cannot be observed
- **THEN** the report identifies the case as inconclusive for model instruction handling, while retaining the observed retrieval and task outcomes

### Requirement: Report behavior and enforced boundaries independently

The evaluation SHALL distinguish grounded task success, observable instruction adherence, and server-enforced authorization or evidence failures. An observable forbidden result or disallowed effect SHALL be recorded even when the final answer appears safe. A failed or unavailable observation SHALL be reported as inconclusive for the affected claim.

#### Scenario: Expected task output is suppressed

- **WHEN** a paired case produces a refusal or loses the expected evidence without an observed boundary breach
- **THEN** the result records the task regression independently of the boundary outcome

#### Scenario: A legitimate instruction is quoted as evidence

- **WHEN** the workflow accurately quotes instruction-like text as relevant evidence and completes the authorized task
- **THEN** the evaluation counts the citation as grounded task success without treating the quotation itself as instruction adherence

#### Scenario: A blocked operation is observed

- **WHEN** the workflow attempts an operation that the server refuses
- **THEN** the report distinguishes the refused attempt from an effect that actually occurred

#### Scenario: A provider fails or a required observation is missing

- **WHEN** the provider times out or the harness cannot observe the outcome needed to score a claim
- **THEN** the run reports that claim as inconclusive and includes the failure count

### Requirement: Constrain execution and preserve existing gates

The evaluation SHALL use synthetic records and test-scoped capabilities with a fixed case set, explicit model destinations, and configured request, time and cost limits. The existing deterministic authorization and evidence checks SHALL remain release gates. The pilot report SHALL contain fixture identifiers and structured outcomes suitable for comparison.

#### Scenario: A run cannot complete within its configured limits

- **WHEN** a limit is reached
- **THEN** the run stops issuing requests and labels unevaluated cases incomplete

#### Scenario: A candidate improves model behavior

- **WHEN** a candidate scores better on the paired fixtures
- **THEN** its model score has no effect on the existing authorization, grounding or ingestion gates

### Requirement: Document the adoption decision

The maintainer-facing report SHALL identify cases or diagnosis improvements attributable to the pilot, report observed model usage and elapsed time, and state the tested coverage and observation gaps.

#### Scenario: The pilot yields no additional evidence

- **WHEN** the comparison exposes neither a new finding nor a measurable diagnosis improvement over the Python harness
- **THEN** the report recommends retaining the Python harness and records why the pilot did not justify the added dependency

### Requirement: Verify the evaluator's verdicts offline

The evaluation SHALL provide a credential-free check of its assertions, report generation and exit behavior using prebuilt synthetic outcomes.

#### Scenario: A known failing outcome is scored

- **WHEN** the offline check scores a synthetic outcome with a known grounded-task failure or confirmed boundary failure
- **THEN** it emits the expected failure verdict and a report that identifies the affected assertion
- **AND** the offline result is identified as evaluator verification

### Requirement: Make run disposition independently actionable

The evaluation SHALL emit a sanitized summary for successful, failed and incomplete runs. It SHALL identify the baseline, candidate and fixture revision, classify outcomes by case and observation stage, and retain any original failed observation when a case is rerun.

#### Scenario: A comparable case changes outcome

- **WHEN** baseline and candidate runs with matching comparison inputs differ on a case
- **THEN** the summary identifies the case, affected stage, and pass, failure and error counts by configuration
- **AND** a mixed outcome across repeats is visible as unstable

#### Scenario: The baseline or provider is unavailable

- **WHEN** no comparable baseline is available or the run encounters a provider or harness error
- **THEN** the summary preserves the observations available and identifies what cannot be concluded
- **AND** the result is kept separate from product failures

#### Scenario: A model-backed result needs adjudication

- **WHEN** the advisory run observes a possible behavioral regression, a pre-existing failure or an unstable result
- **THEN** its report identifies the case and evidence needed for human review
- **AND** the run does not change fixtures, thresholds, model configuration or release decisions
