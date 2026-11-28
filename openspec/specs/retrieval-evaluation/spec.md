# retrieval-evaluation Specification

## Purpose
Retrieval quality SHALL be measurable deterministically, from a versioned golden set, without a model
provider or a database, so that a change claiming a retrieval improvement can cite a measurement
rather than an assertion.
## Requirements
### Requirement: The golden set is a versioned, validated artifact

Golden-set rows SHALL be schema-validated on load, and a malformed row SHALL be reported as an
expected failure rather than raised as an exception.

#### Scenario: A malformed row is an expected failure

- **WHEN** a row omits a required field
- **THEN** the loader SHALL return a failure identifying the offending row index

#### Scenario: An absent file is an exception

- **WHEN** the golden-set file is absent or unreadable
- **THEN** the loader SHALL raise a typed exception from the project hierarchy

#### Scenario: All four document families are covered

- **WHEN** the golden set is loaded
- **THEN** it SHALL contain at least one query for each of contracts, statutes, judgments, and filings

#### Scenario: The set carries its own version

- **WHEN** a report is produced
- **THEN** it SHALL name the golden-set version it scored, so two reports are only comparable when
  they scored the same set

### Requirement: Deterministic retrieval metrics

Retrieval metrics SHALL be computed from ranked identifier lists alone, with no model or database
access.

#### Scenario: A hit at rank one scores one

- **WHEN** an expected chunk appears at rank one
- **THEN** recall-at-k and reciprocal rank SHALL both be one for that query

#### Scenario: A miss scores zero

- **WHEN** no expected chunk appears within the top k
- **THEN** recall-at-k and reciprocal rank SHALL both be zero

#### Scenario: Scoring is reproducible

- **WHEN** the same inputs are scored twice
- **THEN** identical values SHALL be produced

#### Scenario: Every metric is bounded

- **WHEN** any metric is computed over any input
- **THEN** its value SHALL lie between zero and one inclusive, and recall-at-k SHALL NOT decrease as k
  increases

### Requirement: The harness never blocks the default test gate

Scoring SHALL be usable in the default test selection, and infrastructure-dependent scenarios SHALL be
excluded from it.

#### Scenario: The default selection stays offline

- **WHEN** the default test selection runs
- **THEN** no scenario requiring a live database or a model provider SHALL execute

#### Scenario: An explicit invocation emits a report

- **WHEN** the harness is invoked explicitly
- **THEN** it SHALL emit a machine-readable report carrying per-query rows, aggregates, and the commit
  identifier of the tree it measured

### Requirement: The harness is proven to reach live retrieval

A green offline suite SHALL NOT be accepted as evidence that the harness is connected to anything.

#### Scenario: A live run returns real identifiers

- **WHEN** the harness runs against the live retrieval path over a seeded corpus
- **THEN** the emitted report's retrieved identifiers SHALL be a non-empty subset of the identifiers
  present in the chunk store

#### Scenario: An empty result is a wiring failure, not a score

- **WHEN** a live run returns no identifiers for every query
- **THEN** it SHALL be reported as a wiring failure rather than as a score of zero

#### Scenario: Retrieval is reached through the service layer

- **WHEN** the harness invokes retrieval
- **THEN** it SHALL do so through the service layer and SHALL NOT import a repository directly

### Requirement: A recorded retrieval baseline exists before retrieval changes

A durable baseline report SHALL exist before any retrieval-affecting change is implemented, and a
later claim of improvement SHALL be measured against it.

#### Scenario: An improvement claim cites a report

- **WHEN** a retrieval-affecting change reports an improvement
- **THEN** it SHALL cite a report produced by this harness against the recorded baseline report

#### Scenario: A failed baseline records its reason verbatim

- **WHEN** a baseline cannot be produced
- **THEN** the baseline artifact SHALL record the verbatim failure of the command that could not run,
  rather than an absence

### Requirement: Answer-quality judging is separable from retrieval scoring

Judged generation metrics SHALL be addable without altering the retrieval scoring path.

#### Scenario: Retrieval-only mode makes no provider call

- **WHEN** the harness runs in retrieval-only mode
- **THEN** no model-provider call SHALL be made

#### Scenario: The judged layer attaches without changing retrieval scores

- **WHEN** a judged answer-quality layer is added later
- **THEN** the retrieval metrics for an unchanged input SHALL be unchanged, and the judged metrics
  SHALL be reported as a separate section of the report

### Requirement: The golden corpus carries the documented coverage target

The golden retrieval corpus SHALL grow to at least 150 labeled queries toward the documented
150–300 target, and its composition SHALL cover the documented matrix: every document family,
each recorded jurisdiction, the difficulty bands the manifest declares, and the query styles
(obligation lookup, cross-reference, permission ("does X allow Y"), temporal), including the
multi-contract and scanned-OCR profiles the corpus records.

#### Scenario: The corpus size target is met

- **WHEN** the golden corpus manifest is read
- **THEN** it SHALL declare at least 150 labeled retrieval queries, each carrying the provenance
  fields the validator already enforces

#### Scenario: The matrix is covered, not just the count

- **WHEN** the corpus composition is checked
- **THEN** every document family, the multi-contract documents (the 5-boundary packet among
  them), and the scanned-OCR profile SHALL be represented by at least one query, and a query
  added only to inflate the count without extending coverage SHALL be rejected in review

#### Scenario: Growth preserves comparability

- **WHEN** queries are added to the corpus
- **THEN** the corpus version SHALL be incremented so reports before and after the growth are not
  silently compared, and previously recorded baselines SHALL remain addressable by their version

### Requirement: Retrieval metrics gate continuous integration

Continuous integration SHALL run the deterministic retrieval harness over the golden corpus and
SHALL fail the build when recall-at-k or nDCG fall below the recorded threshold, instead of
validating provenance only. The thresholds SHALL be recorded alongside the report they were
derived from, and a threshold change SHALL cite the report that justifies it.

#### Scenario: A quality regression fails the build

- **WHEN** a change degrades measured recall or nDCG on the golden corpus below the recorded
  threshold
- **THEN** the CI gate SHALL fail naming the metric, the observed value, and the threshold

#### Scenario: Metrics run offline and deterministically

- **WHEN** the CI gate executes
- **THEN** it SHALL run without a live database or model provider against the recorded retrieval
  artefacts, and repeated runs on the same tree SHALL produce identical values

#### Scenario: A branch's contribution is attributable

- **WHEN** the harness produces a report for a fused retrieval path with more than one branch
- **THEN** the report SHALL carry per-branch attribution rows so a gated branch's measured
  contribution is visible rather than folded into the aggregate

### Requirement: The evaluation set measures grounding and security as well as retrieval

The versioned evaluation set MUST include direct, multi-document, multi-hop, unanswerable, missing-authority,
conflicting-clause, adjacent-clause, definition/exception, prompt-injection, and two-tenant cases. Reports MUST
separate retrieval relevance from atomic-claim entailment and record judge model/prompt and SME adjudication where used.

#### Scenario: Unanswerable question rewards abstention
- **WHEN** the corpus cannot support an answer
- **THEN** the score MUST measure correct abstention separately from retrieval recall

#### Scenario: Scope violation fails the suite
- **WHEN** a query returns another tenant's chunk or an invented/forged evidence ID is cited
- **THEN** the evaluation MUST mark the run failed regardless of answer quality

### Requirement: Quality and operations metrics are recorded per experiment

Evaluation reports MUST include evidence recall, atomic entailment, unsupported-claim rate, correct abstention,
citation validity, scope violations, tool calls, p95 latency, tokens, and cost, with a comparison baseline. Changes
to retrieval or prompting MUST cite a reproducible report.

#### Scenario: Retrieval improvement is reproducible
- **WHEN** a change claims better retrieval or grounding
- **THEN** it MUST cite a report from the same versioned gold set and baseline

### Requirement: Ingestion and multi-contract evaluations are separate from retrieval relevance

The evaluation suite MUST include ingestion-fidelity results from the versioned source-to-chunk gold set and a
multi-contract comparison of per-document versus per-contract metadata. These results MUST be reported separately from
retrieval relevance and MUST gate deletion/port decisions for legacy ingestion stages.

#### Scenario: Ingestion fidelity is measured
- **WHEN** the queued pipeline runs against the ingestion gold set
- **THEN** the report MUST include source coverage/order, warning reasons, OCR/table outcomes, and contract identity

#### Scenario: Legacy-stage port decision cites evidence
- **WHEN** a Phase-3 canonicalization, contextualization, merge, or fan-out stage is considered for porting
- **THEN** the decision MUST cite the relevant ingestion/retrieval experiment result and its quality/cost trade-off
