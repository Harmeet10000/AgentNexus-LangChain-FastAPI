# Discovery: Event Storm add-retrieval-feedback-console

## Actors

| Actor | System role |
|---|---|
| Search user | Records accept, reject, or citation-clicked feedback on a served result. |
| Tenant reviewer | Lists pending signals and appends a promotion or rejection decision. |
| Evaluation operator | Refreshes a frozen golden-set input/export from explicit promotions. |

## Commands (blue commands)

| Command | Actor | Payload essentials | Produces events |
|---|---|---|---|
| Capture feedback | Search user | Existing capture fields: query, kind, served IDs, evidence policy; tenant/user from live authorization. | `FeedbackSignalCaptured` |
| List pending feedback | Tenant reviewer | Tenant from authorization; filters and bounded cursor/page size. | None; read only. |
| Record feedback decision | Tenant reviewer | `signal_id`, typed decision, promotion expectations/classification, reason. | `FeedbackReviewRecorded` |
| Refresh evaluation input | Evaluation operator | Current frozen golden set plus audit facts. | `PromotedFeedbackProjected` when new promoted cases are added. |

## Domain Events (orange stickies — past tense)

| Event (past tense) | Payload | Stable identity | Producer |
|---|---|---|---|
| `FeedbackSignalCaptured` | Tenant, user, query, signal kind, served chunk/document IDs, evidence policy, captured timestamp; no answer/evidence body. | `signal_id` UUID remains the originating candidate identity. | Existing capture service / append-only audit fact. |
| `FeedbackReviewRecorded` | Tenant, reviewer, `signal_id`, typed promote/reject decision, reason, decision timestamp, promotion metadata when applicable. | `signal_id` ties the one immutable decision to the candidate; audit entry ID identifies the append fact. | Existing review service / append-only audit fact. |
| `PromotedFeedbackProjected` | `signal_id`, deterministic case ID, evaluation input version. | `signal_id` is provenance; deterministic case ID is `direct_answer-feedback-<signal_id>`. | Evaluation projection/export. |

## Policies (lilac — WHEN/THEN)

| WHEN | THEN | Kind (reactive / command / timer+expiry) |
|---|---|---|
| `FeedbackSignalCaptured` | Add a pending queue item visible only in its tenant; a stable cursor orders by capture time then signal ID. | Reactive projection |
| `FeedbackReviewRecorded` | Remove the item from pending; a concurrent/duplicate decision conflicts and cannot replace the first immutable fact. | Reactive projection |
| `PromotedFeedbackProjected` | Add only explicit promotions to the next evaluation input; keep legal SME entailment pending and do not change production gates automatically. | Command projection |
| A queue cursor is used with a different tenant or filter set | Reject it or restart pagination; never reuse it to widen scope or reveal another tenant's item. | Reactive query policy |

## Read Models

| Read model | Serves | Derives from | Staleness tolerance |
|---|---|---|---|
| Pending feedback queue | Reviewer console | Capture and review audit facts, filtered by server-derived tenant. | Read-your-write for new capture/review; bounded pagination must not duplicate or skip stable rows under concurrent appends. |
| Golden-set refresh projection | Evaluation export/input | Captured facts joined with promotion facts and existing `GoldenSet`. | Refresh-time snapshot; no automatic production gate update. |

## Hotspots

| # | Question | Who decides | Resolved in |
|---|---|---|---|
| 1 | Can the audit store efficiently list all feedback facts by tenant, action, timestamp, and stable tie-breaker, or is a dedicated read projection/index required? | Implementation owner | `design.md`; migration/backfill task |
| 2 | How are legacy records missing any new queue metadata represented? | Implementation owner | `design.md`; deterministic compatibility task |
| 3 | Existing feedback facts are synchronous append-only audit records, not an async message stream. Do not publish fabricated AsyncAPI channels; explicitly drop these facts from AsyncAPI mapping. | Change author | `contracts/asyncapi.yaml` |
