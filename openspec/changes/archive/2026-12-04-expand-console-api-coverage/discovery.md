# Discovery of console workflows

## Actors

| Actor | Role |
|---|---|
| Visitor or account holder | Establishes, refreshes, and ends their session |
| Tenant member or reviewer | Runs document, search, crawler, and Agent Saul work |
| Authorized administrator | Manages users, tenants, and billing operations according to backend grants |
| Payment provider | Hosts checkout and reports payment to the backend |
| FastAPI and workers | Own authority, durable work, and terminal outcomes |

## Commands

| Command | Actor | Payload essentials | Observed event |
|---|---|---|---|
| Start or resume an Agent Saul phase | Reviewer | Thread, run, authorized scope or interrupt decisions | Agent phase ended |
| Submit, refresh, or cancel a crawl | Tenant member | Crawl input or crawl ID | Crawl status observed |
| Open hosted billing checkout and return | Account holder | Subscription and server-provided checkout reference | Billing status reconciled |

## Domain events

| Event | Payload | Stable identity | Producer |
|---|---|---|---|
| Agent phase ended | Terminal kind and bounded typed status or interrupt | Thread ID plus run ID | FastAPI AG-UI |
| Crawl status observed | Current authorized crawl state and available results | Crawl ID scoped to the authenticated owner | FastAPI crawler status read |
| Billing status reconciled | Authoritative subscription or payment state | Subscription ID and payment ID where available | FastAPI billing read |

## Policies

| WHEN | THEN | Kind |
|---|---|---|
| Identity or tenant changes | Cancel prior operations and invalidate prior data before rendering new protected content | Reactive |
| Polling reaches a terminal state or its UI budget | Stop the timer and show the latest confirmed state | Timer |
| A checkout callback arrives or a mutation outcome is ambiguous | Re-read authoritative state before enabling a conflicting command | Reactive |

## Read models

| Model | Serves | Source | Staleness tolerance |
|---|---|---|---|
| Run and transcript | Reviewer | Current phase stream and session/transcript reads | Partial output during a live phase, confirmed by durable reads after disconnect |
| Crawl progress | Tenant member | Status, pages, and chunks | Bounded by a polling interval while visible |
| Billing account | Account holder and administrators | Subscription, payments, invoices | May be pending after provider return |

## Hotspots

| Hotspot | Owner | Resolution |
|---|---|---|
| Credentials and callbacks change what can be proven live | Backend and operator | Hosted OTP, real email delivery, and legal-review gates remain owner-gated |
| Terminal updates may race with cancellation or identity changes | Console | Design defines request identity and reconciliation |

Email delivery and OAuth callbacks are server/provider handoffs. The console observes the authorized account state and the documented command or navigation response at return. Document and search indexing progress is derived from their authorized status reads. These flows introduce no additional event interface.
