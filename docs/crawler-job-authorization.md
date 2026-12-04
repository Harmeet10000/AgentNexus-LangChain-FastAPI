# Crawler job authorization

## Recorded owner decision

On 2026-12-01, the repository owner approved scoping crawler jobs to the
authenticated user and selected tenant and requiring authentication for job
creation, status, results, and cancellation. The same boundary applies to paid
web search and crawler quota inspection so an anonymous or shared-network
caller cannot consume another principal's allowance. This is the authorization
and quota-boundary decision required by issue #120.

Crawl job creation, status, pages, chunks, chunk search, and cancellation require
an authenticated active account and a live authorized tenant membership. Select
an authorized tenant with `X-Tenant-ID` when the account has multiple memberships.
A job belongs to the combination of the creating user and selected tenant;
other users and other tenants receive the same not-found response as for a
missing job. Idempotency keys and crawl quotas use the same owner boundary.

Jobs created under the former IP-based ownership policy cannot be accessed by
API clients after this change. Submit new jobs under the authenticated policy;
the existing bounded Redis retention removes old records on expiry. Immediate
web search and quota reporting also require authentication; crawl and search
quotas are independently keyed to the authorized user and tenant.

Verify with `uv run pytest tests/unit/features/crawler/api -q`. The tests check
unauthenticated requests, different users in one tenant, and the same user in a
different tenant across job reads and cancellation. Live deployment acceptance
should repeat these cases with provisioned personas and verify membership
revocation through the deployed API.

## Pilot cutover

This changes the active v2 contract: all crawler routes require an access token
and, when needed, an authorized `X-Tenant-ID` selection. Update clients before
the cutover and retry their work under the new identity. Do not run old and new
API instances concurrently: pause new submissions, drain or expire existing
IP-owned jobs and idempotency records, then replace all API instances together.
Legacy IP-owned jobs are not migrated or accessible after cutover.

The old IP alone cannot establish a user or tenant, so automatic reassignment
would give shared-network clients access to each other's jobs. This is a
breaking pilot migration, not a zero-downtime production rollout.
