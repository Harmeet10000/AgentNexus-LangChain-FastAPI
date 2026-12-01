# Crawler job authorization

Crawl job creation, status, pages, chunks, chunk search, and cancellation require
an authenticated active account and a live authorized tenant membership. Select
an authorized tenant with `X-Tenant-ID` when the account has multiple memberships.
A job belongs to the combination of the creating user and selected tenant;
other users and other tenants receive the same not-found response as for a
missing job. Idempotency keys and crawl quotas use the same owner boundary.

Jobs created under the former IP-based ownership policy cannot be accessed by
API clients after this change. Submit new jobs under the authenticated policy;
the existing bounded Redis retention removes old records on expiry. Immediate
web search retains its IP-based quota. The authenticated rate-limit endpoint reports
the current principal's crawl quota and the client IP's search quota.

Verify with `uv run pytest tests/unit/features/crawler/api -q`. The tests check
unauthenticated requests, different users in one tenant, and the same user in a
different tenant across job reads and cancellation. Live deployment acceptance
should repeat these cases with provisioned personas and verify membership
revocation through the deployed API.
