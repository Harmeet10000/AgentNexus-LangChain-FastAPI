"""Crawler routes treat the resolved owner as an opaque authorization boundary."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.crawler.adapters.inbound.http.router import get_crawler_owner, router


def _fixture_authorization(*, tenant_slot: str, user_slot: str) -> SimpleNamespace:
    """Return process-local coordinates that cannot authenticate to any service."""
    return SimpleNamespace(
        tenant_id=f"fixture-tenant-{tenant_slot}",
        user_id=f"fixture-user-{user_slot}",
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/crawler/crawl"),
        ("get", "/crawler/search?query=x"),
        ("get", "/crawler/rate-limit"),
        ("get", "/crawler/crawl/id"),
        ("get", "/crawler/crawl/id/pages"),
        ("get", "/crawler/crawl/id/chunks"),
        ("get", "/crawler/crawl/id/chunks/search?query=x"),
        ("post", "/crawler/crawl/id/cancel"),
    ],
)
def test_job_endpoints_require_authentication(method: str, path: str) -> None:
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.request(method, path, json={"url": "https://example.com"})
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("request_context", "separation_dimension"),
    [
        (_fixture_authorization(tenant_slot="one", user_slot="other"), "user"),
        (_fixture_authorization(tenant_slot="other", user_slot="one"), "tenant"),
    ],
)
@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("get", ""),
        ("get", "/pages"),
        ("get", "/chunks"),
        ("get", "/chunks/search?query=x"),
        ("post", "/cancel"),
    ],
)
def test_foreign_user_or_tenant_cannot_access_job(
    method: str,
    suffix: str,
    request_context: SimpleNamespace,
    separation_dimension: str,
) -> None:
    import asyncio

    from fakeredis.aioredis import FakeRedis

    from app.features.auth.adapters.inbound.http.dependencies import (
        get_current_authorization_context,
    )
    from app.features.crawler.adapters.inbound.http.dependencies import get_crawl_job_store
    from app.features.crawler.adapters.outbound.redis.job_store import CrawlJobStore

    store = CrawlJobStore(FakeRedis(decode_responses=True), ttl_seconds=300)
    record_context = _fixture_authorization(tenant_slot="one", user_slot="one")
    record_owner = get_crawler_owner(record_context)  # type: ignore[arg-type]
    assert record_owner != get_crawler_owner(request_context)  # type: ignore[arg-type]
    asyncio.run(
        store.create(
            crawl_id="owned",
            owner=record_owner,
            request_payload={"url": "https://example.com"},
        )
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_crawl_job_store] = lambda: store
    app.dependency_overrides[get_current_authorization_context] = lambda: request_context
    with TestClient(app) as client:
        response = client.request(method, "/crawler/crawl/owned" + suffix)
    assert response.status_code == 404, separation_dimension
