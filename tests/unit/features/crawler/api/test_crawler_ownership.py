"""The crawler owner key must bind both live tenant and user authority."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.crawler.adapters.inbound.http.router import get_crawler_owner, router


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


def test_owner_key_is_scoped_to_both_user_and_tenant() -> None:
    def key(tenant: str, user: str) -> str:
        return get_crawler_owner(SimpleNamespace(tenant_id=tenant, user_id=user))  # type: ignore[arg-type]

    original = key("tenant-a", "user-a")
    assert original == key("tenant-a", "user-a")
    assert original != key("tenant-a", "user-b")
    assert original != key("tenant-b", "user-a")
    assert key("a:b", "c") != key("a", "b:c")


@pytest.mark.parametrize(
    ("other_tenant", "other_user"), [("tenant-a", "user-b"), ("tenant-b", "user-a")]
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
    method: str, suffix: str, other_tenant: str, other_user: str
) -> None:
    import asyncio

    from fakeredis.aioredis import FakeRedis

    from app.features.auth.adapters.inbound.http.dependencies import (
        get_current_authorization_context,
    )
    from app.features.crawler.adapters.inbound.http.dependencies import get_crawl_job_store
    from app.features.crawler.adapters.outbound.redis.job_store import CrawlJobStore

    store = CrawlJobStore(FakeRedis(decode_responses=True), ttl_seconds=300)
    owner = get_crawler_owner(SimpleNamespace(tenant_id="tenant-a", user_id="user-a"))  # type: ignore[arg-type]
    asyncio.run(
        store.create(crawl_id="owned", owner=owner, request_payload={"url": "https://example.com"})
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_crawl_job_store] = lambda: store
    app.dependency_overrides[get_current_authorization_context] = lambda: SimpleNamespace(
        tenant_id=other_tenant, user_id=other_user
    )
    with TestClient(app) as client:
        response = client.request(method, "/crawler/crawl/owned" + suffix)
    assert response.status_code == 404
