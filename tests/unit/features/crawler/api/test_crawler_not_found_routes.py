"""Crawler job routes do not disclose whether a job is absent or foreign-owned."""

import asyncio

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.crawler.adapters.inbound.http.dependencies import get_crawl_job_store
from app.features.crawler.adapters.inbound.http.dto import CrawlRequest
from app.features.crawler.adapters.inbound.http.router import get_crawler_owner, router
from app.features.crawler.adapters.outbound.redis.job_store import CrawlJobStore

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "path",
    [
        "/crawler/crawl/{id}",
        "/crawler/crawl/{id}/pages",
        "/crawler/crawl/{id}/chunks",
        "/crawler/crawl/{id}/chunks/search?query=x",
    ],
)
def test_read_routes_return_indistinguishable_not_found(path: str) -> None:
    store = CrawlJobStore(FakeRedis(decode_responses=True), ttl_seconds=300)
    asyncio.run(
        store.create(
            crawl_id="foreign",
            owner="not-the-test-client",
            request_payload=CrawlRequest(url="https://example.com").model_dump(mode="json"),
        )
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_crawler_owner] = lambda: "testclient"
    app.dependency_overrides[get_crawl_job_store] = lambda: store
    with TestClient(app) as client:
        absent = client.get(path.format(id="missing"))
        foreign = client.get(path.format(id="foreign"))
    for response in (absent, foreign):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "NOT_FOUND"
        assert response.json()["message"] == "Crawl job not found"
        assert response.json()["error"]["message"] == "Crawl job not found"
    assert absent.json() == foreign.json()


def test_cancel_returns_indistinguishable_not_found_for_absent_and_foreign() -> None:
    store = CrawlJobStore(FakeRedis(decode_responses=True), ttl_seconds=300)
    asyncio.run(
        store.create(
            crawl_id="foreign",
            owner="not-the-test-client",
            request_payload=CrawlRequest(url="https://example.com").model_dump(mode="json"),
        )
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_crawler_owner] = lambda: "testclient"
    app.dependency_overrides[get_crawl_job_store] = lambda: store
    with TestClient(app) as client:
        absent = client.post("/crawler/crawl/missing/cancel")
        foreign = client.post("/crawler/crawl/foreign/cancel")
    for response in (absent, foreign):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "NOT_FOUND"
        assert response.json()["message"] == "Crawl job not found"
        assert response.json()["error"]["message"] == "Crawl job not found"
    assert absent.json() == foreign.json()
