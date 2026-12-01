"""HTTP contract for owned crawler jobs whose results are not ready."""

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
    ("path", "method"),
    [
        ("/crawler/crawl/crawl-1/pages", "get"),
        ("/crawler/crawl/crawl-1/chunks", "get"),
        ("/crawler/crawl/crawl-1/chunks/search?query=x", "get"),
    ],
)
def test_result_not_ready_response_contract(path: str, method: str) -> None:
    store = CrawlJobStore(FakeRedis(decode_responses=True), ttl_seconds=300)
    asyncio.run(
        store.create(
            crawl_id="crawl-1",
            owner="testclient",
            request_payload=CrawlRequest(url="https://example.com").model_dump(mode="json"),
        )
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_crawler_owner] = lambda: "testclient"
    app.dependency_overrides[get_crawl_job_store] = lambda: store
    with TestClient(app) as client:
        response = getattr(client, method)(path)
    assert response.status_code == 503
    body = response.json()
    assert body["message"] == "Crawler result is not available yet"
    assert body["error"]["code"] == "SERVICE_UNAVAILABLE"
    assert body["error"]["message"] == "Crawler result is not available yet"
    assert body["success"] is False
