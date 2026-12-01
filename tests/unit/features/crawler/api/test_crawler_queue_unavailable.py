"""HTTP contract for unavailable durable crawler queues."""

from unittest.mock import Mock

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.crawler.adapters.inbound.http import router as crawler_router
from app.features.crawler.adapters.inbound.http.dependencies import (
    get_crawl_job_store,
    get_job_bus,
    get_rate_limiter,
)
from app.features.crawler.adapters.inbound.http.router import get_crawler_owner, router
from app.features.crawler.adapters.outbound.redis.job_store import CrawlJobStore
from app.features.crawler.domain.enums import CrawlJobStatus
from app.utils import ServiceUnavailableException

pytestmark = pytest.mark.unit


class _Store(CrawlJobStore):
    created_id: str | None = None

    async def create(self, **kwargs):
        self.created_id = kwargs["crawl_id"]
        return await super().create(**kwargs)


class _Limiter:
    async def acquire(self, _owner: str, _scope: object) -> tuple[bool, dict[str, object]]:
        return True, {}


class _Bus:
    async def enqueue(self, _job: object) -> None:
        message = "original queue error"
        raise ServiceUnavailableException(message)


@pytest.mark.parametrize("bus_kind", ["missing", "raises"])
def test_create_route_renders_queue_failure_and_marks_job_failed(
    bus_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _Store(FakeRedis(decode_responses=True), ttl_seconds=300)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_crawler_owner] = lambda: "testclient"
    app.dependency_overrides[get_crawl_job_store] = lambda: store
    app.dependency_overrides[get_rate_limiter] = _Limiter
    app.dependency_overrides[get_job_bus] = lambda: None if bus_kind == "missing" else _Bus()
    bound_logger = Mock()
    bound_logger.opt.return_value = bound_logger
    logger_mock = Mock(bind=Mock(return_value=bound_logger))
    monkeypatch.setattr(crawler_router, "logger", logger_mock)
    with TestClient(app) as client:
        response = client.post("/crawler/crawl", json={"url": "https://example.com"})
    expected_message = (
        "Durable crawler workers are unavailable"
        if bus_kind == "missing"
        else "Could not enqueue crawler job"
    )
    assert response.status_code == 503
    body = response.json()
    assert body["success"] is False
    assert body["statusCode"] == 503
    assert body["message"] == expected_message
    assert body["error"]["message"] == expected_message
    assert body["error"]["code"] == "SERVICE_UNAVAILABLE"
    assert "original queue error" not in response.text
    if bus_kind == "raises":
        logger_mock.bind.assert_called_once_with(
            operation="enqueue_crawler_job",
            crawl_id=store.created_id,
            exception_type="ServiceUnavailableException",
        )
        bound_logger.opt.assert_called_once()
        bound_logger.warning.assert_called_once_with("Crawler job enqueue failed")
    assert store.created_id is not None
    import asyncio

    job = asyncio.run(store.get(store.created_id, owner="testclient"))
    assert job is not None
    assert job.status is CrawlJobStatus.FAILED
