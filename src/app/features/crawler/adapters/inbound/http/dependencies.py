"""Crawler feature dependencies."""

from typing import TYPE_CHECKING

from fastapi import Request

from app.features.crawler.adapters.outbound.crawl4ai.crawler import WebCrawler
from app.features.crawler.adapters.outbound.redis.job_store import CrawlJobStore
from app.features.crawler.application.processor import GeminiProcessor
from app.features.crawler.application.service import CrawlerService
from app.platform.messaging import JobBus
from app.platform.resilience.rate_limit import RateLimiter, build_rate_limiter
from app.utils import ServiceUnavailableException

if TYPE_CHECKING:
    from redis.asyncio import Redis


async def get_crawler_service(request: Request) -> CrawlerService:
    """Get crawler service instance with Redis from app.state."""
    redis_client: Redis | None = getattr(request.app.state, "redis", None)
    crawler = WebCrawler(
        redis_client=redis_client,
        browser=getattr(request.app.state, "crawl4ai_crawler", None),
    )
    processor = getattr(request.app.state, "crawler_processor", None)
    if processor is None:
        processor = GeminiProcessor()
    rate_limiter: RateLimiter = await get_rate_limiter(request)
    return CrawlerService(
        crawler=crawler,
        processor=processor,
        rate_limiter=rate_limiter,
        redis_client=redis_client,
    )


async def get_rate_limiter(request: Request) -> RateLimiter:
    """Get rate limiter instance with Redis from app.state."""
    redis_client: Redis | None = getattr(request.app.state, "redis", None)
    return build_rate_limiter(redis_client=redis_client)


async def get_crawl_job_store(request: Request) -> CrawlJobStore:
    """Return the durable job store or fail closed when Redis is unavailable."""
    redis_client: Redis | None = getattr(request.app.state, "redis", None)
    if redis_client is None:
        message = "Durable crawler jobs require Redis"
        raise ServiceUnavailableException(message)
    return CrawlJobStore(redis_client)


def get_job_bus(request: Request) -> JobBus | None:
    """Return the lifespan-owned producer bus when the capability is available."""
    return getattr(request.app.state, "job_bus", None)
