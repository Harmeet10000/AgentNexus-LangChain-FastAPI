"""Crawler feature API endpoints."""

import asyncio
import ipaddress
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from returns.result import Failure, Success

from app.features.crawler.adapters.inbound.http.dependencies import (
    get_crawl_job_store,
    get_crawler_service,
    get_job_bus,
    get_rate_limiter,
)
from app.features.crawler.adapters.inbound.http.dto import (
    CrawlJobChunkList,
    CrawlJobPageList,
    CrawlJobSearchResponse,
    CrawlRequest,
    RateLimitInfo,
    SearchRequest,
    SearchResponse,
)
from app.features.crawler.adapters.outbound.redis.job_store import CrawlJobStore
from app.features.crawler.application.service import CrawlerService
from app.features.crawler.domain.constants import CRAWLER_PREFIX, CRAWLER_TAG
from app.features.crawler.domain.entities.job import CrawlJob
from app.features.crawler.domain.enums import CrawlJobStatus
from app.features.crawler.domain.errors import (
    CrawlerJobNotFoundError,
    CrawlerQueueUnavailableError,
    CrawlerResult,
    CrawlerResultNotReadyError,
)
from app.platform.config import get_settings
from app.platform.http.result.render import APIResponse, http_response, render_result
from app.platform.messaging import JobBus
from app.platform.messaging.catalog import JOB_CATALOG
from app.platform.messaging.names import CRAWLER_CRAWL
from app.platform.messaging.payloads import CrawlerJobPayload
from app.platform.observability.logging import logger
from app.platform.resilience.rate_limit import RateLimiter, RateLimitScope
from app.utils import (
    ServiceUnavailableException,
    TooManyRequestsException,
)

router = APIRouter(prefix=CRAWLER_PREFIX, tags=[CRAWLER_TAG])

#: Terminal crawl states: cancelling one is a no-op the store answers with
#: the unchanged job, so the response must report the truthful status.
_TERMINAL_CRAWL_STATUSES = frozenset(
    {
        CrawlJobStatus.COMPLETED,
        CrawlJobStatus.PARTIAL,
        CrawlJobStatus.FAILED,
        CrawlJobStatus.CANCELLED,
    }
)


def get_client_identifier(request: Request) -> str:
    """Use the configured trusted-proxy chain for ownership and rate limiting."""
    forwarded = request.headers.get("X-Forwarded-For")
    trusted_proxies = get_settings().FASTAPI_GUARD_TRUSTED_PROXIES
    client_host = request.client.host if request.client else "unknown"
    if forwarded and _is_trusted_proxy(client_host, trusted_proxies):
        for candidate in reversed([part.strip() for part in forwarded.split(",") if part.strip()]):
            if _is_trusted_proxy(candidate, trusted_proxies):
                continue
            try:
                ipaddress.ip_address(candidate)
            except ValueError:
                continue
            return candidate
    return client_host


def _is_trusted_proxy(host: str, trusted_proxies: list[str]) -> bool:
    try:
        address: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(host)
    except ValueError:
        return False
    for configured in trusted_proxies:
        try:
            if address in ipaddress.ip_network(configured, strict=False):
                return True
        except ValueError:
            if host == configured:
                return True
    return False


async def _owner_job(
    request: Request, crawl_id: str, store: CrawlJobStore
) -> CrawlerResult[CrawlJob]:
    job = await store.get(crawl_id, owner=get_client_identifier(request))
    if job is None:
        return Failure(CrawlerJobNotFoundError(message="Crawl job not found"))
    return Success(job)


@router.post(path="/crawl")
async def crawl_url(  # noqa: PLR0917
    request_data: CrawlRequest,
    request: Request,
    response: Response,
    rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    job_store: Annotated[CrawlJobStore, Depends(get_crawl_job_store)],
    job_bus: Annotated[JobBus | None, Depends(get_job_bus)],
    idempotency_key: Annotated[str | None, Header(max_length=128)] = None,
) -> APIResponse[CrawlJob] | APIResponse[Any]:
    """Create a durable crawl job; execution always happens in a Celery worker."""
    owner = get_client_identifier(request)
    is_allowed, rate_info = await rate_limiter.acquire(owner, RateLimitScope.CRAWL)
    if not is_allowed:
        raise TooManyRequestsException(
            detail=rate_info.get("error") or "Rate limit exceeded",
            data={"retry_after": rate_info.get("retry_after")},
        )

    crawl_id = uuid4().hex
    payload = request_data.model_dump(mode="json")
    job, created = await job_store.create(
        crawl_id=crawl_id,
        owner=owner,
        request_payload=payload,
        idempotency_key=idempotency_key,
    )
    if created:
        if job_bus is None:
            await job_store.mark_failed(job.crawl_id, "Celery is unavailable")
            failure = Failure(
                CrawlerQueueUnavailableError(message="Durable crawler workers are unavailable")
            )
            return render_result(failure, response)
        try:
            typed_job = JOB_CATALOG[CRAWLER_CRAWL].prepare(
                CrawlerJobPayload(crawl_id=job.crawl_id, request_payload=payload)
            )
            receipt = await job_bus.enqueue(typed_job)
            await job_store.attach_task_id(job.crawl_id, receipt.task_id)
        except ServiceUnavailableException as exc:
            logger.bind(
                operation="enqueue_crawler_job",
                crawl_id=job.crawl_id,
                exception_type=type(exc).__name__,
            ).opt(exception=exc).warning("Crawler job enqueue failed")
            message = "Could not enqueue crawler job"
            await job_store.mark_failed(job.crawl_id, message)
            failure = Failure(CrawlerQueueUnavailableError(message=message))
            return render_result(failure, response)
    response.status_code = 202
    return http_response(message="Crawler job accepted", data=job, status_code=202)


@router.get(path="/crawl/{crawl_id}")
async def crawl_status(
    request: Request,
    response: Response,
    crawl_id: str,
    store: Annotated[CrawlJobStore, Depends(get_crawl_job_store)],
) -> APIResponse[CrawlJob]:
    result = await _owner_job(request, crawl_id, store)
    if isinstance(result, Failure):
        return render_result(result, response)
    return http_response(message="Crawler job status", data=result.unwrap())


@router.get(path="/crawl/{crawl_id}/pages")
async def crawl_pages(  # noqa: PLR0917
    request: Request,
    response: Response,
    crawl_id: str,
    store: Annotated[CrawlJobStore, Depends(get_crawl_job_store)],
    cursor: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=20)] = 10,
) -> APIResponse[CrawlJobPageList] | APIResponse[Any]:
    owner_result = await _owner_job(request, crawl_id, store)
    if isinstance(owner_result, Failure):
        failure: CrawlerResult[CrawlJobPageList] = Failure(owner_result.failure())
        return render_result(failure, response)
    result = await store.pages(
        crawl_id, owner=get_client_identifier(request), cursor=cursor, limit=limit
    )
    if result is None:
        failure = Failure(CrawlerResultNotReadyError(message="Crawler result is not available yet"))
        return render_result(failure, response)
    return http_response(message="Crawler pages", data=result)


@router.get(path="/crawl/{crawl_id}/chunks")
async def crawl_chunks(  # noqa: PLR0917
    request: Request,
    response: Response,
    crawl_id: str,
    store: Annotated[CrawlJobStore, Depends(get_crawl_job_store)],
    cursor: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> APIResponse[CrawlJobChunkList] | APIResponse[Any]:
    owner_result = await _owner_job(request, crawl_id, store)
    if isinstance(owner_result, Failure):
        failure: CrawlerResult[CrawlJobChunkList] = Failure(owner_result.failure())
        return render_result(failure, response)
    chunk_result = await store.chunks(
        crawl_id, owner=get_client_identifier(request), cursor=cursor, limit=limit
    )
    if chunk_result is None:
        failure = Failure(CrawlerResultNotReadyError(message="Crawler result is not available yet"))
        return render_result(failure, response)
    items, next_cursor = chunk_result
    return http_response(
        message="Crawler chunks",
        data=CrawlJobChunkList(crawl_id=crawl_id, items=items, next_cursor=next_cursor),
    )


@router.get(path="/crawl/{crawl_id}/chunks/search")
async def crawl_search_chunks(  # noqa: PLR0917
    request: Request,
    response: Response,
    crawl_id: str,
    store: Annotated[CrawlJobStore, Depends(get_crawl_job_store)],
    query: Annotated[str, Query(min_length=1, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> APIResponse[CrawlJobSearchResponse] | APIResponse[Any]:
    owner_result = await _owner_job(request, crawl_id, store)
    if isinstance(owner_result, Failure):
        failure: CrawlerResult[CrawlJobSearchResponse] = Failure(owner_result.failure())
        return render_result(failure, response)
    result = await store.search_chunks(
        crawl_id, owner=get_client_identifier(request), query=query, limit=limit
    )
    if result is None:
        failure = Failure(CrawlerResultNotReadyError(message="Crawler result is not available yet"))
        return render_result(failure, response)
    return http_response(message="Crawler chunk search", data=result)


@router.post(path="/crawl/{crawl_id}/cancel")
async def cancel_crawl(
    request: Request,
    crawl_id: str,
    store: Annotated[CrawlJobStore, Depends(get_crawl_job_store)],
    response: Response,
) -> APIResponse[CrawlJob] | APIResponse[Any]:
    result = await store.request_cancel(crawl_id, owner=get_client_identifier(request))
    if result is None:
        failure = Failure(CrawlerJobNotFoundError(message="Crawl job not found"))
        return render_result(failure, response)
    if result.status in _TERMINAL_CRAWL_STATUSES:
        # Truthful state, not an accept (sweep 2026-11-15: cancelling an
        # already-FAILED crawl answered "Crawler cancellation requested").
        # The store's contract is idempotent — a terminal job is returned
        # unchanged, no cancel flag is set — so the response must say the
        # job already finished, and revoking its task is pointless.
        return http_response(
            message=f"Crawl job already finished with status {result.status.value}",
            data=result,
        )
    task_id = await store.task_id(crawl_id, owner=get_client_identifier(request))
    celery = getattr(request.app.state, "celery", None)
    if task_id and celery is not None:
        await asyncio.to_thread(celery.control.revoke, task_id, terminate=False)
    return http_response(message="Crawler cancellation requested", data=result)


@router.get(path="/search")
async def search_web(
    request: Request,
    response: Response,
    service: Annotated[CrawlerService, Depends(get_crawler_service)],
    rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    query: Annotated[str, Query(min_length=1, max_length=500)],
    *,
    max_results: Annotated[int, Query(ge=1, le=20)] = 10,
    include_answer: bool = True,
) -> APIResponse[SearchResponse]:
    """Search remains an immediate Tavily operation for LLM/tool use."""
    owner = get_client_identifier(request)
    is_allowed, rate_info = await rate_limiter.acquire(owner, RateLimitScope.SEARCH)
    if not is_allowed:
        raise TooManyRequestsException(
            detail=rate_info.get("error") or "Rate limit exceeded",
            data={"retry_after": rate_info.get("retry_after")},
        )
    result = await service.search(
        SearchRequest(query=query, max_results=max_results, include_answer=include_answer)
    )
    return render_result(result, response, message="Search completed")


@router.get(path="/rate-limit")
async def get_rate_limit_info(
    request: Request,
    rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
) -> RateLimitInfo:
    owner = get_client_identifier(request)
    crawl_remaining = await rate_limiter.get_remaining(owner, RateLimitScope.CRAWL)
    search_remaining = await rate_limiter.get_remaining(owner, RateLimitScope.SEARCH)
    return RateLimitInfo(
        remaining_minute=min(
            crawl_remaining["remaining_minute"], search_remaining["remaining_minute"]
        ),
        remaining_hour=min(crawl_remaining["remaining_hour"], search_remaining["remaining_hour"]),
    )
