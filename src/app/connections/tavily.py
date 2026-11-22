"""Tavily search client initialization and dependency injection."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import TYPE_CHECKING

import httpx
from fastapi.requests import HTTPConnection

from app.platform.config import get_settings

if TYPE_CHECKING:
    from app.platform.config.settings import Settings


from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict
from returns.result import Failure, Result, Success

from app.kernel.errors import ErrorKind, FeatureError
from app.platform.observability.logging import logger


def _build_tavily_http_client() -> httpx.AsyncClient:
    """Create a standalone Tavily HTTP client from settings."""
    settings: Settings = get_settings()
    return httpx.AsyncClient(
        base_url=settings.TAVILY_BASE_URL.rstrip("/"),
        timeout=httpx.Timeout(settings.TAVILY_TIMEOUT_SECONDS),
        http2=True,
        limits=httpx.Limits(
            max_connections=20,
            max_keepalive_connections=5,
            keepalive_expiry=180.0,
        ),
        headers={
            "User-Agent": f"{settings.APP_NAME}/1.0",
        },
    )


@cache
def get_worker_tavily_http_client() -> httpx.AsyncClient:
    """Return the worker-scoped Tavily HTTP client.

    Non-request runtimes (Celery tasks, agent tool calls reached outside a
    request) have no lifespan, so this process-scoped client is theirs alone:
    whoever owns the worker process owns its lifecycle. The web lifespan must
    NEVER touch it — it creates and closes its own client via
    :func:`create_tavily_http_client`. Sharing one object across both owners
    is exactly the double-ownership bug this split exists to prevent.
    """
    return _build_tavily_http_client()


def get_tavily_http_client(connection: HTTPConnection) -> httpx.AsyncClient:
    """Dependency to inject Tavily HTTP client from request lifespan."""
    return connection.app.state.tavily_http_client


async def create_tavily_http_client() -> httpx.AsyncClient:
    """Create a fresh Tavily HTTP client owned by the FastAPI lifespan.

    Deliberately NOT the worker-scoped cached client: the lifespan closes
    what it creates at shutdown, and handing it the cached object while the
    cache kept serving the same reference meant every post-shutdown fallback
    read a closed client.
    """
    return _build_tavily_http_client()


async def close_tavily_http_client(client: httpx.AsyncClient) -> None:
    """Close the Tavily HTTP client during lifespan shutdown."""
    await client.aclose()


# ── Service adaptation (merged from shared/services/tavily.py) ──


class SearchResult(BaseModel):
    """Normalized Tavily search result."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    url: str
    title: str
    content: str
    score: float
    published_date: str | None = None
    raw_content: str | None = None


class SearchResponse(BaseModel):
    """Normalized Tavily search response."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    query: str
    results: list[SearchResult]
    answer: str | None = None
    total_results: int


def _validate_search_inputs(query: str, max_results: int, topic: str) -> TavilyResult[None]:
    """Validate search inputs.

    Args:
        query: The search query string
        max_results: Maximum number of results requested
        topic: Search topic category

    Raises:
        ValidationException: If inputs are invalid
    """
    settings = get_settings()
    if not settings.TAVILY_API_KEY.get_secret_value():
        return Failure(TavilyValidationError(message="Tavily API key not configured"))
    if not query.strip():
        return Failure(TavilyValidationError(message="Search query is required"))
    if max_results < 1:
        return Failure(TavilyValidationError(message="max_results must be greater than 0"))
    if topic not in {"general", "news", "finance"}:
        return Failure(
            TavilyValidationError(message="topic must be one of: general, news, finance")
        )
    return Success(None)


def _read_string(data: Mapping[str, object], key: str) -> str:
    """Read a required string from a mapping."""
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _read_optional_string(data: Mapping[str, object], key: str) -> str | None:
    """Read an optional string from a mapping."""
    value = data.get(key)
    return value if isinstance(value, str) else None


def _read_float(data: Mapping[str, object], key: str) -> float:
    """Read a float from a mapping."""
    value = data.get(key)
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def _build_search_result(result: Mapping[str, object]) -> SearchResult:
    """Build a SearchResult from API response data."""
    return SearchResult(
        url=_read_string(result, "url"),
        title=_read_string(result, "title"),
        content=_read_string(result, "content"),
        score=_read_float(result, "score"),
        published_date=_read_optional_string(result, "published_date"),
        raw_content=_read_optional_string(result, "raw_content"),
    )


class TavilyCode(StrEnum):
    INVALID_INPUT = "TAVILY_INVALID_INPUT"
    REQUEST_FAILED = "TAVILY_REQUEST_FAILED"
    INVALID_RESPONSE = "TAVILY_INVALID_RESPONSE"


class TavilyValidationError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.VALIDATION
    code: ClassVar[TavilyCode] = TavilyCode.INVALID_INPUT


class TavilyExternalError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.EXTERNAL_SERVICE
    code: ClassVar[TavilyCode] = TavilyCode.REQUEST_FAILED
    retryable: ClassVar[bool] = True


class TavilyInvalidResponseError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.EXTERNAL_SERVICE
    code: ClassVar[TavilyCode] = TavilyCode.INVALID_RESPONSE


type TavilyError = TavilyValidationError | TavilyExternalError | TavilyInvalidResponseError
type TavilyResult[T] = Result[T, TavilyError]


async def search(
    query: str,
    max_results: int = 10,
    topic: str = "general",
    *,
    include_answer: bool = True,
    include_raw_content: bool = False,
    include_images: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> TavilyResult[SearchResponse]:
    """Search the web using Tavily.

    Args:
        query: The search query
        max_results: Maximum number of results (capped by TAVILY_MAX_RESULTS_LIMIT)
        topic: Search topic category: "general", "news", or "finance"
        include_answer: Whether to include an answer in the response
        include_raw_content: Whether to include raw page content
        include_images: Whether to include images from results
        http_client: Optional HTTPX client (uses the worker-scoped client if not provided)

    Returns:
        SearchResponse containing results and metadata

    Raises:
        ValidationException: If inputs are invalid or API key not configured
        ExternalServiceException: If Tavily API request fails
    """
    settings = get_settings()
    validation = _validate_search_inputs(query=query, max_results=max_results, topic=topic)
    if isinstance(validation, Failure):
        return validation

    payload = {
        "api_key": settings.TAVILY_API_KEY.get_secret_value(),
        "query": query,
        "max_results": min(max_results, settings.TAVILY_MAX_RESULTS_LIMIT),
        "topic": topic,
        "include_answer": include_answer,
        "include_raw_content": include_raw_content,
        "include_images": include_images,
        "search_depth": "basic",
    }

    log = logger.bind(
        service="tavily",
        query=query,
        max_results=payload["max_results"],
        include_answer=include_answer,
        topic=topic,
    )
    log.info("Executing Tavily search")

    if http_client is None:
        http_client = get_worker_tavily_http_client()

    request_url = "/search"
    try:
        response = await http_client.post(request_url, json=payload)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        exc.add_note(f"operation=tavily_search, query={query}")
        log.bind(status_code=exc.response.status_code).warning("Tavily returned an error response")
        return Failure(
            TavilyExternalError(
                message=f"Tavily returned HTTP {exc.response.status_code}",
                details={
                    "status_code": exc.response.status_code,
                    "notes": list(getattr(exc, "__notes__", [])),
                },
            )
        )
    except httpx.TimeoutException as exc:
        exc.add_note(f"operation=tavily_search, query={query}")
        log.warning("Tavily request timed out")
        return Failure(
            TavilyExternalError(
                message="Tavily request timed out",
                details={"notes": list(getattr(exc, "__notes__", []))},
            )
        )
    except httpx.HTTPError as exc:
        exc.add_note(f"operation=tavily_search, query={query}")
        log.bind(error=str(exc)).warning("Tavily request failed")
        return Failure(
            TavilyExternalError(
                message="Tavily network request failed",
                details={"notes": list(getattr(exc, "__notes__", []))},
            )
        )

    try:
        data = response.json()
    except ValueError:
        log.warning("Tavily returned a non-JSON response payload")
        return Failure(TavilyInvalidResponseError(message="Tavily returned invalid payload"))
    if not isinstance(data, Mapping):
        log.warning("Tavily returned an invalid response payload")
        return Failure(TavilyInvalidResponseError(message="Tavily returned invalid payload"))

    results = [
        _build_search_result(result)
        for result in data.get("results", [])
        if isinstance(result, Mapping)
    ]

    log.bind(returned_results=len(results)).info("Tavily search completed")
    return Success(
        SearchResponse(
            query=query,
            results=results,
            answer=_read_optional_string(data, "answer"),
            total_results=len(results),
        )
    )


class _TavilyClient:
    @staticmethod
    async def search(
        query: str, max_results: int = 10, include_answer: bool = True
    ) -> TavilyResult[SearchResponse]:
        return await search(query=query, max_results=max_results, include_answer=include_answer)


_tavily_client: _TavilyClient | None = None


async def get_tavily_client() -> _TavilyClient:
    global _tavily_client  # noqa: PLW0603
    if _tavily_client is None:
        _tavily_client = _TavilyClient()
    return _tavily_client


async def get_context(
    query: str,
    max_results: int = 5,
    http_client: httpx.AsyncClient | None = None,
) -> TavilyResult[str]:
    """Build a plain-text context block from Tavily results.

    Args:
        query: The search query
        max_results: Maximum number of results to include
        http_client: Optional HTTPX client (uses the worker-scoped client if not provided)

    Returns:
        Plain-text context combining search answer and top results
    """
    result: TavilyResult[SearchResponse] = await search(
        query=query,
        max_results=max_results,
        include_answer=True,
        http_client=http_client,
    )

    if isinstance(result, Failure):
        return result
    response = result.unwrap()
    context_parts: list[str] = []
    if response.answer:
        context_parts.append(f"Answer: {response.answer}")

    context_parts.extend(
        (f"Source: {result.title}\nURL: {result.url}\nContent: {result.content}")
        for result in response.results[:max_results]
    )

    return Success("\n\n".join(context_parts))
