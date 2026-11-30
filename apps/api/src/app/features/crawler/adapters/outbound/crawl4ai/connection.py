"""Crawl4AI browser initialization and dependency injection."""

from __future__ import annotations

import os
import pathlib
import sys
from contextlib import suppress
from typing import TYPE_CHECKING

from crawl4ai import AsyncWebCrawler, BrowserConfig
from fastapi.requests import HTTPConnection

from app.features.crawler.adapters.outbound.crawl4ai.config import get_crawler_config
from app.platform.config import get_settings

if TYPE_CHECKING:
    from redis.asyncio import Redis

    from app.features.crawler.adapters.outbound.crawl4ai.config import CrawlerConfig
    from app.features.crawler.adapters.outbound.crawl4ai.crawler import WebCrawler


def _ensure_playwright_platform_override() -> None:
    """Playwright refuses to resolve browsers on Ubuntu > 24.04 (unsupported tag).

    The ubuntu-24.04 build is glibc-forward-compatible, so point the resolver at
    it when no explicit override is set. Only on Linux, only when unset — an
    operator's own override always wins.
    """
    if sys.platform != "linux" or get_settings().PLAYWRIGHT_HOST_PLATFORM_OVERRIDE:
        return
    try:
        version_id = ""
        with pathlib.Path("/etc/os-release").open(encoding="ascii") as release:
            for line in release:
                if line.startswith("VERSION_ID="):
                    version_id = line.split("=", maxsplit=1)[1].strip().strip('"')
                    break
        major = int(version_id.split(".")[0])
    except (OSError, ValueError, IndexError):
        return
    if major > 24:
        os.environ["PLAYWRIGHT_HOST_PLATFORM_OVERRIDE"] = "ubuntu24.04-x64"


_ensure_playwright_platform_override()


async def create_crawl4ai_crawler(*, proxy_url: str | None = None) -> AsyncWebCrawler:
    """Create and start a Crawl4AI browser for lifespan management.

    Uses full CrawlerConfig for consistent BrowserConfig across all paths.

    ``proxy_url`` is the mandatory egress proxy of a worker-owned browser. It
    overrides the optional ``CRAWL4AI_PROXY`` setting, because the worker's
    browser must never be able to reach the public internet without the
    deployment's policy boundary.

    Raises:
        Exception: Propagates any browser-launch error to lifespan caller.
    """

    config: CrawlerConfig = get_crawler_config()
    browser_config = config.to_browser_config()
    if proxy_url is not None:
        # crawl4ai 0.9.x parses the `proxy` key via ProxyConfig.from_string,
        # which requires the URL string — the {"server": ...} dict form is a
        # newer-version convention this build rejects with AttributeError.
        browser_config["proxy"] = proxy_url
    crawler = AsyncWebCrawler(
        config=BrowserConfig(**browser_config),
    )
    await crawler.start()
    return crawler


async def close_crawl4ai_crawler(crawler: AsyncWebCrawler | None) -> None:
    """Close the Crawl4AI browser during lifespan shutdown."""
    if crawler is not None:
        with suppress(Exception):
            await crawler.close()


def get_crawl4ai_crawler(connection: HTTPConnection) -> AsyncWebCrawler | None:
    """Dependency to inject Crawl4AI crawler from lifespan."""
    return getattr(connection.app.state, "crawl4ai_crawler", None)


async def get_crawler(
    redis_client: Redis | None = None,
    browser: AsyncWebCrawler | None = None,
) -> WebCrawler:
    """Get a WebCrawler domain service instance.

    Creates a WebCrawler with optional Redis and an application-owned browser.
    Callers outside a FastAPI lifespan may omit ``browser`` and receive the
    isolated per-operation fallback.
    """
    from app.features.crawler.adapters.outbound.crawl4ai.crawler import (  # noqa: PLC0415 — deferred adapter import breaks the crawler adapter cycle
        WebCrawler,
    )

    return WebCrawler(redis_client=redis_client, browser=browser)
