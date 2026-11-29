"""Outgoing browser-crawler port."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from app.features.crawler.application.contracts import CrawlResult
    from app.features.crawler.application.errors import CrawlerProcessingResult


class WebCrawler(Protocol):
    """Provider-neutral crawl operations required by the application service."""

    @property
    def config(self) -> object: ...

    async def crawl(
        self,
        url: str,
        use_proxy: bool = False,
        bypass_cache: bool = False,
    ) -> CrawlerProcessingResult[CrawlResult]: ...

    async def crawl_recursive(
        self,
        urls: list[str],
        max_depth: int = 1,
        max_pages: int = 10,
        use_proxy: bool = False,
        bypass_cache: bool = False,
    ) -> CrawlerProcessingResult[list[CrawlResult]]: ...
