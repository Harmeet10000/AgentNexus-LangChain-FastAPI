"""Crawler feature typed errors."""

from enum import StrEnum
from typing import ClassVar

from returns.result import Result

from app.kernel.errors import ErrorKind, FeatureError


class CrawlerCode(StrEnum):
    INVALID_SEARCH = "CRAWLER_INVALID_SEARCH"
    SEARCH_UNAVAILABLE = "CRAWLER_SEARCH_UNAVAILABLE"
    CRAWL_UNAVAILABLE = "CRAWLER_CRAWL_UNAVAILABLE"
    JOB_NOT_FOUND = "NOT_FOUND"
    RESULT_NOT_READY = "SERVICE_UNAVAILABLE"
    QUEUE_UNAVAILABLE = "SERVICE_UNAVAILABLE"


class CrawlerValidationError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.VALIDATION
    code: ClassVar[StrEnum] = CrawlerCode.INVALID_SEARCH


class CrawlerSearchError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.EXTERNAL_SERVICE
    code: ClassVar[StrEnum] = CrawlerCode.SEARCH_UNAVAILABLE
    retryable: ClassVar[bool] = True


class CrawlerCrawlError(FeatureError):
    """The crawl provider could not complete the requested crawl."""

    kind: ClassVar[ErrorKind] = ErrorKind.EXTERNAL_SERVICE
    code: ClassVar[StrEnum] = CrawlerCode.CRAWL_UNAVAILABLE
    retryable: ClassVar[bool] = True


class CrawlerResultNotReadyError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.INFRASTRUCTURE
    code: ClassVar[StrEnum] = CrawlerCode.RESULT_NOT_READY
    retryable: ClassVar[bool] = True


class CrawlerQueueUnavailableError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.INFRASTRUCTURE
    code: ClassVar[StrEnum] = CrawlerCode.QUEUE_UNAVAILABLE
    retryable: ClassVar[bool] = True


class CrawlerJobNotFoundError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.NOT_FOUND
    code: ClassVar[StrEnum] = CrawlerCode.JOB_NOT_FOUND


type CrawlerError = (
    CrawlerValidationError
    | CrawlerSearchError
    | CrawlerCrawlError
    | CrawlerJobNotFoundError
    | CrawlerResultNotReadyError
    | CrawlerQueueUnavailableError
)
type CrawlerResult[T] = Result[T, CrawlerError]
