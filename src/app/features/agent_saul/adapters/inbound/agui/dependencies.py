"""Reject disabled or cross-origin runs before evaluating session dependencies."""

from fastapi import Request

from app.features.agent_saul.domain.errors import (
    AgentSaulConsoleNotFoundError,
    AgentSaulConsoleOriginError,
)
from app.platform.config import get_settings
from app.platform.http.same_origin import has_same_origin
from app.utils import ForbiddenException, NotFoundException


async def admit_console_origin(request: Request) -> None:
    if not get_settings().AGENT_CONSOLE_ENABLED:
        raise NotFoundException(
            resource="Run endpoint", error_code=AgentSaulConsoleNotFoundError.code
        )
    if not has_same_origin(request) or not request.headers.get("x-agent-console", "").strip():
        raise ForbiddenException(
            detail="A same-origin console request is required",
            error_code=AgentSaulConsoleOriginError.code,
        )


async def admit_console_bootstrap(request: Request) -> None:
    """Gate the identity projection before evaluating authenticated dependencies."""
    if not get_settings().AGENT_CONSOLE_ENABLED:
        raise NotFoundException(
            resource="Console bootstrap", error_code=AgentSaulConsoleNotFoundError.code
        )
    fetch_site = request.headers.get("sec-fetch-site")
    if (
        not request.headers.get("x-agent-console", "").strip()
        or not has_same_origin(request, origin_required=False)
        or (fetch_site is not None and fetch_site != "same-origin")
    ):
        raise ForbiddenException(
            detail="A same-origin console request is required",
            error_code=AgentSaulConsoleOriginError.code,
        )
