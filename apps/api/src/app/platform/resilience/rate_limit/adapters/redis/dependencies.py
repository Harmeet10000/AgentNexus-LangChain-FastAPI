"""FastAPI dependency wiring the GCRA throttle to ``request.app.state.redis``.

Identity policy: per-user from validated access-token claims
(keyed ``user:<subject>``), per-IP otherwise, so the limiter works
unchanged on unauthenticated endpoints. The per-IP identity honours
forwarding headers only from configured trusted proxies and otherwise
uses the socket peer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Request

from app.platform.config import get_settings
from app.platform.http.client_ip import resolve_client_ip
from app.platform.resilience.rate_limit.adapters.redis.throttle import RateLimitService

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from app.platform.resilience.rate_limit.application.identity import RateLimitIdentityResolver


def _extract_presented_token(request: Request) -> str | None:
    """Bearer header first, access-token cookie second; None when neither is present."""
    authorization = request.headers.get("authorization")
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            return token
    cookie_token: str | None = request.cookies.get("access_token")
    return cookie_token or None


def _resolve_user_identifier(request: Request) -> str | None:
    """Subject of a valid access token, namespaced, or None when the request carries none.

    Identity resolution is supplied by lifespan composition, never request
    claims. Fail-open: an absent, expired, or malformed token — or a token of
    the wrong type — yields None so the caller falls back to IP keying instead
    of rejecting the request. A rate limiter must not become an auth gate,
    especially on the unauthenticated endpoints that use it.
    """
    raw_token = _extract_presented_token(request)
    if raw_token is None:
        return None
    identity_resolver: RateLimitIdentityResolver | None = getattr(
        request.app.state,
        "rate_limit_identity_resolver",
        None,
    )
    if identity_resolver is None:
        return None
    return identity_resolver(raw_token)


def get_rate_limiter(
    burst: int = 10,
    rate: int = 5,
    period: int = 60,
    *,
    scope: str | None = None,
) -> Callable[[Request], Awaitable[None]]:
    """
    Build a FastAPI dependency that enforces a Redis-backed rate limit.

    Identity is per-user when the request carries a valid access token
    (keyed ``user:<subject>``) and per-IP otherwise, so the limiter works
    unchanged on unauthenticated endpoints. The fallback IP is derived through
    :func:`resolve_client_ip`: forwarding headers are consulted only when the
    direct peer is a configured trusted proxy, otherwise the socket peer is
    used so a spoofed header cannot move a request into another quota bucket.

    Args:
        burst: Maximum burst capacity before requests are throttled.
        rate: Number of tokens refilled per period.
        period: Refill period in seconds.
        scope: Optional independent quota namespace shared by endpoints using it.
    """

    async def rate_limit_dependency(request: Request) -> None:
        redis_client = request.app.state.redis
        forwarded_for = request.headers.get("X-Forwarded-For")
        direct_peer = request.client.host if request.client else "unknown"
        client_ip = resolve_client_ip(
            direct_peer,
            forwarded_for,
            get_settings().FASTAPI_GUARD_TRUSTED_PROXIES,
        )

        identifier = _resolve_user_identifier(request) or client_ip
        if scope is not None:
            identifier = f"{scope}:{identifier}"
        service = RateLimitService(redis_client)
        await service.check_limit(
            identifier=identifier, burst=burst, rate=rate, period_seconds=period
        )

    return rate_limit_dependency
