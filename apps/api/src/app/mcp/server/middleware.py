from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware
from returns.result import Failure
from starlette.middleware import Middleware

from app.features.auth.adapters.outbound.security.tokens import decode_token
from app.features.auth.domain.errors import AuthInfrastructureError
from app.platform.config import get_settings
from app.platform.observability.logging import logger
from app.platform.resilience.rate_limit import RateLimitService
from app.utils import UnauthorizedException

_ACCESS_TOKEN_TYPE = "access"  # noqa: S105 — JWT type discriminator, not a credential

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Any


async def _send_json_response(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    *,
    status_code: int,
    payload: dict[str, Any],
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload).encode("utf-8")
    response_headers = [(b"content-type", b"application/json")]
    if headers:
        response_headers.extend(headers)
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": response_headers,
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class MCPAuthMiddleware:
    def __init__(
        self,
        app: Any,
        enabled: bool = True,
        session_token_repo_getter: Callable[[], Any] | None = None,
    ) -> None:
        self.app = app
        self.enabled = enabled
        self._session_token_repo_getter = session_token_repo_getter

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if not self.enabled or scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            # Auth-enabled MCP is HTTP-only; never pass other transports through.
            await send({"type": "websocket.close", "code": 4401})
            return

        authorization = ""
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization":
                authorization = value.decode()
                break

        if not authorization.startswith("Bearer "):
            exc = UnauthorizedException("Missing bearer token for MCP endpoint")
            await _send_json_response(
                send,
                status_code=exc.status_code,
                payload={"detail": exc.detail},
                headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        token = authorization.removeprefix("Bearer ").strip()

        try:
            claims = decode_token(token)
        except UnauthorizedException as exc:
            await _send_json_response(
                send,
                status_code=exc.status_code,
                payload={"detail": exc.detail},
                headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        # A refresh token must never authenticate as an access token, and
        # stateless (sid=None) impersonation tokens are not MCP credentials.
        if claims.token_type != _ACCESS_TOKEN_TYPE or claims.sid is None:
            exc = UnauthorizedException("Expected a session-bound access token")
            await _send_json_response(
                send,
                status_code=exc.status_code,
                payload={"detail": exc.detail},
                headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        # Fail closed: without a wired session repo there is no revocation
        # check, so an enabled middleware must not authenticate anything.
        session, store_unavailable = await self._load_session(claims.sid)
        if store_unavailable:
            await _send_json_response(
                send,
                status_code=503,
                payload={"detail": "Session store unavailable"},
            )
            return
        if (
            session is None
            or session.user_id != claims.sub
            or session.expires_at <= datetime.now(UTC)
            or claims.authz_revision is None
            or session.authz_revision != claims.authz_revision
        ):
            exc = UnauthorizedException("Session expired or revoked")
            await _send_json_response(
                send,
                status_code=exc.status_code,
                payload={"detail": exc.detail},
                headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        state = scope.setdefault("state", {})
        state["mcp_claims"] = claims
        state["mcp_subject"] = claims.sub
        await self.app(scope, receive, send)

    async def _load_session(self, sid: str) -> tuple[Any | None, bool]:
        """Return (session, store_unavailable); fail closed on store outage.

        Mirrors the HTTP revocation gate: the repository returns
        ``Failure(AuthInfrastructureError)`` for Redis errors instead of
        raising, and an outage is 503 — never disguised as "revoked".
        A non-infrastructure failure yields ``(None, False)`` (no session).
        """
        try:
            token_repo = (
                self._session_token_repo_getter() if self._session_token_repo_getter else None
            )
        except Exception as exc:  # noqa: BLE001 — store failure closes auth, never opens it
            exc.add_note("operation=session_repo_getter")
            logger.bind(operation="session_repo_getter").exception("MCP session store unavailable")
            return None, True
        if token_repo is None:
            return None, True
        try:
            session_result = await token_repo.get_session(sid)
        except Exception as exc:  # noqa: BLE001 — store failure closes auth, never opens it
            exc.add_note("operation=get_session")
            logger.bind(operation="get_session").exception("MCP session store unavailable")
            return None, True
        if isinstance(session_result, Failure):
            if isinstance(session_result.failure(), AuthInfrastructureError):
                return None, True
            return None, False
        return session_result.unwrap(), False


class MCPRateLimitMiddleware:
    def __init__(
        self,
        app: Any,
        redis_getter: Callable[[], Any | None],
        *,
        burst: int,
        rate: int,
        period_seconds: int,
    ) -> None:
        self.app = app
        self.redis_getter = redis_getter
        self.burst = burst
        self.rate = rate
        self.period_seconds = period_seconds

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        redis = self.redis_getter()
        if redis is None:
            await self.app(scope, receive, send)
            return

        subject = scope.get("state", {}).get("mcp_subject") or _client_ip(scope)
        path = scope.get("path", "/mcp")
        key = f"mcp:{subject}:{path}"

        try:
            await RateLimitService(redis).check_limit(
                identifier=key,
                burst=self.burst,
                rate=self.rate,
                period_seconds=self.period_seconds,
            )
        except Exception as exc:  # noqa: BLE001 — rate limit check, must not crash request
            exc.add_note(f"identifier={key}, operation=rate_limit_check")
            status_code = getattr(exc, "status_code", 429)
            payload = getattr(exc, "detail", {"message": "Rate limit exceeded"})
            if not isinstance(payload, dict):
                payload = {"message": str(payload)}
            await _send_json_response(send, status_code=status_code, payload={"detail": payload})
            return

        await self.app(scope, receive, send)


def _client_ip(scope: dict[str, Any]) -> str:
    client = scope.get("client")
    if not client:
        return "unknown"
    return str(client[0])


def build_mcp_http_middleware(parent_app: Any | None) -> list[Middleware]:
    settings = get_settings()
    if parent_app is None and settings.MCP_REQUIRE_AUTH:
        # Auth needs the parent app's session store (app.state.redis); a
        # parentless build could only 503 every request. Fail fast instead.
        message = (
            "parent_app is required when MCP_REQUIRE_AUTH is enabled: "
            "the session store is read from the parent app's state"
        )
        raise ValueError(message)

    def get_redis() -> Any | None:
        if parent_app is None:
            return None
        return getattr(parent_app.state, "redis", None)

    def get_session_token_repo() -> Any | None:
        redis = get_redis()
        if redis is None:
            return None
        from app.features.auth.adapters.outbound.mongodb.account_repository import (  # noqa: PLC0415 — deferred: auth persistence stack must not load at MCP middleware import time
            RedisRefreshTokenRepository,
        )

        return RedisRefreshTokenRepository(redis)

    return [
        Middleware(cast("Any", OpenTelemetryMiddleware)),
        Middleware(
            cast("Any", MCPAuthMiddleware),
            enabled=settings.MCP_REQUIRE_AUTH,
            session_token_repo_getter=get_session_token_repo,
        ),
        Middleware(
            cast("Any", MCPRateLimitMiddleware),
            redis_getter=get_redis,
            burst=settings.MCP_RATE_LIMIT_BURST,
            rate=settings.MCP_RATE_LIMIT_RATE,
            period_seconds=settings.MCP_RATE_LIMIT_PERIOD_SECONDS,
        ),
    ]
