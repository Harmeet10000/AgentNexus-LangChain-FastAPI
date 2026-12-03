"""Browser console credentials are scoped to a revocable cookie session."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import Request, Response
from returns.result import Success

from app.features.auth.adapters.inbound.http.dependencies import (
    _extract_raw_token,
    get_token_claims,
)
from app.features.auth.adapters.inbound.http.dto import RefreshRequest
from app.features.auth.adapters.inbound.http.router import (
    _CONSOLE_REFRESH_COOKIE,
    _oauth_session_redirect,
    logout,
    refresh_token,
)
from app.features.auth.application.dto.authentication import TokenResponse
from app.features.auth.application.dto.token_claims import TokenClaims
from app.utils import ForbiddenException, UnauthorizedException


def _request(*headers: tuple[bytes, bytes]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "path": "/api/v2/auth/refresh",
            "headers": [(b"host", b"console.test"), (b"x-agent-console", b"1"), *headers],
            "server": ("console.test", 443),
        }
    )


def _session_tokens() -> TokenResponse:
    return TokenResponse(
        access_token="fixture-access", refresh_token="fixture-refresh", expires_in=600
    )


async def test_console_refuses_bearer_even_when_it_has_a_cookie() -> None:
    request = _request(
        (b"authorization", b"Bearer fixture-bearer"), (b"cookie", b"access_token=fixture-access")
    )
    with pytest.raises(UnauthorizedException):
        await _extract_raw_token(request, None)
    assert (
        await _extract_raw_token(_request((b"cookie", b"access_token=fixture-access")), None)
        == "fixture-access"
    )


async def test_console_rejects_a_stateless_impersonation_claim_from_a_cookie() -> None:
    claims = TokenClaims(
        sub="fixture-account",
        jti="fixture-jti",
        token_type="access",
        sid=None,
        role="user",
        permissions=[],
    )
    with patch(
        "app.features.auth.adapters.inbound.http.dependencies.decode_token", return_value=claims
    ):
        with pytest.raises(UnauthorizedException, match="revocable session"):
            await get_token_claims("fixture-cookie", None, requires_console_session=True)
        assert await get_token_claims("fixture-api-client", None) == claims


async def test_refresh_rotates_cookies_without_returning_tokens_in_json() -> None:
    service = AsyncMock()
    service.refresh.return_value = Success(_session_tokens())
    response = Response()
    request = _request(
        (b"origin", b"https://console.test"),
        (b"cookie", f"{_CONSOLE_REFRESH_COOKIE}=fixture-before-rotation".encode()),
    )
    result = await refresh_token(request, response, service)

    assert result.data is None
    service.refresh.assert_awaited_once_with("fixture-before-rotation")
    access, refresh = response.headers.getlist("set-cookie")
    assert "HttpOnly" in access
    assert "Secure" in access
    assert "HttpOnly" in refresh
    assert "Secure" in refresh
    assert "SameSite=strict" in refresh
    assert "Path=/api/v2/auth" in refresh


async def test_console_rejects_cross_origin_and_explicit_refresh_credentials() -> None:
    service = AsyncMock()
    with pytest.raises(ForbiddenException):
        await refresh_token(_request((b"origin", b"https://other.test")), Response(), service)
    with pytest.raises(ForbiddenException):
        await refresh_token(
            _request((b"origin", b"https://console.test")),
            Response(),
            service,
            RefreshRequest(refresh_token="fixture-explicit"),
        )
    service.refresh.assert_not_called()


async def test_logout_revokes_and_expires_both_cookies() -> None:
    service = AsyncMock()
    service.logout.return_value = Success(None)
    response = Response()
    request = _request(
        (b"origin", b"https://console.test"),
        (b"cookie", f"{_CONSOLE_REFRESH_COOKIE}=fixture-before-logout".encode()),
    )
    await logout(request, response, service)
    service.logout.assert_awaited_once_with("fixture-before-logout")
    assert all("Max-Age=0" in cookie for cookie in response.headers.getlist("set-cookie"))
    assert len(response.headers.getlist("set-cookie")) == 2


@pytest.mark.parametrize(
    ("destination", "expected"),
    [
        ("/console/documents/fixture-document", "/console/documents/fixture-document"),
        ("//outside.test", "/console/"),
        ("/console/documents/../account", "/console/"),
        ("/console/billing?token=fixture", "/console/"),
    ],
)
def test_oauth_return_sets_cookie_and_allows_only_known_console_paths(
    destination: str, expected: str
) -> None:
    response = _oauth_session_redirect(
        "https://console.test/console", _session_tokens(), destination
    )
    assert response.headers["location"] == expected
    assert any(_CONSOLE_REFRESH_COOKIE in value for value in response.headers.getlist("set-cookie"))
