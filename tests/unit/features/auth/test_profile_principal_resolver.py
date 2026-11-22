"""Coverage for the composition-root auth resolver consumed by other slices."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from returns.result import Success

from app.features.auth.adapters.inbound.http import dependencies
from app.features.auth.application.dto.token_claims import TokenClaims


async def test_resolve_profile_principal_reuses_the_existing_auth_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = SimpleNamespace(id="user-1", is_active=True, is_verified=True)
    claims = TokenClaims(
        sub="user-1",
        jti="jti-1",
        sid="session-1",
        role="user",
        permissions=[],
        token_type="access",
    )

    monkeypatch.setattr(
        dependencies, "extract_raw_token_from_connection", lambda _request: "raw-token"
    )
    monkeypatch.setattr(
        dependencies,
        "get_optional_refresh_token_repository",
        AsyncMock(return_value=object()),
    )
    token_claims = AsyncMock(return_value=claims)
    monkeypatch.setattr(dependencies, "get_token_claims", token_claims)
    monkeypatch.setattr(dependencies, "get_account_store", AsyncMock(return_value=object()))
    monkeypatch.setattr(
        dependencies,
        "get_current_user_result",
        AsyncMock(return_value=Success(account)),
    )

    principal = await dependencies.resolve_profile_principal(SimpleNamespace())

    assert principal.user_id == "user-1"
    assert principal.session_id == claims.sid
    assert token_claims.await_count == 1
