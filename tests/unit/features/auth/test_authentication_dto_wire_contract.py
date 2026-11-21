"""Authentication application DTO parsing and wire aliases are stable."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.features.auth.application.dto.authentication import (
    LoginRequest,
    OAuthLinkConfirmationResponse,
    RegisterRequest,
    SessionResponse,
    TokenResponse,
    UserResponse,
)

pytestmark = pytest.mark.unit


def test_register_and_login_request_validation_contract() -> None:
    registered = RegisterRequest(email="USER@example.com", password="ValidPass1")
    assert registered.email == "USER@example.com"
    assert registered.password == "ValidPass1"
    assert registered.full_name is None
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password="lowercase1")
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password="UppercaseOnly")
    with pytest.raises(ValidationError):
        RegisterRequest(email="user@example.com", password="ValidPass1", extra="forbidden")

    login = LoginRequest(email="USER@example.com", password="p", device_name="laptop")
    assert login.device_name == "laptop"
    with pytest.raises(ValidationError):
        LoginRequest(email="user@example.com", password="")
    with pytest.raises(ValidationError):
        LoginRequest(email="user@example.com", password="valid", extra="forbidden")


def test_authentication_response_wire_aliases() -> None:
    now = datetime(2025, 1, 2, tzinfo=UTC)
    assert TokenResponse(access_token="access", refresh_token="refresh", expires_in=60).model_dump(
        mode="json", by_alias=True
    ) == {
        "accessToken": "access",
        "refreshToken": "refresh",
        "tokenType": "bearer",
        "expiresIn": 60,
    }
    assert UserResponse(
        id="user-1",
        email="user@example.com",
        full_name="Example User",
        avatar_url="https://example.com/avatar.png",
        role="user",
        is_verified=True,
        is_active=True,
        created_at=now,
    ).model_dump(mode="json", by_alias=True) == {
        "id": "user-1",
        "email": "user@example.com",
        "fullName": "Example User",
        "avatarUrl": "https://example.com/avatar.png",
        "role": "user",
        "isVerified": True,
        "isActive": True,
        "createdAt": "2025-01-02T00:00:00Z",
    }
    assert SessionResponse(
        session_id="session-1",
        device_id="device-1",
        created_at=now,
        expires_at=now,
    ).model_dump(mode="json", by_alias=True) == {
        "sessionId": "session-1",
        "deviceId": "device-1",
        "deviceName": None,
        "ipAddress": None,
        "userAgent": None,
        "createdAt": "2025-01-02T00:00:00Z",
        "expiresAt": "2025-01-02T00:00:00Z",
        "isCurrent": False,
    }
    assert OAuthLinkConfirmationResponse(
        action_token="action",
        provider="google",
        provider_email="user@example.com",
        provider_user_id="provider-1",
        full_name="Example User",
        expires_at=now,
    ).model_dump(mode="json", by_alias=True) == {
        "actionToken": "action",
        "provider": "google",
        "providerEmail": "user@example.com",
        "providerUserId": "provider-1",
        "fullName": "Example User",
        "expiresAt": "2025-01-02T00:00:00Z",
    }
