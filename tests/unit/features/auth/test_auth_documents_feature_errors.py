"""Contract tests for the documents and auth feature error migrations."""

from pathlib import Path

import pytest
from fastapi import Response
from pydantic import ValidationError
from pymongo.errors import PyMongoError
from returns.result import Failure

from app.features.auth.adapters.inbound.http.dependencies import (
    get_current_user,
    get_current_user_result,
)
from app.features.auth.adapters.outbound.mongodb.account_repository import UserRepository
from app.features.auth.application.dto.token_claims import TokenClaims
from app.features.auth.domain.entities.user import User
from app.features.auth.domain.errors import (
    AuthAuthenticationError,
    AuthAuthorizationError,
    AuthInfrastructureError,
    AuthNotFoundError,
    AuthResult,
)
from app.features.documents.domain.errors import DocumentDatabaseError, DocumentNotFoundError
from app.kernel.errors import ErrorKind
from app.platform.http.result.render import render_result
from app.utils import UnauthorizedException

_AUTH_REPOSITORY = Path(
    "apps/api/src/app/features/auth/adapters/outbound/mongodb/account_repository.py"
)


def test_feature_classification_is_constant_and_not_serialized() -> None:
    error = AuthAuthenticationError(message="Invalid credentials")

    assert error.kind is ErrorKind.AUTHENTICATION
    assert error.model_dump() == {"message": "Invalid credentials", "details": None, "source": None}
    with pytest.raises(ValidationError):
        AuthAuthenticationError(message="Invalid credentials", code="WRONG")


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (AuthAuthenticationError(message="bad token"), 401),
        (AuthAuthorizationError(message="denied"), 403),
        (AuthInfrastructureError(message="redis unavailable"), 503),
        (DocumentNotFoundError(message="missing"), 404),
        (DocumentDatabaseError(message="database failed"), 500),
    ],
)
def test_render_result_preserves_security_and_store_statuses(
    error: object, expected_status: int
) -> None:
    response = Response()

    render_result(Failure(error), response, message="unused")

    assert response.status_code == expected_status


async def test_auth_user_result_translates_missing_user_to_typed_authentication_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def find_by_id(_user_id: str) -> AuthResult[User | None]:
        return Failure(AuthNotFoundError(message="User not found"))

    monkeypatch.setattr(UserRepository, "find_by_id", staticmethod(find_by_id))
    claims = TokenClaims(
        sub="user-id",
        jti="jti",
        sid=None,
        role="user",
        permissions=[],
        token_type="access",
    )

    result = await get_current_user_result(claims, UserRepository.__new__(UserRepository))

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), AuthAuthenticationError)


async def test_auth_dependency_translates_typed_result_at_fastapi_boundary() -> None:
    with pytest.raises(UnauthorizedException) as authentication:
        await get_current_user(Failure(AuthAuthenticationError(message="bad token")))

    assert authentication.value.status_code == 401


async def test_mongo_failure_is_retryable_without_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail_find_one(*_args: object, **_kwargs: object) -> object:
        message = "mongo unavailable"
        raise PyMongoError(message)

    monkeypatch.setattr(
        "app.features.auth.adapters.outbound.mongodb.account_repository.User.email",
        "email",
        raising=False,
    )
    monkeypatch.setattr(
        "app.features.auth.adapters.outbound.mongodb.account_repository.User.find_one",
        fail_find_one,
    )

    result = await UserRepository.find_by_email("user@example.com")

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), AuthInfrastructureError)
    assert result.failure().retryable is True


def test_auth_document_store_has_no_rollback() -> None:
    assert "rollback" not in _AUTH_REPOSITORY.read_text(encoding="utf-8")
