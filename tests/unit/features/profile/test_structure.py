"""Structural and behavioral tests for the profile slice."""

import ast
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from returns.result import Failure, Success

from app.features.profile.application.commands.update_profile import (
    UpdateProfileCommandHandler,
)
from app.features.profile.application.dto.profile import (
    ChangePasswordCommand,
    GetProfileQuery,
)
from app.features.profile.application.queries.get_profile import GetProfileQueryHandler
from app.features.profile.domain.entities.profile import Profile
from app.features.profile.domain.errors import ProfileAuthenticationError
from app.features.profile.module import MODULE

_PROFILE_ROOT = Path(__file__).parents[4] / "apps/api/src/app/features/profile"


def _profile(*, avatar_url: str | None = None) -> Profile:
    return Profile(
        id="507f1f77bcf86cd799439011",
        email="user@example.com",
        full_name="Ada Lovelace",
        is_active=True,
        is_verified=True,
        role="user",
        avatar_url=avatar_url,
        created_at=datetime.now(UTC),
    )


def test_module_is_lazy_and_has_the_expected_identity() -> None:
    assert MODULE.name == "profile"
    assert len(MODULE.routes) == 1


def test_domain_and_application_are_transport_and_adapter_free() -> None:
    for root in (_PROFILE_ROOT / "domain", _PROFILE_ROOT / "application"):
        for path in root.rglob("*.py"):
            source = path.read_text()
            assert "fastapi" not in source
            assert "features.profile.adapters" not in source


def test_profile_imports_auth_only_through_the_public_seam() -> None:
    """Catch static imports and dynamic import strings, not just AST imports."""
    violations: list[str] = []
    public_imports = 0
    for path in _PROFILE_ROOT.rglob("*.py"):
        source = path.read_text()
        for match in re.finditer(r"app\.features\.auth(?:\.[A-Za-z_][A-Za-z0-9_]*)?", source):
            target = match.group(0)
            if target == "app.features.auth.public":
                public_imports += 1
            else:
                violations.append(f"{path.relative_to(_PROFILE_ROOT)}: {target}")

    assert public_imports > 0
    assert violations == []


def _ast_auth_import_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("app.features.auth")
    }


def test_profile_auth_imports_are_statically_public_only() -> None:
    for path in _PROFILE_ROOT.rglob("*.py"):
        assert _ast_auth_import_modules(path) <= {"app.features.auth.public"}


def test_profile_router_keeps_its_wiring_with_the_local_principal_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import app.features.profile.adapters.inbound.http.router as router_module
    from app.features.profile.adapters.inbound.http.dependencies import (
        ProfilePrincipal,
        get_profile_principal,
    )
    from app.features.profile.module import ProfileApplication

    queries = SimpleNamespace(
        get_profile=AsyncMock(return_value=Success(_profile())),
        signed_avatar_url=AsyncMock(return_value=Success(None)),
    )
    monkeypatch.setattr(
        router_module,
        "build_profile_application",
        AsyncMock(return_value=ProfileApplication(queries=queries, commands=None)),
    )

    app = FastAPI()
    app.include_router(router_module.router)
    app.dependency_overrides[get_profile_principal] = lambda: ProfilePrincipal("user-1", None)

    response = TestClient(app).get("/profile/")

    assert response.status_code == 200
    assert response.json()["data"]["id"] == "507f1f77bcf86cd799439011"


async def test_change_password_carries_authenticated_jwt_sid_into_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import app.features.profile.adapters.inbound.http.router as router_module
    from app.features.profile.adapters.inbound.http.dependencies import (
        ProfilePrincipal,
        get_profile_principal,
    )
    from app.features.profile.module import ProfileApplication

    change_password = AsyncMock(return_value=Success(None))
    queries = SimpleNamespace(get_profile=AsyncMock(return_value=Success(_profile())))
    commands = SimpleNamespace(change_password=change_password)
    monkeypatch.setattr(
        router_module,
        "build_profile_application",
        AsyncMock(return_value=ProfileApplication(queries=queries, commands=commands)),
    )

    app = FastAPI()
    app.include_router(router_module.router)
    app.dependency_overrides[get_profile_principal] = lambda: ProfilePrincipal(
        "user-1", "session-from-jwt"
    )
    app.dependency_overrides[router_module.limit_change_password] = lambda: None

    response = TestClient(app).post(
        "/profile/change-password",
        json={
            "current_password": "CurrentPass1",
            "new_password": "NewPass2",
            "revoke_other_sessions": True,
        },
    )

    assert response.status_code == 200
    command = change_password.await_args.args[0]
    assert command.current_session_id == "session-from-jwt"
    assert command.revoke_other_sessions is True


async def test_invalid_password_is_returned_as_profile_authentication_error() -> None:
    handler = UpdateProfileCommandHandler(
        AsyncMock(),
        credentials=SimpleNamespace(
            change_password=AsyncMock(
                return_value=Failure(
                    ProfileAuthenticationError(message="Current password is incorrect")
                )
            )
        ),
        storage=None,
        logger=SimpleNamespace(),
    )

    result = await handler.change_password(
        ChangePasswordCommand(
            profile=_profile(),
            current_password="wrong",
            new_password="new",
            current_session_id=None,
            revoke_other_sessions=False,
        )
    )

    assert isinstance(result, Failure)
    assert isinstance(result.failure(), ProfileAuthenticationError)


async def test_query_resolves_private_avatar_through_the_storage_port() -> None:
    repository = SimpleNamespace(
        get_profile=AsyncMock(return_value=Success(_profile(avatar_url="s3://bucket/avatar")))
    )
    storage = SimpleNamespace(
        bucket="bucket",
        uri_to_location=lambda uri: Success(
            SimpleNamespace(bucket="bucket", key=uri.rsplit("/", 1)[1])
        ),
        get_signed_get_url=AsyncMock(return_value=Success("https://signed.example/avatar")),
    )
    handler = GetProfileQueryHandler(repository, storage=storage)

    profile_result = await handler.get_profile(GetProfileQuery(user_id="user"))
    signed_result = await handler.signed_avatar_url(profile_result.unwrap().avatar_url)

    assert signed_result == Success("https://signed.example/avatar")
    storage.get_signed_get_url.assert_awaited_once_with(key="avatar")
