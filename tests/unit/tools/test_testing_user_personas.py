from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from tools.operations.live_measurement import testing_user

if TYPE_CHECKING:
    from pathlib import Path


def _write_registry(path: Path) -> None:
    expiry = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    path.write_text(
        json.dumps(
            {
                "password": "synthetic-only",
                "session_expires_at": expiry,
                "cookies": {"session": "default-session"},
                "personas": {
                    "viewer": {
                        "session_expires_at": expiry,
                        "cookies": {"session": "viewer-session"},
                    },
                    "cross_tenant": {
                        "session_expires_at": expiry,
                        "cookies": {"session": "cross-tenant-session"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_ensure_test_session_selects_named_persona_without_relogin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials_path = tmp_path / "credentials.json"
    _write_registry(credentials_path)
    monkeypatch.setattr(testing_user, "CREDENTIALS_PATH", credentials_path)

    assert await testing_user.ensure_test_session("viewer") == {"session": "viewer-session"}
    assert await testing_user.ensure_test_session("cross_tenant") == {
        "session": "cross-tenant-session"
    }
    assert testing_user.PERSONA_ROLE["viewer"].value == "user"
    assert testing_user.PERSONA_ROLE["cross_tenant"].value == "user"


@pytest.mark.asyncio
async def test_ensure_test_session_rejects_unprovisioned_persona(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials_path = tmp_path / "credentials.json"
    _write_registry(credentials_path)
    monkeypatch.setattr(testing_user, "CREDENTIALS_PATH", credentials_path)

    with pytest.raises(TypeError, match="unknown or unprovisioned"):
        await testing_user.ensure_test_session("billing_customer")


def test_named_persona_guard_requires_dev_environment_and_acknowledgment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(RuntimeError, match="ENVIRONMENT must be development or test"):
        testing_user._guard_named_persona(acknowledged=True)

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(
        testing_user, "get_settings", lambda: SimpleNamespace(ENVIRONMENT="development")
    )
    with pytest.raises(RuntimeError, match="i-understand-dev-only"):
        testing_user._guard_named_persona(acknowledged=False)
    testing_user._guard_named_persona(acknowledged=True)


@pytest.mark.asyncio
async def test_reviewer_grant_uses_only_legal_reviewer_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    class FakeRepository:
        async def get_membership(self, tenant_id: str, user_id: str) -> SimpleNamespace:
            assert (tenant_id, user_id) == ("personal:user", "user")
            return SimpleNamespace(legal_roles=["analyst"])

        async def set_membership_roles(
            self, tenant_id: str, user_id: str, *, legal_roles: tuple[object, ...]
        ) -> SimpleNamespace:
            assert (tenant_id, user_id) == ("personal:user", "user")
            calls.append(tuple(str(role) for role in legal_roles))
            return SimpleNamespace(role_revision=3)

    class FakeSession:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *_args: object) -> None:
            return None

    class FakeEngine:
        async def dispose(self) -> None:
            return None

    class FakeFactory:
        def begin(self) -> FakeSession:
            return FakeSession()

    monkeypatch.setattr(
        testing_user, "TenantMembershipRepository", lambda _session: FakeRepository()
    )

    async def fake_init_db() -> tuple[FakeEngine, FakeFactory]:
        return FakeEngine(), FakeFactory()

    monkeypatch.setattr(testing_user, "init_db", fake_init_db)

    previous, revision = await testing_user._grant_reviewer_role(
        tenant_id="personal:user", user_id="user"
    )

    assert previous == ("analyst",)
    assert revision == 3
    assert calls == [("reviewer",)]
