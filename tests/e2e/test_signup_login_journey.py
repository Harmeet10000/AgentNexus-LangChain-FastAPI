"""End-to-end coverage for the signup → verified login → authenticated profile journey.

Why this journey
----------------
The repository's own audit names the absence of this journey as its highest-severity
test gap: ``docs/learning/test-suite-audit-agentnexus.html`` (F1) records that "no
test drives signup, login, or any money-touching journey end-to-end" and recommends
signup → login as the first E2E journey; ``docs/fresh-environment.md`` repeats that
``tests/e2e/`` was an empty shell. It is high-risk because it crosses the most
composition seams in one path: v1 router composition, FastAPI Guard/Root middleware,
the auth dependency chain (bearer token → Redis session → live Mongo account →
verified-user gate), the real ``AuthService`` (Argon2 verification, JWT issuance,
refresh rotation), and the personal-tenant provisioning invariant that must commit
before any session may be minted. A regression at any of those seams strands real
users at the front door; isolated unit tests cannot see the seams between them.

What is real and what is doubled
--------------------------------
Real: ``create_app()`` (all routers, middleware and exception handlers), the v1
``/auth/*`` routes, ``get_auth_service``/``get_current_verified_user`` dependency
wiring, ``AuthService``, ``PersonalTenantProvisioner``, the JWT/Argon2/OAuth-state
security adapters and the real ``RedisRefreshTokenRepository``.

The journey runs in a separate interpreter so pytest's unit stubs do not enter
the app's import graph. MongoDB account and audit writes, Redis, SQL persistence
and the one-time verification token use in-memory doubles. Guard's Redis and
the observability clients are disabled. The journey requires no live services,
live secrets or local ``.env`` file.

Run with ``make test-e2e`` (or ``uv run pytest tests/e2e/ -q``).
"""

from __future__ import annotations

import subprocess  # noqa: S404 — isolated interpreter exercises the real app
import sys
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from typing import Any, Literal

    from fastapi import FastAPI
    from httpx import Response

    from app.features.auth.application.ports.personal_tenant import MembershipProjection
    from app.features.auth.domain.tenancy import LegalRole

# These inputs only create accounts and sessions in the disposable in-process app.
_VERIFICATION_TOKEN = "e2e-verification-token-0001"  # fixed test token, not a secret
_EMAIL = "e2e.journey@example.com"
_PASSWORD = "CorrectHorse-Battery9!"  # fixed test credential, not a secret


@dataclass
class _TenantRows:
    tenants: dict[str, str] = field(default_factory=dict)
    memberships: dict[tuple[str, str], tuple[tuple[LegalRole, ...], int]] = field(
        default_factory=dict
    )


@dataclass
class _InMemorySql:
    committed: _TenantRows = field(default_factory=_TenantRows)
    outcomes: list[Literal["commit", "rollback"]] = field(default_factory=list)


class _InMemorySession:
    """Publish staged SQL rows only when the transaction exits successfully."""

    def __init__(self, sql: _InMemorySql) -> None:
        self.sql = sql
        self._staged: _TenantRows | None = None

    @property
    def staged(self) -> _TenantRows:
        assert self._staged is not None, "Provisioning writes require an active transaction"
        return self._staged

    async def __aenter__(self) -> _InMemorySession:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[None]:
        assert self._staged is None
        staged = self._staged = _TenantRows()
        try:
            yield
        except BaseException:
            self.sql.outcomes.append("rollback")
            raise
        else:
            self.sql.committed.tenants.update(staged.tenants)
            self.sql.committed.memberships.update(staged.memberships)
            self.sql.outcomes.append("commit")
        finally:
            self._staged = None


class _InMemoryPersonalTenantStore:
    """In-memory double of the SQL personal-tenant store port.

    Stands in for PostgreSQL only. The real ``PersonalTenantProvisioner`` still
    owns the transaction boundary, idempotent upserts, membership read-back and
    the best-effort Mongo mirror sync through the real account-store adapter.
    """

    def __init__(self, session: _InMemorySession) -> None:
        self.session = session

    async def upsert_tenant(self, tenant_id: str, *, display_name: str) -> None:
        self.session.staged.tenants[tenant_id] = display_name

    async def upsert_membership(
        self,
        tenant_id: str,
        user_id: str,
        *,
        legal_roles: tuple[LegalRole, ...],
        role_revision: int,
    ) -> None:
        self.session.staged.memberships[tenant_id, user_id] = (legal_roles, role_revision)

    async def get_membership(self, tenant_id: str, user_id: str) -> MembershipProjection | None:
        from app.features.auth.application.ports.personal_tenant import MembershipProjection

        key = (tenant_id, user_id)
        stored = self.session.staged.memberships.get(key)
        if stored is None:
            stored = self.session.sql.committed.memberships.get(key)
        if stored is None:
            return None
        return MembershipProjection(legal_roles=stored[0], role_revision=stored[1])

    async def count_memberships_for_user(self, user_id: str) -> int:
        return sum(1 for (_, member) in self.session.sql.committed.memberships if member == user_id)

    async def clear_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, role_revision: int
    ) -> bool:
        return True

    async def mark_mirror_sync_pending(self, tenant_id: str, user_id: str, *, error: str) -> bool:
        return True


@contextmanager
def _journey_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, _InMemorySql]]:
    """Build the real app in the isolated interpreter with in-memory I/O."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("OTEL_ENABLED", "false")

    from app.capabilities.ai import callbacks

    # Keep the real bootstrap function bound and substitute only its client.
    monkeypatch.setattr(callbacks, "Client", None)

    import app.main as app_main
    from app.features.auth.adapters.inbound.http import dependencies as auth_deps
    from app.features.auth.adapters.outbound.mongodb import account_repository
    from app.features.auth.adapters.outbound.mongodb.user_store import InMemoryAuthAccountStore
    from app.features.auth.adapters.outbound.security import passwords

    settings = app_main.get_settings().model_copy(
        update={
            "FASTAPI_GUARD_ENABLE_REDIS": False,
            "RATE_LIMIT_ENABLED": False,
        }
    )
    monkeypatch.setattr(app_main, "get_settings", lambda: settings)

    # The one-time token normally travels through the external email outbox.
    monkeypatch.setattr(
        passwords.UrlSafeOneTimeTokenIssuer, "issue", lambda _self: _VERIFICATION_TOKEN
    )

    # Beanie requires initialization even to construct an audit document.
    # The Redis repository remains real and still persists the session.
    audit_log = MagicMock()
    audit_log.return_value.insert = AsyncMock(return_value=None)
    audit_log.find_one.return_value.update = AsyncMock(return_value=None)
    monkeypatch.setattr(account_repository, "TokenAuditLog", audit_log)

    accounts = InMemoryAuthAccountStore()
    sql = _InMemorySql()

    monkeypatch.setattr(auth_deps, "build_personal_tenant_store", _InMemoryPersonalTenantStore)

    app = app_main.create_app()

    @asynccontextmanager
    async def in_memory_lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with FakeRedis(decode_responses=True) as redis:
            app.state.redis = redis
            app.state.db_session_local = lambda: _InMemorySession(sql)
            yield

    async def _account_store_override() -> InMemoryAuthAccountStore:
        return accounts

    app.router.lifespan_context = in_memory_lifespan
    app.dependency_overrides[auth_deps.get_account_store] = _account_store_override
    with TestClient(app) as client:
        yield client, sql


def _data(response: Response) -> dict[str, Any]:
    payload = response.json()
    assert payload["success"] is True, payload
    return payload["data"]


def _run_journey(client: TestClient, sql: _InMemorySql) -> None:
    from app.features.auth.adapters.outbound.security.tokens import decode_token
    from app.kernel.tenancy import personal_tenant_id

    headers = {"User-Agent": "e2e-journey/1.0"}

    # 1. Register through the real v1 route. Provisioning must complete inside
    #    registration, so the account is no longer left in a pending state.
    registered = client.post(
        "/api/v1/auth/register",
        json={"email": _EMAIL, "password": _PASSWORD, "full_name": "E2E Journey"},
        headers=headers,
    )
    assert registered.status_code == 201, registered.text
    registered_body = _data(registered)
    assert registered_body["email"] == _EMAIL
    assert registered_body["isVerified"] is False
    user_id = registered_body["id"]
    tenant_id = personal_tenant_id(user_id)
    assert "commit" in sql.outcomes
    assert tenant_id in sql.committed.tenants
    assert set(sql.committed.memberships) == {(tenant_id, user_id)}
    assert client.portal is not None
    redis = client.app.state.redis
    assert not client.portal.call(redis.keys, "auth:session:*")
    assert not client.portal.call(redis.keys, "auth:refresh_family:*")

    # 2. Correct credentials alone are not enough: the verification gate must
    #    refuse a session before the one-time token is redeemed.
    early_login = client.post(
        "/api/v1/auth/login",
        json={"email": _EMAIL, "password": _PASSWORD},
        headers=headers,
    )
    assert early_login.status_code == 401, early_login.text

    # 3. Redeem the verification token (delivered via the mocked email edge).
    verified = client.post("/api/v1/auth/verify-email", json={"token": _VERIFICATION_TOKEN})
    assert verified.status_code == 200, verified.text

    # 4. Login mints a real JWT and a Redis-backed session after the
    #    SQL-membership invariant passes.
    logged_in = client.post(
        "/api/v1/auth/login",
        json={"email": _EMAIL, "password": _PASSWORD},
        headers=headers,
    )
    assert logged_in.status_code == 200, logged_in.text
    session = _data(logged_in)
    access_token = session["accessToken"]
    assert session["tokenType"] == "bearer"
    assert session["expiresIn"] > 0
    refresh_token = session["refreshToken"]
    family_id = decode_token(refresh_token).family_id
    assert family_id
    family_key = f"auth:refresh_family:{family_id}"
    assert client.portal.call(redis.hget, family_key, "status") == "active"

    # 5. The protected profile route resolves the bearer token through the real
    #    dependency chain: JWT decode → Redis session → live account → verified.
    profile = client.get(
        "/api/v1/auth/me", headers={**headers, "Authorization": f"Bearer {access_token}"}
    )
    assert profile.status_code == 200, profile.text
    assert _data(profile)["email"] == _EMAIL

    # 6. Logout revokes the refresh family and the Redis session.
    logged_out = client.post(
        "/api/v1/auth/logout", json={"refresh_token": refresh_token}, headers=headers
    )
    assert logged_out.status_code == 200, logged_out.text

    # 7. The previously valid access token must now fail the live session check.
    revoked_profile = client.get(
        "/api/v1/auth/me", headers={**headers, "Authorization": f"Bearer {access_token}"}
    )
    assert revoked_profile.status_code == 401, revoked_profile.text

    # The refresh endpoint also checks the deleted session. Inspect the family
    # separately so that session deletion cannot hide a missed family revocation.
    assert client.portal.call(redis.hget, family_key, "status") == "revoked"
    revoked_refresh = client.post(
        "/api/v1/auth/refresh", json={"refresh_token": refresh_token}, headers=headers
    )
    assert revoked_refresh.status_code == 401, revoked_refresh.text


def _run_provisioning_failure(
    client: TestClient, sql: _InMemorySql, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    async def fail_read_back(
        store: _InMemoryPersonalTenantStore, tenant_id: str, user_id: str
    ) -> MembershipProjection | None:
        assert (tenant_id, user_id) in store.session.staged.memberships
        assert not sql.committed.memberships
        message = "fixture failure after staging personal membership"
        raise SQLAlchemyError(message)

    monkeypatch.setattr(_InMemoryPersonalTenantStore, "get_membership", fail_read_back)

    response = client.post(
        "/api/v1/auth/register",
        json={"email": _EMAIL, "password": _PASSWORD, "full_name": "E2E Journey"},
    )
    assert response.status_code == 503, response.text
    assert sql.outcomes == ["rollback"]
    assert not sql.committed.memberships
    assert not sql.committed.tenants


def _run_in_isolated_interpreter(scenario: str) -> None:
    # A fresh interpreter keeps shared unit stubs out of the app graph and the
    # journey's LangSmith patch out of the pytest process.
    result = subprocess.run(  # noqa: S603 — fixed interpreter and test script
        [sys.executable, str(Path(__file__).resolve()), scenario],
        capture_output=True,
        text=True,
        timeout=55,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


@pytest.mark.e2e
def test_signup_verified_login_and_authenticated_profile() -> None:
    _run_in_isolated_interpreter("success")


@pytest.mark.e2e
def test_signup_provisioning_failure_rolls_back_personal_membership() -> None:
    _run_in_isolated_interpreter("provisioning_failure")


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as monkeypatch, _journey_client(monkeypatch) as (client, sql):
        if sys.argv[1] == "success":
            _run_journey(client, sql)
        else:
            assert sys.argv[1] == "provisioning_failure"
            _run_provisioning_failure(client, sql, monkeypatch)
