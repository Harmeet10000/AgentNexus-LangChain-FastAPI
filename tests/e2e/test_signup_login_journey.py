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

Doubled only at genuine external-system edges: the Mongo account store uses the
app-owned ``InMemoryAuthAccountStore``; the Redis client is a ``FakeRedis``; the
SQL session/store behind provisioning is an in-memory port implementation; the
one-time verification token (normally delivered by the external mail outbox) is a
fixed value; the app-level Guard settings disable Guard's own Redis client so no
network call can leak out of the test. There are no live secrets, no ``.env``
dependency and no external service calls, so the scenario is deterministic.

Run with ``make test-e2e`` (or ``uv run pytest tests/e2e/ -q``).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient

# LangSmith is an external observability edge: importing app.main otherwise
# constructs a real Client, which probes its /info endpoint over the network.
# Disable that bootstrap before the app modules are imported so collection and
# the journey stay hermetic. E402 is waived repo-wide for this import ordering.
import app.capabilities.ai.callbacks as _callbacks
import app.capabilities.ai.langchain as _langchain

with (
    patch.object(_callbacks, "configure_langsmith"),
    patch.object(_langchain, "configure_langsmith"),
):
    import app.main as app_main
from app.features.auth.adapters.inbound.http import dependencies as auth_deps
from app.features.auth.adapters.outbound.mongodb.user_store import InMemoryAuthAccountStore
from app.features.auth.adapters.outbound.security import passwords
from app.features.auth.application.ports.personal_tenant import MembershipProjection

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

_VERIFICATION_TOKEN = "e2e-verification-token-0001"  # fixed test token, not a secret
_EMAIL = "e2e.journey@example.com"
_PASSWORD = "CorrectHorse-Battery9!"  # fixed test credential, not a secret


class _InMemoryPersonalTenantStore:
    """In-memory double of the SQL personal-tenant store port.

    Stands in for PostgreSQL only. The real ``PersonalTenantProvisioner`` still
    owns the transaction boundary, idempotent upserts, membership read-back and
    the best-effort Mongo mirror sync through the real account-store adapter.
    """

    def __init__(self) -> None:
        self.tenants: dict[str, str] = {}
        self.memberships: dict[tuple[str, str], tuple[tuple[str, ...], int]] = {}

    async def upsert_tenant(self, tenant_id: str, *, display_name: str) -> None:
        self.tenants[tenant_id] = display_name

    async def upsert_membership(
        self,
        tenant_id: str,
        user_id: str,
        *,
        legal_roles: tuple[str, ...],
        role_revision: int,
    ) -> None:
        self.memberships[tenant_id, user_id] = (tuple(legal_roles), role_revision)

    async def get_membership(self, tenant_id: str, user_id: str) -> MembershipProjection | None:
        stored = self.memberships.get((tenant_id, user_id))
        if stored is None:
            return None
        return MembershipProjection(legal_roles=stored[0], role_revision=stored[1])

    async def count_memberships_for_user(self, user_id: str) -> int:
        return sum(1 for (_, member) in self.memberships if member == user_id)

    async def clear_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, role_revision: int
    ) -> bool:
        return True

    async def mark_mirror_sync_pending(self, tenant_id: str, user_id: str, *, error: str) -> bool:
        return True


class _InMemorySession:
    """Minimal async session context satisfying the provisioner's transaction use."""

    async def __aenter__(self) -> _InMemorySession:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    @asynccontextmanager
    async def begin(self) -> Iterator[None]:
        yield


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, _InMemoryPersonalTenantStore]]:
    """Real app composition with narrow doubles at external-system edges."""
    # Guard's own Redis and limiter settings are app-level configuration; disable
    # them for this process-local app instance without mutating global settings.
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

    accounts = InMemoryAuthAccountStore()
    tenant_store = _InMemoryPersonalTenantStore()
    redis = FakeRedis(decode_responses=True)

    monkeypatch.setattr(auth_deps, "build_personal_tenant_store", lambda _session: tenant_store)

    app = app_main.create_app()
    app.state.redis = redis
    app.state.db_session_local = _InMemorySession

    async def _account_store_override() -> InMemoryAuthAccountStore:
        return accounts

    app.dependency_overrides[auth_deps.get_account_store] = _account_store_override

    # Do not enter the TestClient context manager: that would run the real
    # lifespan and demand live Postgres/Mongo/Redis. The routes and their
    # dependency graph are fully exercised without it; the external edges they
    # need are bound on app.state above.
    test_client = TestClient(app)
    try:
        yield test_client, tenant_store
    finally:
        app.dependency_overrides.clear()
        test_client.close()


def _tokens(response: Any) -> dict[str, str]:
    payload = response.json()
    assert payload["success"] is True, payload
    return payload["data"]


@pytest.mark.e2e
def test_signup_verified_login_and_authenticated_profile(
    client: tuple[TestClient, _InMemoryPersonalTenantStore],
) -> None:
    """A new user registers, verifies email, logs in, reads their profile and logs out.

    Every hop goes through the real ASGI app: middleware, v1 routing, FastAPI
    dependency injection, ``AuthService`` and the real security adapters. The
    assertions pin the behaviour that keeps this journey trustworthy — no session
    before verification, a working bearer session afterwards, and revocation on
    logout.
    """
    client, tenant_store = client
    headers = {"User-Agent": "e2e-journey/1.0"}

    # 1. Register through the real v1 route. Provisioning must complete inside
    #    registration, so the account is no longer left in a pending state.
    registered = client.post(
        "/api/v1/auth/register",
        json={"email": _EMAIL, "password": _PASSWORD, "full_name": "E2E Journey"},
        headers=headers,
    )
    assert registered.status_code == 201, registered.text
    registered_body = _tokens(registered)
    assert registered_body["email"] == _EMAIL
    assert registered_body["isVerified"] is False
    assert len(tenant_store.memberships) == 1
    (tenant_id, user_id), _ = next(iter(tenant_store.memberships.items()))
    assert tenant_id == f"personal:{user_id}"
    assert tenant_id in tenant_store.tenants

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
    session = _tokens(logged_in)
    access_token = session["accessToken"]
    assert session["tokenType"] == "bearer"
    assert session["expiresIn"] > 0
    assert session["refreshToken"]

    # 5. The protected profile route resolves the bearer token through the real
    #    dependency chain: JWT decode → Redis session → live account → verified.
    profile = client.get(
        "/api/v1/auth/me", headers={**headers, "Authorization": f"Bearer {access_token}"}
    )
    assert profile.status_code == 200, profile.text
    assert _tokens(profile)["email"] == _EMAIL

    # 6. Logout revokes the refresh family and the Redis session.
    logged_out = client.post(
        "/api/v1/auth/logout", json={"refresh_token": session["refreshToken"]}, headers=headers
    )
    assert logged_out.status_code == 200, logged_out.text

    # 7. The previously valid access token must now fail the live session check.
    revoked_profile = client.get(
        "/api/v1/auth/me", headers={**headers, "Authorization": f"Bearer {access_token}"}
    )
    assert revoked_profile.status_code == 401, revoked_profile.text
