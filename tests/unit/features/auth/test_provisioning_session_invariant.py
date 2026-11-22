"""Session-issuance invariant tests: no session without SQL membership.

Covers the approved provisioning flow end to end at the service boundary:
password registration, OAuth first-login creation, the typed pending semantics,
durable repair convergence, and refresh rejection for unprovisioned accounts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from fakeredis.aioredis import FakeRedis
from returns.result import Failure, Success

from app.features.auth.adapters.outbound.mongodb.account_repository import (
    RedisRefreshTokenRepository,
)
from app.features.auth.adapters.outbound.mongodb.user_store import InMemoryAuthAccountStore
from app.features.auth.adapters.outbound.postgres.personal_tenant_store import (
    build_personal_tenant_store,
)
from app.features.auth.application.dto.authentication import (
    LoginRequest,
    NewAuthAccount,
    RegisterRequest,
)
from app.features.auth.application.oauth import OAuthUserInfo
from app.features.auth.application.personal_tenant_provisioning import (
    PersonalTenantProvisioner,
)
from app.features.auth.domain.errors import (
    AuthInfrastructureError,
    AuthProvisioningPendingError,
)
from app.features.auth.domain.tenancy import ProvisioningState, personal_tenant_id

from .provisioning_fakes import FakeTenantSQLStore

if TYPE_CHECKING:
    from app.features.auth.application.service import AuthService


def build_service(
    auth_service_factory,
) -> tuple[AuthService, FakeTenantSQLStore, InMemoryAuthAccountStore, FakeRedis]:
    sql = FakeTenantSQLStore()
    accounts = InMemoryAuthAccountStore()
    redis = FakeRedis(decode_responses=True)
    provisioner = PersonalTenantProvisioner(sql.factory, build_personal_tenant_store, accounts)
    service = auth_service_factory(
        accounts, RedisRefreshTokenRepository(redis), provisioner=provisioner
    )
    return service, sql, accounts, redis


async def verify_account(accounts: InMemoryAuthAccountStore, email: str) -> str:
    account = (await accounts.find_by_email(email)).unwrap()
    assert account is not None
    assert isinstance(await accounts.mark_email_verified(account.id), Success)
    return account.id


@pytest.mark.asyncio
async def test_register_verify_login_issues_session_without_any_migration(
    auth_service_factory,
) -> None:
    service, sql, accounts, _redis = build_service(auth_service_factory)

    registered = await service.register(
        RegisterRequest(email="fresh@example.com", password="ValidPass1")
    )
    assert isinstance(registered, Success)
    user = registered.unwrap()
    # The SQL personal tenant and membership already exist — no migration ran.
    assert personal_tenant_id(user.id) in sql.tenants
    assert (personal_tenant_id(user.id), user.id) in sql.memberships

    await verify_account(accounts, "fresh@example.com")
    login = await service.login(LoginRequest(email="fresh@example.com", password="ValidPass1"))
    assert isinstance(login, Success)
    tokens = login.unwrap()
    assert tokens.access_token
    assert tokens.refresh_token

    refreshed = await service.refresh(tokens.refresh_token)
    assert isinstance(refreshed, Success)


@pytest.mark.asyncio
async def test_oauth_first_login_creates_account_session_and_sql_membership(
    auth_service_factory,
) -> None:
    service, sql, accounts, _redis = build_service(auth_service_factory)

    with (
        patch.object(service._oauth_state_verifier, "verify", return_value=True),
        patch("app.features.auth.application.service.get_oauth_config"),
        patch(
            "app.features.auth.application.service.fetch_oauth_userinfo",
            return_value=OAuthUserInfo(
                email="oauth-new@example.com",
                provider_user_id="google-1",
                full_name="OAuth User",
                email_verified=True,
            ),
        ),
    ):
        result = await service.oauth_callback("google", "code", "state", "signed")

    assert isinstance(result, Success)
    tokens = result.unwrap()
    assert tokens.access_token
    account = (await accounts.find_by_email("oauth-new@example.com")).unwrap()
    assert account is not None
    assert (personal_tenant_id(account.id), account.id) in sql.memberships


@pytest.mark.asyncio
async def test_sql_provisioning_failure_keeps_account_pending_and_issues_no_session(
    auth_service_factory,
) -> None:
    service, sql, accounts, redis = build_service(auth_service_factory)
    sql.fail_next_commit = True

    registered = await service.register(
        RegisterRequest(email="pending@example.com", password="ValidPass1")
    )

    assert isinstance(registered, Failure)
    assert isinstance(registered.failure(), AuthInfrastructureError)
    account = (await accounts.find_by_email("pending@example.com")).unwrap()
    assert account is not None
    assert account.provisioning_state.value == "pending"
    assert not sql.tenants
    assert not sql.memberships

    # Correct credentials while Postgres is down → retryable infrastructure
    # failure, never invalid credentials, and never a session.
    await verify_account(accounts, "pending@example.com")
    sql.fail_next_commit = True  # Postgres is still unreachable for the repair.
    login = await service.login(LoginRequest(email="pending@example.com", password="ValidPass1"))
    assert isinstance(login, Failure)
    assert isinstance(login.failure(), AuthInfrastructureError)
    assert await redis.keys("auth:session:*") == []


@pytest.mark.asyncio
async def test_durable_pending_account_repairs_on_next_login(auth_service_factory) -> None:
    service, sql, accounts, _redis = build_service(auth_service_factory)
    sql.fail_next_commit = True
    registered = await service.register(
        RegisterRequest(email="repair@example.com", password="ValidPass1")
    )
    assert isinstance(registered, Failure)
    user_id = await verify_account(accounts, "repair@example.com")

    # Postgres recovered: the idempotent durable repair converges on login.
    login = await service.login(LoginRequest(email="repair@example.com", password="ValidPass1"))

    assert isinstance(login, Success)
    assert (personal_tenant_id(user_id), user_id) in sql.memberships
    membership = sql.memberships[personal_tenant_id(user_id), user_id]
    assert membership.mirror_sync_pending is False


@pytest.mark.asyncio
async def test_legacy_unprovisioned_account_gets_typed_pending_not_invalid_credentials(
    auth_service_factory,
) -> None:
    service, sql, accounts, _redis = build_service(auth_service_factory)
    # Legacy account: created before provisioning existed, never migrated.
    created = await accounts.create(
        NewAuthAccount(
            email="legacy@example.com",
            password_hash=service._password_hasher.hash("ValidPass1"),
            is_verified=True,
        )
    )
    assert isinstance(created, Success)

    login = await service.login(LoginRequest(email="legacy@example.com", password="ValidPass1"))

    assert isinstance(login, Failure)
    error = login.failure()
    assert isinstance(error, AuthProvisioningPendingError)
    assert error.code.value == "ACCOUNT_PROVISIONING_PENDING"
    assert error.retryable is True
    # No SQL state was lazily created by the login path.
    assert not sql.tenants
    assert not sql.memberships


@pytest.mark.asyncio
async def test_refresh_rejects_account_whose_sql_membership_disappeared(
    auth_service_factory,
) -> None:
    service, sql, accounts, _redis = build_service(auth_service_factory)
    registered = await service.register(
        RegisterRequest(email="loss@example.com", password="ValidPass1")
    )
    assert isinstance(registered, Success)
    await verify_account(accounts, "loss@example.com")
    login = await service.login(LoginRequest(email="loss@example.com", password="ValidPass1"))
    assert isinstance(login, Success)
    tokens = login.unwrap()

    # Simulate the SQL membership being lost: refresh must fail with the typed
    # pending semantics — never invalid-credentials, never a new session.
    sql.memberships.clear()
    sql.tenants.clear()

    refreshed = await service.refresh(tokens.refresh_token)

    assert isinstance(refreshed, Failure)
    error = refreshed.failure()
    assert isinstance(error, AuthProvisioningPendingError)
    assert error.retryable is True


@pytest.mark.asyncio
async def test_refresh_with_sql_unavailable_returns_retryable_infrastructure_error(
    auth_service_factory,
) -> None:
    service, sql, accounts, _redis = build_service(auth_service_factory)
    registered = await service.register(
        RegisterRequest(email="outage@example.com", password="ValidPass1")
    )
    assert isinstance(registered, Success)
    await verify_account(accounts, "outage@example.com")
    login = await service.login(LoginRequest(email="outage@example.com", password="ValidPass1"))
    assert isinstance(login, Success)
    tokens = login.unwrap()

    sql.fail_select = True
    refreshed = await service.refresh(tokens.refresh_token)

    assert isinstance(refreshed, Failure)
    assert isinstance(refreshed.failure(), AuthInfrastructureError)
    assert refreshed.failure().retryable is True


@pytest.mark.asyncio
async def test_register_retry_completes_provisioning_for_pending_account(
    auth_service_factory,
) -> None:
    """A pending account's second registration retries provisioning instead of dead-ending."""
    service, sql, accounts, _redis = build_service(auth_service_factory)
    sql.fail_next_commit = True

    first = await service.register(
        RegisterRequest(email="retry@example.com", password="ValidPass1")
    )
    assert isinstance(first, Failure)
    assert isinstance(first.failure(), AuthInfrastructureError)
    sql.fail_next_commit = False

    second = await service.register(
        RegisterRequest(email="retry@example.com", password="ValidPass1")
    )
    assert isinstance(second, Success)
    account = (await accounts.find_by_email("retry@example.com")).unwrap()
    assert account is not None
    assert (personal_tenant_id(account.id), account.id) in sql.memberships

    # Once the lifecycle is no longer pending, the conflict semantics return.
    third = await service.register(
        RegisterRequest(email="retry@example.com", password="ValidPass1")
    )
    assert isinstance(third, Failure)
    assert third.failure().code.value == "USER_CONFLICT"


@pytest.mark.asyncio
async def test_register_retry_without_password_proof_is_indistinguishable_conflict(
    auth_service_factory,
) -> None:
    """Knowing only a pending account's email must not leak its profile."""
    service, sql, accounts, _redis = build_service(auth_service_factory)
    sql.fail_next_commit = True
    first = await service.register(
        RegisterRequest(email="victim@example.com", password="ValidPass1")
    )
    assert isinstance(first, Failure)
    sql.fail_next_commit = False

    attacker = await service.register(
        RegisterRequest(email="victim@example.com", password="AttackerPass1")
    )

    assert isinstance(attacker, Failure)
    assert attacker.failure().code.value == "USER_CONFLICT"
    assert attacker.failure().message == "Email already registered"
    # Nothing was provisioned and the account stays durably pending.
    assert not sql.tenants
    assert not sql.memberships
    victim = (await accounts.find_by_email("victim@example.com")).unwrap()
    assert victim is not None
    assert victim.provisioning_state.value == "pending"

    # A completed account's conflict is byte-identical — no pending reveal.
    await service.register(RegisterRequest(email="done@example.com", password="ValidPass1"))
    completed = await service.register(
        RegisterRequest(email="done@example.com", password="AttackerPass1")
    )
    assert isinstance(completed, Failure)
    assert completed.failure().code == attacker.failure().code
    assert completed.failure().message == attacker.failure().message


@pytest.mark.asyncio
async def test_register_retry_for_passwordless_pending_account_is_conflict(
    auth_service_factory,
) -> None:
    """An OAuth account stuck pending has no credential to prove — never claimable."""
    service, sql, accounts, _redis = build_service(auth_service_factory)
    created = await accounts.create(
        NewAuthAccount(
            email="oauth-pending@example.com",
            password_hash=None,
            is_verified=True,
            provisioning_state=ProvisioningState.PENDING,
        )
    )
    assert isinstance(created, Success)

    result = await service.register(
        RegisterRequest(email="oauth-pending@example.com", password="ValidPass1")
    )

    assert isinstance(result, Failure)
    assert result.failure().code.value == "USER_CONFLICT"
    assert result.failure().message == "Email already registered"
    assert not sql.tenants
    assert not sql.memberships


@pytest.mark.asyncio
async def test_register_retry_verifies_password_exactly_once_per_request(
    monkeypatch: pytest.MonkeyPatch,
    auth_service_factory,
) -> None:
    """Exactly one constant-time verify per request, against the right target."""
    import app.features.auth.application.service as service_module

    service, sql, _accounts, _redis = build_service(auth_service_factory)
    calls: list[str] = []
    real_verify = service._password_hasher.verify

    def recording_verify(hash_value: str, password: str) -> bool:
        calls.append(hash_value)
        return real_verify(hash_value, password)

    monkeypatch.setattr(service._password_hasher, "verify", recording_verify)

    # Completed account: one verify against the dummy hash only.
    await service.register(RegisterRequest(email="done@example.com", password="ValidPass1"))
    calls.clear()
    completed = await service.register(
        RegisterRequest(email="done@example.com", password="AttackerPass1")
    )
    assert isinstance(completed, Failure)
    assert len(calls) == 1
    assert calls[0] == service_module._DUMMY_HASH

    # Pending account with a wrong password: one verify against the real hash,
    # never a second dummy verify on the failure path.
    sql.fail_next_commit = True
    await service.register(RegisterRequest(email="pending@example.com", password="ValidPass1"))
    sql.fail_next_commit = False
    calls.clear()
    wrong = await service.register(
        RegisterRequest(email="pending@example.com", password="AttackerPass1")
    )
    assert isinstance(wrong, Failure)
    assert len(calls) == 1
    assert calls[0] == service._password_hasher.hash("ValidPass1")

    # Proven pending retry: still exactly one verify, then provisioning.
    calls.clear()
    proven = await service.register(
        RegisterRequest(email="pending@example.com", password="ValidPass1")
    )
    assert isinstance(proven, Success)
    assert len(calls) == 1
    assert calls[0] == service._password_hasher.hash("ValidPass1")
