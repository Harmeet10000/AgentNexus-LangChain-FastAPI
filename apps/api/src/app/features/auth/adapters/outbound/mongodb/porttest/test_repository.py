"""Contract proof shared by the Mongo adapter and its in-memory proof.

Executable pytest contract documentation for the ``AuthAccountStore`` port
(application/ports/accounts.py), not production control flow. The in-memory
implementation runs it hermetically in unit; the Mongo adapter must satisfy
the same sequence under the ``requires_db`` integration gate.
"""

# ruff: noqa: S101 — contract documentation asserts, exactly like the audit porttest
# ruff: noqa: S105 — the password/token strings are structural fixtures, never credentials
# ruff: noqa: PT018 — compound Success-and-value asserts read as one contract line here

from datetime import UTC, datetime, timedelta

import pytest
from returns.result import Failure, Success

from app.features.auth.adapters.outbound.mongodb.porttest.in_memory import (
    InMemoryAuthAccountStore,
)
from app.features.auth.application.dto.authentication import NewAuthAccount
from app.features.auth.domain.errors import AuthConflictError, AuthNotFoundError
from app.features.auth.domain.tenancy import LegalRole

_DEFAULT_PASSWORD_HASH = "$argon2id$v=19$m=65536,t=3,p=4$first"


def _new_account(
    email: str = "Ada@example.com", password_hash: str | None = _DEFAULT_PASSWORD_HASH
) -> NewAuthAccount:
    return NewAuthAccount(
        email=email,
        password_hash=password_hash,
        full_name="Ada Lovelace",
    )


@pytest.mark.asyncio
async def test_create_finds_by_email_and_id_case_insensitively() -> None:
    store = InMemoryAuthAccountStore()

    created = await store.create(_new_account("Ada@example.com"))
    assert isinstance(created, Success)
    account = created.unwrap()
    assert account.email == "ada@example.com"  # stored lowercased
    assert account.is_verified is False

    by_email = await store.find_by_email("ADA@example.com")
    assert isinstance(by_email, Success)
    by_email_account = by_email.unwrap()
    assert by_email_account is not None
    assert by_email_account.id == account.id

    by_id = await store.find_by_id(account.id)
    assert isinstance(by_id, Success)
    assert by_id.unwrap() == account

    missing_email = await store.find_by_email("nobody@example.com")
    assert isinstance(missing_email, Success)
    assert missing_email.unwrap() is None
    missing_id = await store.find_by_id("507f1f77bcf86cd799439099")
    assert isinstance(missing_id, Success)
    assert missing_id.unwrap() is None


@pytest.mark.asyncio
async def test_create_conflicts_on_duplicate_email() -> None:
    store = InMemoryAuthAccountStore()
    first = await store.create(_new_account())
    second = await store.create(_new_account())

    assert isinstance(first, Success)
    assert isinstance(second, Failure)
    assert isinstance(second.failure(), AuthConflictError)


@pytest.mark.asyncio
async def test_email_exists_reflects_registrations() -> None:
    store = InMemoryAuthAccountStore()

    before = await store.email_exists("ada@example.com")
    assert isinstance(before, Success) and before.unwrap() is False

    await store.create(_new_account("Ada@example.com"))
    after = await store.email_exists("ADA@example.com")
    assert isinstance(after, Success) and after.unwrap() is True


@pytest.mark.asyncio
async def test_verification_token_flow_sets_finds_and_clears_on_verify() -> None:
    store = InMemoryAuthAccountStore()
    created = await store.create(_new_account())
    account = created.unwrap()

    token_hash = "verification-hash-1"
    set_token = await store.set_verification_token_hash(account.id, token_hash)
    assert isinstance(set_token, Success)

    found = await store.find_by_verification_token_hash(token_hash)
    assert isinstance(found, Success)
    found_account = found.unwrap()
    assert found_account is not None
    assert found_account.id == account.id

    verified = await store.mark_email_verified(account.id)
    assert isinstance(verified, Success)

    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.is_verified is True
    assert refreshed_account.verification_token_hash is None

    stale = await store.find_by_verification_token_hash(token_hash)
    assert isinstance(stale, Success)
    assert stale.unwrap() is None


@pytest.mark.asyncio
async def test_password_hash_is_replaced_in_place() -> None:
    store = InMemoryAuthAccountStore()
    account = (await store.create(_new_account())).unwrap()

    replaced = await store.replace_password_hash(account.id, "$argon2id$rehashed")
    assert isinstance(replaced, Success)

    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.password_hash == "$argon2id$rehashed"

    missing = await store.replace_password_hash("507f1f77bcf86cd799439099", "x")
    assert isinstance(missing, Failure)
    assert isinstance(missing.failure(), AuthNotFoundError)


@pytest.mark.asyncio
async def test_reset_token_flow_consumes_atomically() -> None:
    store = InMemoryAuthAccountStore()
    account = (await store.create(_new_account())).unwrap()
    token_hash = "reset-hash-1"

    set_token = await store.set_reset_token(
        account.id, token_hash, datetime.now(UTC) + timedelta(minutes=10)
    )
    assert isinstance(set_token, Success)

    found = await store.find_by_reset_token_hash(token_hash)
    assert isinstance(found, Success)
    found_account = found.unwrap()
    assert found_account is not None
    assert found_account.id == account.id

    wrong_hash = await store.consume_reset_token_and_replace_password(
        account.id, "not-the-hash", "$argon2id$new"
    )
    assert isinstance(wrong_hash, Failure)
    assert isinstance(wrong_hash.failure(), AuthNotFoundError)

    consumed = await store.consume_reset_token_and_replace_password(
        account.id, token_hash, "$argon2id$new"
    )
    assert isinstance(consumed, Success)

    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.password_hash == "$argon2id$new"
    assert refreshed_account.reset_token_hash is None

    reused = await store.find_by_reset_token_hash(token_hash)
    assert isinstance(reused, Success)
    assert reused.unwrap() is None

    # A single reset token per account: re-arming with an expired one and
    # consuming it fails on the expiry check (the hash matches here).
    expired = await store.set_reset_token(
        account.id, "reset-hash-expired", datetime.now(UTC) - timedelta(minutes=1)
    )
    assert isinstance(expired, Success)
    expired_consume = await store.consume_reset_token_and_replace_password(
        account.id, "reset-hash-expired", "$argon2id$new"
    )
    assert isinstance(expired_consume, Failure)


@pytest.mark.asyncio
async def test_profile_and_avatar_updates_persist() -> None:
    store = InMemoryAuthAccountStore()
    account = (await store.create(_new_account())).unwrap()

    renamed = await store.update_profile(account.id, full_name="Ada King, Countess of Lovelace")
    assert isinstance(renamed, Success)
    assert renamed.unwrap().full_name == "Ada King, Countess of Lovelace"

    avatar = await store.set_avatar_url(account.id, "https://cdn.example.test/ada.png")
    assert isinstance(avatar, Success)
    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.avatar_url == "https://cdn.example.test/ada.png"

    cleared = await store.set_avatar_url(account.id, None)
    assert isinstance(cleared, Success)
    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.avatar_url is None


@pytest.mark.asyncio
async def test_oauth_lifecycle_link_find_idempotent_conflicts_and_unlink() -> None:
    store = InMemoryAuthAccountStore()
    ada = (await store.create(_new_account("ada@example.com"))).unwrap()
    # No password: OAuth is grace's only sign-in method, so the unlink guard
    # must refuse to remove it.
    grace = (await store.create(_new_account("grace@example.com", password_hash=None))).unwrap()

    linked = await store.link_oauth_account(ada.id, "google", "google-sub-1", "ada@google.test")
    assert isinstance(linked, Success)

    found = await store.find_by_oauth_identity("google", "google-sub-1")
    assert isinstance(found, Success)
    found_account = found.unwrap()
    assert found_account is not None
    assert found_account.id == ada.id

    # Repeating the exact provider/user-id pair is idempotent.
    repeat = await store.link_oauth_account(ada.id, "google", "google-sub-1", "ada@google.test")
    assert isinstance(repeat, Success)

    # Replacing the provider's identity on the same account conflicts.
    replaced = await store.link_oauth_account(ada.id, "google", "google-sub-2", "ada@google.test")
    assert isinstance(replaced, Failure)
    assert isinstance(replaced.failure(), AuthConflictError)

    # The same identity cannot bind to a different account.
    stolen = await store.link_oauth_account(grace.id, "google", "google-sub-1", None)
    assert isinstance(stolen, Failure)
    assert isinstance(stolen.failure(), AuthConflictError)

    # A second provider can coexist; both remain linked.
    second = await store.link_oauth_account(ada.id, "github", "github-sub-1", None)
    assert isinstance(second, Success)

    unlinked = await store.unlink_oauth_account(ada.id, "google")
    assert isinstance(unlinked, Success)
    gone = await store.find_by_oauth_identity("google", "google-sub-1")
    assert isinstance(gone, Success)
    assert gone.unwrap() is None

    # Grace has no password and one provider: removing it must fail closed.
    await store.link_oauth_account(grace.id, "github", "github-sub-grace", None)
    last_method = await store.unlink_oauth_account(grace.id, "github")
    assert isinstance(last_method, Failure)
    assert isinstance(last_method.failure(), AuthConflictError)


@pytest.mark.asyncio
async def test_tenant_binding_revision_monotonic_cas() -> None:
    store = InMemoryAuthAccountStore()
    account = (await store.create(_new_account())).unwrap()

    first = await store.set_tenant_binding(
        account.id,
        tenant_id="tenant-1",
        legal_roles=(LegalRole.ANALYST,),
        tenant_role_revision=2,
    )
    assert isinstance(first, Success)

    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.tenant_id == "tenant-1"
    assert refreshed_account.tenant_role_revision == 2

    stale = await store.set_tenant_binding(
        account.id,
        tenant_id="tenant-1",
        legal_roles=(LegalRole.REVIEWER,),
        tenant_role_revision=1,
    )
    assert isinstance(stale, Failure)
    assert isinstance(stale.failure(), AuthConflictError)

    newer = await store.set_tenant_binding(
        account.id,
        tenant_id="tenant-1",
        legal_roles=(LegalRole.REVIEWER,),
        tenant_role_revision=3,
    )
    assert isinstance(newer, Success)
    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.legal_roles == (LegalRole.REVIEWER,)


@pytest.mark.asyncio
async def test_tenant_switch_is_always_accepted_even_at_lower_revision() -> None:
    """The revision counter is per tenant: switching tenants never rejects."""
    store = InMemoryAuthAccountStore()
    account = (await store.create(_new_account())).unwrap()

    await store.set_tenant_binding(
        account.id,
        tenant_id="tenant-1",
        legal_roles=(LegalRole.ANALYST,),
        tenant_role_revision=5,
    )
    switch = await store.set_tenant_binding(
        account.id,
        tenant_id="tenant-2",
        legal_roles=(LegalRole.CORPUS_ADMIN,),
        tenant_role_revision=1,
    )
    assert isinstance(switch, Success)
    refreshed = await store.find_by_id(account.id)
    assert isinstance(refreshed, Success)
    refreshed_account = refreshed.unwrap()
    assert refreshed_account is not None
    assert refreshed_account.tenant_id == "tenant-2"
    assert refreshed_account.tenant_role_revision == 1
