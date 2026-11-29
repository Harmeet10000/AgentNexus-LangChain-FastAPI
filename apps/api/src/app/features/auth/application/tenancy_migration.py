"""Tenant migration and rollout readiness for legacy Mongo accounts.

Orchestration, counters and serialized report shape live here; every Mongo or
SQL operation is reached through application-owned ports. Adapters own
documents, ORM models and driver errors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field

from app.features.auth.application.ports.tenancy_migration import (
    MigrationPersistenceError,
)
from app.features.auth.domain.tenancy import LegalRole, normalize_legal_role, personal_tenant_id
from app.kernel.models import MutableModel
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.features.auth.application.ports.tenancy_migration import (
        MigrationAccount,
        MigrationAccountStore,
        MigrationAccountStoreFactory,
        MigrationTenantStoreFactory,
        ReadinessMembership,
        TenantReadinessStoreFactory,
    )


class TenantMigrationReport(MutableModel):
    """Counters and conflict details emitted by one migration invocation."""

    scanned: int = 0
    migrated: int = 0
    already_current: int = 0
    disabled: int = 0
    tenants_created: int = 0
    memberships_created: int = 0
    conflicts: list[dict[str, str]] = Field(default_factory=list)
    failures: list[dict[str, str]] = Field(default_factory=list)
    pending_mirror_sync: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping suitable for structured logs / CLI."""
        return self.model_dump(mode="json")


class TenantReadinessReport(MutableModel):
    """Rollout gate proving active accounts have valid SQL memberships.

    Team memberships are intentionally not a duplicate condition: an account
    may belong to many tenants.  Every active account must, however, retain a
    valid personal tenant for the compatibility/default path.
    """

    active_accounts: int = 0
    valid_accounts: int = 0
    missing_membership: list[str] = Field(default_factory=list)
    missing_personal_tenant: list[str] = Field(default_factory=list)
    duplicate_membership: list[str] = Field(default_factory=list)
    invalid_membership: list[str] = Field(default_factory=list)
    missing_tenant: list[str] = Field(default_factory=list)
    mirror_mismatch: list[str] = Field(default_factory=list)
    pending_mirror_sync: list[str] = Field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not any(
            (
                self.missing_membership,
                self.missing_personal_tenant,
                self.duplicate_membership,
                self.invalid_membership,
                self.missing_tenant,
                self.mirror_mismatch,
                self.pending_mirror_sync,
            )
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping suitable for operators and CI."""
        return {**self.model_dump(mode="json"), "ready": self.ready}


def migration_roles(account: MigrationAccount) -> tuple[LegalRole, ...]:
    """Return valid source roles, defaulting malformed/legacy accounts to analyst."""
    normalized: list[LegalRole] = []
    try:
        for role in account.legal_roles:
            value = normalize_legal_role(role)
            if value not in normalized:
                normalized.append(value)
    except (TypeError, ValueError):
        return (LegalRole.ANALYST,)
    return tuple(normalized or [LegalRole.ANALYST])


def _valid_stored_roles(roles: tuple[str, ...]) -> bool:
    """Mirror the old strict normalization used only by the readiness gate."""
    try:
        for role in roles:
            normalize_legal_role(role)
    except (TypeError, ValueError):
        return False
    return True


def _reported_error_name(exc: BaseException) -> str:
    """Keep backend class names in the serialized failure details."""
    if isinstance(exc, MigrationPersistenceError):
        return exc.source_error_type
    return type(exc).__name__


class PersonalTenantMigration:
    """One-account-at-a-time migration runner with dry-run support."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tenant_store_factory: MigrationTenantStoreFactory,
        account_store_factory: MigrationAccountStoreFactory,
        *,
        dry_run: bool = False,
    ) -> None:
        self._session_factory = session_factory
        self._tenant_store_factory = tenant_store_factory
        self._account_store_factory = account_store_factory
        self._dry_run = dry_run

    async def run(
        self, accounts: AsyncIterator[MigrationAccount] | None = None
    ) -> TenantMigrationReport:
        report = TenantMigrationReport()
        account_store = self._account_store_factory()
        source = accounts if accounts is not None else account_store.iter_accounts()
        async for account in source:
            report.scanned += 1
            user_id = account.id
            if not account.is_active:
                report.disabled += 1
            await self._migrate_user(account, account_store, user_id=user_id, report=report)
        return report

    async def _migrate_user(  # noqa: PLR0912
        self,
        account: MigrationAccount,
        account_store: MigrationAccountStore,
        *,
        user_id: str,
        report: TenantMigrationReport,
    ) -> None:
        expected_tenant = personal_tenant_id(user_id)
        current_tenant = account.tenant_id
        if current_tenant is not None and current_tenant != expected_tenant:
            report.conflicts.append(
                {
                    "user_id": user_id,
                    "kind": "existing_tenant",
                    "current_tenant_id": current_tenant,
                    "expected_tenant_id": expected_tenant,
                }
            )
            return

        source_roles = migration_roles(account)
        tenant_role_revision = account.tenant_role_revision
        if tenant_role_revision is None:
            tenant_role_revision = account.role_revision

        try:
            async with self._session_factory() as session, session.begin():
                store = self._tenant_store_factory(session)
                if not await store.has_tenant(expected_tenant):
                    if not self._dry_run:
                        await store.ensure_tenant(
                            expected_tenant, display_name=f"Personal tenant {user_id}"
                        )
                    report.tenants_created += 1
                membership = await store.get_membership(expected_tenant, user_id)
                if membership is None:
                    if not self._dry_run:
                        # ``tenant_role_revision`` is the SQL tenant authority.
                        # The fallback is only for rolling Mongo documents
                        # written before that mirror field existed.
                        await store.ensure_membership(
                            expected_tenant,
                            user_id,
                            legal_roles=source_roles,
                            role_revision=max(0, int(tenant_role_revision)),
                        )
                    report.memberships_created += 1
                elif not self._dry_run:
                    # SQL is authoritative on retry.  Do not overwrite a
                    # tenant-admin edit with stale Mongo values.
                    source_roles = membership.legal_roles
                    tenant_role_revision = membership.role_revision

            if self._dry_run:
                if current_tenant == expected_tenant:
                    report.already_current += 1
                else:
                    report.migrated += 1
                return

            await account_store.save_binding(
                user_id,
                tenant_id=expected_tenant,
                legal_roles=source_roles,
                tenant_role_revision=max(0, int(tenant_role_revision)),
            )
            async with self._session_factory() as session, session.begin():
                await self._tenant_store_factory(session).clear_mirror_sync_pending(
                    expected_tenant,
                    user_id,
                    role_revision=max(0, int(tenant_role_revision)),
                )
            if current_tenant == expected_tenant:
                report.already_current += 1
            else:
                report.migrated += 1
        except (MigrationPersistenceError, TypeError, ValueError) as exc:
            exc.add_note(f"user_id={user_id}, operation=personal_tenant_migration")
            logger.bind(user_id=user_id).exception("personal_tenant_migration_failed")
            try:
                async with self._session_factory() as session, session.begin():
                    marked = await self._tenant_store_factory(session).mark_mirror_sync_pending(
                        expected_tenant, user_id, error=str(exc)
                    )
                if marked:
                    report.pending_mirror_sync += 1
            except MigrationPersistenceError as marker_exc:
                marker_exc.add_note(f"user_id={user_id}, operation=mark_migration_mirror_pending")
                logger.bind(user_id=user_id).exception("personal_tenant_migration_marker_failed")
            report.failures.append(
                {
                    "user_id": user_id,
                    "error": _reported_error_name(exc),
                    "message": str(exc),
                }
            )


async def migrate_personal_tenants(
    session_factory: async_sessionmaker[AsyncSession],
    tenant_store_factory: MigrationTenantStoreFactory,
    account_store_factory: MigrationAccountStoreFactory,
    *,
    dry_run: bool = False,
) -> TenantMigrationReport:
    """Convenience entry point used by operational composition roots."""
    return await PersonalTenantMigration(
        session_factory, tenant_store_factory, account_store_factory, dry_run=dry_run
    ).run()


async def check_tenant_readiness(
    session_factory: async_sessionmaker[AsyncSession],
    account_store_factory: MigrationAccountStoreFactory,
    readiness_store_factory: TenantReadinessStoreFactory,
    *,
    accounts: AsyncIterator[MigrationAccount] | None = None,
) -> TenantReadinessReport:
    """Check every active Mongo account, including accounts with no documents."""
    report = TenantReadinessReport()
    source = accounts if accounts is not None else account_store_factory().iter_accounts()
    active_accounts = [account async for account in source if account.is_active]
    report.active_accounts = len(active_accounts)

    async with session_factory() as session:
        snapshot = await readiness_store_factory(session).load_snapshot()

    by_user: dict[str, list[ReadinessMembership]] = {}
    for membership in snapshot.memberships:
        by_user.setdefault(membership.user_id, []).append(membership)
    report.pending_mirror_sync.extend(
        membership.user_id for membership in snapshot.memberships if membership.mirror_sync_pending
    )

    for account in active_accounts:
        user_id = account.id
        expected_tenant = personal_tenant_id(user_id)
        user_memberships = by_user.get(user_id, [])
        if not user_memberships:
            report.missing_membership.append(user_id)
            continue
        personal = [m for m in user_memberships if m.tenant_id == expected_tenant]
        if not personal:
            report.missing_personal_tenant.append(user_id)
        elif expected_tenant not in snapshot.tenant_ids:
            report.missing_tenant.append(user_id)

        account_invalid = False
        for membership in user_memberships:
            if membership.tenant_id not in snapshot.tenant_ids:
                report.missing_tenant.append(user_id)
                account_invalid = True
            if not _valid_stored_roles(membership.legal_roles):
                account_invalid = True
        if account_invalid:
            report.invalid_membership.append(user_id)

        # Mongo is a mirror of the last selected membership, not a readiness
        # authority.  Only flag a mirror tenant that points outside SQL; a
        # valid team tenant is an acceptable last-active value.
        if account.tenant_id is not None and account.tenant_id not in {
            membership.tenant_id for membership in user_memberships
        }:
            report.mirror_mismatch.append(user_id)
        if (
            user_id not in report.pending_mirror_sync
            and user_id not in report.mirror_mismatch
            and not account_invalid
            and personal
            and expected_tenant in snapshot.tenant_ids
        ):
            report.valid_accounts += 1
    report.pending_mirror_sync = sorted(set(report.pending_mirror_sync))
    report.missing_tenant = sorted(set(report.missing_tenant))
    report.invalid_membership = sorted(set(report.invalid_membership))
    report.missing_personal_tenant = sorted(set(report.missing_personal_tenant))
    return report
