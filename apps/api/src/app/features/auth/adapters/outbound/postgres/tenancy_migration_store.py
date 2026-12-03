"""Postgres outbound adapter for tenant migration and readiness persistence.

All SQL statements and ORM models for these use cases live here. The application
receives immutable projections and keeps ownership of transaction boundaries,
counters and report shape.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, override

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.features.auth.adapters.outbound.postgres.models import Tenant, TenantMembership
from app.features.auth.adapters.outbound.postgres.tenancy_repository import (
    TenantMembershipRepository,
    normalize_legal_roles,
)
from app.features.auth.application.ports.tenancy_migration import (
    MigrationMembership,
    MigrationPersistenceError,
    MigrationTenantStore,
    ReadinessMembership,
    ReadinessSnapshot,
    TenantReadinessStore,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.features.auth.domain.tenancy import LegalRole


@asynccontextmanager
async def _translated() -> AsyncGenerator[None, None]:
    """Translate SQL/coercion failures at the adapter boundary."""
    try:
        yield
    except MigrationPersistenceError:
        raise
    except (SQLAlchemyError, TypeError, ValueError) as exc:
        raise MigrationPersistenceError(str(exc), source_error_type=type(exc).__name__) from exc


class PostgresTenantMigrationStore(MigrationTenantStore, TenantReadinessStore):
    """SQL store bound to one caller-owned session."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @override
    async def has_tenant(self, tenant_id: str) -> bool:
        async with _translated():
            tenant = await TenantMembershipRepository(self._session).get_tenant(tenant_id)
            return tenant is not None

    @override
    async def ensure_tenant(self, tenant_id: str, *, display_name: str) -> None:
        async with _translated():
            await TenantMembershipRepository(self._session).ensure_tenant(
                tenant_id, display_name=display_name
            )

    @override
    async def get_membership(self, tenant_id: str, user_id: str) -> MigrationMembership | None:
        async with _translated():
            membership = await TenantMembershipRepository(self._session).get_membership(
                tenant_id, user_id
            )
            if membership is None:
                return None
            return MigrationMembership(
                legal_roles=normalize_legal_roles(membership.legal_roles),
                role_revision=membership.role_revision,
            )

    @override
    async def ensure_membership(
        self,
        tenant_id: str,
        user_id: str,
        *,
        legal_roles: tuple[LegalRole, ...],
        role_revision: int,
    ) -> None:
        async with _translated():
            await TenantMembershipRepository(self._session).ensure_membership(
                tenant_id,
                user_id,
                legal_roles=legal_roles,
                role_revision=role_revision,
            )

    @override
    async def clear_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, role_revision: int
    ) -> bool:
        async with _translated():
            return await TenantMembershipRepository(self._session).clear_mirror_sync_pending(
                tenant_id, user_id, role_revision=role_revision
            )

    @override
    async def mark_mirror_sync_pending(self, tenant_id: str, user_id: str, *, error: str) -> bool:
        async with _translated():
            return await TenantMembershipRepository(self._session).mark_mirror_sync_pending(
                tenant_id, user_id, error=error
            )

    @override
    async def load_snapshot(self) -> ReadinessSnapshot:
        async with _translated():
            memberships = tuple((await self._session.scalars(select(TenantMembership))).all())
            tenants = (await self._session.scalars(select(Tenant))).all()
            return ReadinessSnapshot(
                memberships=tuple(
                    ReadinessMembership(
                        tenant_id=membership.tenant_id,
                        user_id=membership.user_id,
                        legal_roles=tuple(membership.legal_roles or ()),
                        mirror_sync_pending=bool(membership.mirror_sync_pending),
                    )
                    for membership in memberships
                ),
                tenant_ids=frozenset(tenant.id for tenant in tenants),
            )


def build_migration_tenant_store(session: AsyncSession) -> MigrationTenantStore:
    """Bind the migration store to one caller-owned transaction."""
    return PostgresTenantMigrationStore(session)


def build_tenant_readiness_store(session: AsyncSession) -> TenantReadinessStore:
    """Bind the read-only readiness store to one caller-owned session."""
    return PostgresTenantMigrationStore(session)
