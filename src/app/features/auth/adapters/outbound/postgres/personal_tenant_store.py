"""Postgres outbound adapter for personal-tenant provisioning persistence.

This module owns every SQL statement used by personal-tenant provisioning:
the ``ON CONFLICT DO NOTHING`` upserts, the counted membership select, and the
durable mirror-marker writes. Transaction scope stays with the caller — the
store only issues statements against the session it is bound to.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.features.auth.adapters.outbound.postgres.models import Tenant, TenantMembership
from app.features.auth.adapters.outbound.postgres.tenancy_repository import (
    TenantMembershipRepository,
    normalize_legal_roles,
)
from app.features.auth.application.ports.personal_tenant import (
    MembershipProjection,
    PersonalTenantStore,
)

if TYPE_CHECKING:
    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.features.auth.domain.tenancy import LegalRole


class PostgresPersonalTenantStore(PersonalTenantStore):
    """SQL-backed store bound to a single caller-owned session."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @override
    async def upsert_tenant(self, tenant_id: str, *, display_name: str) -> None:
        """Insert the tenant if absent; a concurrent winner's row is preserved."""
        await self._session.execute(
            pg_insert(Tenant)
            .values(id=tenant_id, display_name=display_name, self_review_allowed=True)
            .on_conflict_do_nothing(index_elements=[Tenant.id])
        )

    @override
    async def upsert_membership(
        self,
        tenant_id: str,
        user_id: str,
        *,
        legal_roles: tuple[LegalRole, ...],
        role_revision: int,
    ) -> None:
        """Insert the membership if absent, staging the durable reconcile marker.

        Existing rows are never overwritten: SQL membership authority wins over
        a retried or concurrent provisioning attempt. ``mirror_sync_pending``
        is set on insert only, so the marker survives a crash between the SQL
        commit and the best-effort Mongo mirror write.
        """
        normalized = [role.value for role in normalize_legal_roles(legal_roles)]
        await self._session.execute(
            pg_insert(TenantMembership)
            .values(
                tenant_id=tenant_id,
                user_id=user_id,
                legal_role=normalized[0],
                legal_roles=normalized,
                role_revision=max(0, role_revision),
                mirror_sync_pending=True,
            )
            .on_conflict_do_nothing(
                index_elements=[TenantMembership.tenant_id, TenantMembership.user_id]
            )
        )

    @override
    async def get_membership(self, tenant_id: str, user_id: str) -> MembershipProjection | None:
        membership = await self._session.get(TenantMembership, (tenant_id, user_id))
        if membership is None:
            return None
        return MembershipProjection(
            legal_roles=normalize_legal_roles(membership.legal_roles),
            role_revision=membership.role_revision,
        )

    @override
    async def count_memberships_for_user(self, user_id: str) -> int:
        statement: Select[tuple[int]] = (
            select(func.count())
            .select_from(TenantMembership)
            .where(TenantMembership.user_id == user_id)
        )
        return int((await self._session.execute(statement)).scalar_one())

    @override
    async def clear_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, role_revision: int
    ) -> bool:
        """Clear the marker only when SQL authority has not moved meanwhile."""
        return await TenantMembershipRepository(self._session).clear_mirror_sync_pending(
            tenant_id, user_id, role_revision=role_revision
        )

    @override
    async def mark_mirror_sync_pending(self, tenant_id: str, user_id: str, *, error: str) -> bool:
        """Refresh the pending marker's diagnostic after a failed mirror write."""
        return await TenantMembershipRepository(self._session).mark_mirror_sync_pending(
            tenant_id, user_id, error=error
        )


def build_personal_tenant_store(session: AsyncSession) -> PersonalTenantStore:
    """Compose the SQL store bound to one caller-owned session."""
    return PostgresPersonalTenantStore(session)
