"""Application-owned ports for the personal-tenant provisioning use case.

The provisioner owns the transaction boundary. Every persistence method on
these ports runs inside that caller-owned scope and never begins, commits, or
rolls back a transaction of its own. The mirror writer is a separate narrow
best-effort seam; SQL remains authoritative for tenant roles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from app.features.auth.domain.tenancy import (
    LegalRole,  # noqa: TC001 — Pydantic resolves model fields at runtime
)
from app.kernel.models import StrictModel

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.features.auth.domain.errors import AuthResult


class TenantMirrorWriter(Protocol):
    """Narrow best-effort mirror seam; SQL stays authoritative for tenant roles."""

    async def set_tenant_binding(
        self,
        account_id: str,
        *,
        tenant_id: str,
        legal_roles: tuple[LegalRole, ...],
        tenant_role_revision: int | None = None,
        role_revision: int | None = None,
    ) -> AuthResult[None]: ...


class MembershipProjection(StrictModel):
    """Immutable SQL-authoritative membership values read back after upsert.

    The adapter normalizes stored role values before building this projection,
    so the application receives domain roles rather than an ORM row and never
    needs to know the persistence representation.
    """

    legal_roles: tuple[LegalRole, ...]
    role_revision: int


class PersonalTenantStore(Protocol):
    """Narrow persistence seam for the personal-tenant provisioning use case."""

    async def upsert_tenant(self, tenant_id: str, *, display_name: str) -> None: ...

    async def upsert_membership(
        self,
        tenant_id: str,
        user_id: str,
        *,
        legal_roles: tuple[LegalRole, ...],
        role_revision: int,
    ) -> None: ...

    async def get_membership(self, tenant_id: str, user_id: str) -> MembershipProjection | None: ...

    async def count_memberships_for_user(self, user_id: str) -> int: ...

    async def clear_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, role_revision: int
    ) -> bool: ...

    async def mark_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, error: str
    ) -> bool: ...


class PersonalTenantStoreFactory(Protocol):
    """Bind a store to one caller-owned session for the duration of a transaction."""

    def __call__(self, session: AsyncSession, /) -> PersonalTenantStore: ...
