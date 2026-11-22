"""Application-owned ports for auth tenancy migration and readiness checks.

The runner owns orchestration and report shape; adapters own Mongo documents,
SQL statements and ORM models. All values crossing a port are immutable,
persistence-neutral projections.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from app.features.auth.domain.tenancy import (
    LegalRole,  # noqa: TC001 — Pydantic resolves model fields at runtime
)
from app.kernel.models import StrictModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession


class MigrationPersistenceError(Exception):
    """Adapter-boundary failure carrying the source exception name for reports.

    Migration reports expose the backend error class in their serialized
    ``failures`` entries. Translating at the port must not change that wire
    contract, so adapters record the original name explicitly.
    """

    def __init__(self, message: str, *, source_error_type: str) -> None:
        super().__init__(message)
        self.source_error_type = source_error_type


class MigrationAccount(StrictModel):
    """One Mongo account as seen by the migration use case."""

    id: str
    tenant_id: str | None
    legal_roles: tuple[str, ...]
    role_revision: int
    tenant_role_revision: int | None
    is_active: bool


class MigrationMembership(StrictModel):
    """SQL-authoritative membership values used when repairing a Mongo mirror."""

    legal_roles: tuple[LegalRole, ...]
    role_revision: int


class ReadinessMembership(StrictModel):
    """Raw stored membership values needed to classify readiness failures."""

    tenant_id: str
    user_id: str
    legal_roles: tuple[str, ...]
    mirror_sync_pending: bool


class ReadinessSnapshot(StrictModel):
    """All SQL state needed for one readiness gate evaluation."""

    memberships: tuple[ReadinessMembership, ...]
    tenant_ids: frozenset[str]


class MigrationAccountStore(Protocol):
    """Read and write only the Mongo fields the migration use case owns."""

    def iter_accounts(self) -> AsyncIterator[MigrationAccount]: ...

    async def save_binding(
        self,
        account_id: str,
        *,
        tenant_id: str,
        legal_roles: tuple[LegalRole, ...],
        tenant_role_revision: int,
    ) -> None: ...


class MigrationAccountStoreFactory(Protocol):
    def __call__(self) -> MigrationAccountStore: ...


class MigrationTenantStore(Protocol):
    """Bound to one caller-owned SQL transaction during migration."""

    async def has_tenant(self, tenant_id: str) -> bool: ...

    async def ensure_tenant(self, tenant_id: str, *, display_name: str) -> None: ...

    async def get_membership(self, tenant_id: str, user_id: str) -> MigrationMembership | None: ...

    async def ensure_membership(
        self,
        tenant_id: str,
        user_id: str,
        *,
        legal_roles: tuple[LegalRole, ...],
        role_revision: int,
    ) -> None: ...

    async def clear_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, role_revision: int
    ) -> bool: ...

    async def mark_mirror_sync_pending(
        self, tenant_id: str, user_id: str, *, error: str
    ) -> bool: ...


class MigrationTenantStoreFactory(Protocol):
    def __call__(self, session: AsyncSession, /) -> MigrationTenantStore: ...


class TenantReadinessStore(Protocol):
    """Read-only SQL snapshot for the rollout readiness gate."""

    async def load_snapshot(self) -> ReadinessSnapshot: ...


class TenantReadinessStoreFactory(Protocol):
    def __call__(self, session: AsyncSession, /) -> TenantReadinessStore: ...
