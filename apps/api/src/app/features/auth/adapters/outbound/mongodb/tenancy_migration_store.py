"""Mongo outbound adapter for the personal-tenant migration use case.

Only this module touches ``UserDocument`` and the Mongo driver. It projects
documents into application-owned values and translates backend failures into
``MigrationPersistenceError`` without changing their reported class name.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, override

from beanie import PydanticObjectId
from pymongo.errors import PyMongoError

from app.features.auth.adapters.outbound.mongodb.models import UserDocument
from app.features.auth.application.ports.tenancy_migration import (
    MigrationAccount,
    MigrationAccountStore,
    MigrationPersistenceError,
)
from app.features.auth.domain.tenancy import LegalRole

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Iterable


@asynccontextmanager
async def _translated() -> AsyncGenerator[None, None]:
    """Translate Mongo/coercion failures at the adapter boundary."""
    try:
        yield
    except MigrationPersistenceError:
        raise
    except (PyMongoError, TypeError, ValueError) as exc:
        raise MigrationPersistenceError(str(exc), source_error_type=type(exc).__name__) from exc


def _raw_roles(value: Iterable[LegalRole | str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(role.value if isinstance(role, LegalRole) else str(role) for role in value)


def _int_or_zero(value: int | str | None) -> int:
    return 0 if value is None else int(value)


def _optional_int(value: int | str | None) -> int | None:
    return None if value is None else int(value)


class MongoTenancyMigrationStore(MigrationAccountStore):
    """Mongo document access limited to migration-owned account fields."""

    @override
    async def iter_accounts(self) -> AsyncIterator[MigrationAccount]:
        try:
            async for document in UserDocument.find_all():
                yield MigrationAccount(
                    id=str(document.id),
                    tenant_id=document.tenant_id,
                    legal_roles=_raw_roles(document.legal_roles),
                    role_revision=_int_or_zero(document.role_revision),
                    tenant_role_revision=_optional_int(document.tenant_role_revision),
                    is_active=bool(document.is_active),
                )
        except MigrationPersistenceError:
            raise
        except (PyMongoError, TypeError, ValueError) as exc:
            raise MigrationPersistenceError(str(exc), source_error_type=type(exc).__name__) from exc

    @override
    async def save_binding(
        self,
        account_id: str,
        *,
        tenant_id: str,
        legal_roles: tuple[LegalRole, ...],
        tenant_role_revision: int,
    ) -> None:
        async with _translated():
            document = await UserDocument.get(PydanticObjectId(account_id))
            if document is None:
                message = "Mongo account missing during tenant migration"
                raise MigrationPersistenceError(message, source_error_type="LookupError")
            document.tenant_id = tenant_id
            document.legal_roles = legal_roles
            document.tenant_role_revision = tenant_role_revision
            await document.save()


def build_migration_account_store() -> MigrationAccountStore:
    """Compose the Mongo account store used by one migration invocation."""
    return MongoTenancyMigrationStore()


__all__ = ["MongoTenancyMigrationStore", "build_migration_account_store"]
