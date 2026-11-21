"""Mongo outbound adapter for pending role-change revocation projections."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, override

from beanie import PydanticObjectId
from beanie.odm.queries.update import UpdateResponse
from beanie.operators import Set
from pymongo.errors import PyMongoError
from returns.result import Failure, Success

from app.features.auth.adapters.outbound.mongodb.models import UserDocument
from app.features.auth.application.ports.pending_revocation import (
    PendingRevocationAccount,
    PendingRevocationAccountReader,
    PendingRevocationMarkerWriter,
)
from app.features.auth.domain.errors import AuthInfrastructureError
from app.platform.observability.logging import logger, trace_layer

if TYPE_CHECKING:
    from returns.result import Result

    from app.features.auth.domain.errors import AuthError

_SOURCE = "auth_pending_revocation_store"


def _project(document: UserDocument) -> PendingRevocationAccount:
    """Detach the only reconciliation fields that cross the application seam."""
    return PendingRevocationAccount(
        id=str(document.id),
        role_revision=document.role_revision,
        session_revocation_pending=document.session_revocation_pending,
        session_revocation_pending_at=document.session_revocation_pending_at,
    )


def _infrastructure_error(
    exc: Exception, *, operation: str, user_id: str
) -> AuthInfrastructureError:
    exc.add_note(f"operation={operation}, user_id={user_id}")
    logger.bind(operation=operation, user_id=user_id, error=str(exc)).exception(
        "auth_pending_revocation_store_failed"
    )
    return AuthInfrastructureError(
        message="Pending revocation account operation failed",
        details={"operation": operation},
        source=_SOURCE,
    )


class MongoPendingRevocationAccountStore(
    PendingRevocationAccountReader, PendingRevocationMarkerWriter
):
    """Reads pending markers and clears them with the same revision CAS as admin updates."""

    @override
    @trace_layer("repository")
    async def list_pending(self, limit: int, offset: int) -> list[PendingRevocationAccount]:
        documents = await (
            UserDocument.find(UserDocument.session_revocation_pending == True)  # noqa: E712
            .sort("session_revocation_pending_at", "updated_at")
            .skip(offset)
            .limit(limit)
            .to_list()
        )
        return [_project(document) for document in documents]

    @override
    @trace_layer("repository")
    async def count_pending(self) -> int:
        return await UserDocument.find(
            UserDocument.session_revocation_pending == True  # noqa: E712
        ).count()

    @override
    @trace_layer("repository")
    async def get(self, user_id: str) -> PendingRevocationAccount | None:
        if not PydanticObjectId.is_valid(user_id):
            return None
        document = await UserDocument.get(PydanticObjectId(user_id))
        return None if document is None else _project(document)

    @override
    @trace_layer("repository")
    async def clear_marker(
        self, account: PendingRevocationAccount, revision: int
    ) -> Result[PendingRevocationAccount, AuthError]:
        operation = "clear_pending_marker"
        if not PydanticObjectId.is_valid(account.id):
            return Failure(
                AuthInfrastructureError(
                    message="Invalid user identifier",
                    details={"operation": operation},
                    source=_SOURCE,
                )
            )
        try:
            document_id = PydanticObjectId(account.id)
            updated = await UserDocument.find_one(
                UserDocument.id == document_id,
                UserDocument.role_revision == revision,
                UserDocument.session_revocation_pending == True,  # noqa: E712
            ).update(
                Set(
                    {
                        UserDocument.session_revocation_pending: False,
                        UserDocument.session_revocation_pending_at: None,
                        UserDocument.updated_at: datetime.now(UTC),
                    }
                ),
                response_type=UpdateResponse.NEW_DOCUMENT,
            )
            if updated is not None:
                return Success(_project(updated))
            # A newer role change won the race; preserve its pending marker so
            # the newer revision's session invalidation remains retryable.
            current = await UserDocument.get(document_id)
            if current is None:
                return Failure(
                    AuthInfrastructureError(
                        message="User disappeared while clearing session revocation state",
                        details={"operation": operation},
                        source=_SOURCE,
                    )
                )
            return Success(_project(current))
        except PyMongoError as exc:
            return Failure(_infrastructure_error(exc, operation=operation, user_id=account.id))


__all__ = ["MongoPendingRevocationAccountStore"]
