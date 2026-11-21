"""Redis outbound adapter for pending role-change session revocation."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from app.features.auth.adapters.persistence.mongodb.account_repository import RefreshTokenRepository
from app.features.auth.application.ports.pending_revocation import PendingRevocationSessionRevoker

if TYPE_CHECKING:
    from returns.result import Result

    from app.features.auth.domain.errors import AuthError

_RECONCILE_REASON = "role_changed_reconciled"


class RedisPendingRevocationSessionRevoker(PendingRevocationSessionRevoker):
    """Adapts the epoch-fenced session repository to the reconciliation port."""

    def __init__(self, sessions: RefreshTokenRepository) -> None:
        self._sessions = sessions

    @override
    async def revoke_all(self, user_id: str, revision: int) -> Result[list[str], AuthError]:
        return await self._sessions.revoke_all_user_sessions(
            user_id=user_id,
            reason=_RECONCILE_REASON,
            authz_revision=revision,
        )


__all__ = ["RedisPendingRevocationSessionRevoker"]
