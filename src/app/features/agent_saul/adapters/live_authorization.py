"""Outbound adapter translating auth membership results to Saul's port."""

from returns.result import Failure

from app.features.agent_saul.application.ports.live_authorization import LiveAuthorization
from app.features.auth.adapters.persistence.postgres.tenancy_repository import TenantMembershipService


class AuthLiveAuthorizationReader:
    """Adapt auth's membership service without leaking its models inward."""

    def __init__(self, membership_service: TenantMembershipService) -> None:
        self._membership_service = membership_service

    async def read(self, *, tenant_id: str, user_id: str) -> LiveAuthorization | None:
        result = await self._membership_service.get_live_authorization(
            tenant_id=tenant_id,
            user_id=user_id,
        )
        if isinstance(result, Failure):
            return None
        roles, self_review_allowed, role_revision = result.unwrap()
        return LiveAuthorization(
            legal_roles=tuple(role.value for role in roles),
            self_review_allowed=self_review_allowed,
            role_revision=role_revision,
        )
