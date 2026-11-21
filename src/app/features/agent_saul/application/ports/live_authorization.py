"""Application contract for re-reading authorization during HITL resume."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict


class LiveAuthorization(BaseModel, frozen=True):
    """Current tenant authorization projection, independent of auth models."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    legal_roles: tuple[str, ...]
    self_review_allowed: bool
    role_revision: int


class LiveAuthorizationReader(Protocol):
    """Read current authorization for a user in a tenant."""

    async def read(self, *, tenant_id: str, user_id: str) -> LiveAuthorization | None:
        """Return authorization, or ``None`` when authority lookup fails."""
        ...
