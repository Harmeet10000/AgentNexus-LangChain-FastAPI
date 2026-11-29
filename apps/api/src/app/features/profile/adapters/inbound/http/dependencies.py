"""Profile-local HTTP dependencies backed by composition-root auth wiring."""

from __future__ import annotations

from typing import Annotated, NamedTuple

from fastapi import Depends, Request


class ProfilePrincipal(NamedTuple):
    """Identity and session correlation needed by profile endpoints."""

    user_id: str
    session_id: str | None


async def get_profile_principal(request: Request) -> ProfilePrincipal:
    """Resolve the caller through the auth resolver bound at application startup."""
    state = request.app.state  # type: ignore[attr-defined]
    resolver = getattr(state, "profile_principal_resolver", None)
    if resolver is None:
        from app.utils import ServiceUnavailableException  # noqa: PLC0415

        message = "Authentication is unavailable"
        raise ServiceUnavailableException(message)
    user_id, session_id = await resolver(request)
    return ProfilePrincipal(user_id=user_id, session_id=session_id)


CurrentProfilePrincipal = Annotated[ProfilePrincipal, Depends(get_profile_principal)]
