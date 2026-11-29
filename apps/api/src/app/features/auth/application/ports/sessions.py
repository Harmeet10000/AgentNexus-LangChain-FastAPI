"""Application ports for auth session and OAuth-link persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from datetime import datetime

    from returns.result import Result

    from app.features.auth.application.dto.authentication import (
        OAuthLinkIntent,
        RefreshRotationOutcome,
        SessionData,
    )
    from app.features.auth.domain.errors import AuthError


class OAuthLinkIntentStore(Protocol):
    """Short-lived, Redis-backed OAuth account-link transaction seam."""

    async def create_oauth_link_intent(
        self,
        *,
        user_id: str,
        session_id: str,
        provider: str,
        authz_revision: int,
        state: str,
        account_email: str | None = None,
        ttl: int = 300,
    ) -> Result[None, AuthError]: ...

    async def get_oauth_link_intent(
        self, state: str
    ) -> Result[OAuthLinkIntent | None, AuthError]: ...

    async def complete_oauth_link_intent(
        self,
        *,
        state: str,
        provider_user_id: str,
        provider_email: str,
        full_name: str | None,
    ) -> Result[tuple[OAuthLinkIntent, str], AuthError]: ...

    async def get_oauth_link_candidate(
        self, action_token: str
    ) -> Result[OAuthLinkIntent | None, AuthError]: ...

    async def consume_oauth_link_candidate(
        self, action_token: str
    ) -> Result[OAuthLinkIntent | None, AuthError]: ...


class RefreshTokenStore(Protocol):
    """Refresh-family and session-record persistence seam."""

    async def create_refresh_family(
        self,
        *,
        family_id: str,
        user_id: str,
        session_id: str,
        device_id: str,
        authz_revision: int,
        token_id: str,
        token_secret: str,
        issued_at: datetime,
        expires_at: datetime,
        legacy: bool = False,
    ) -> Result[None, AuthError]: ...

    async def attach_refresh_family(
        self, *, session_id: str, family_id: str
    ) -> Result[None, AuthError]:
        """Bind a migrated legacy session to its newly-created family."""
        ...

    async def rotate_refresh_token(
        self,
        *,
        family_id: str,
        token_id: str,
        token_secret: str,
        child_token_id: str,
        child_token_secret: str,
        child_generation: int,
        expected_authz_revision: int,
        now: datetime,
        presented_generation: int | None = None,
    ) -> Result[RefreshRotationOutcome, AuthError]: ...

    async def revoke_refresh_family(
        self, family_id: str, *, reason: str, user_id: str, session_id: str
    ) -> Result[None, AuthError]: ...

    async def revoke_all_refresh_families(
        self, user_id: str, *, reason: str = "revoke_all_families"
    ) -> Result[list[str], AuthError]: ...

    async def store_session(self, session: SessionData) -> Result[None, AuthError]: ...

    async def get_session(self, session_id: str) -> Result[SessionData | None, AuthError]: ...

    async def revoke_session(
        self,
        session_id: str,
        user_id: str,
        reason: str = "logout",
    ) -> Result[None, AuthError]: ...

    async def get_user_sessions(self, user_id: str) -> Result[list[SessionData], AuthError]: ...

    async def revoke_all_user_sessions(
        self,
        user_id: str,
        except_session_id: str | None = None,
        reason: str = "revoke_all",
        authz_revision: int | None = None,
    ) -> Result[list[str], AuthError]: ...


class RefreshTokenRepository(OAuthLinkIntentStore, RefreshTokenStore, Protocol):
    """Complete session repository boundary used by auth application services."""
