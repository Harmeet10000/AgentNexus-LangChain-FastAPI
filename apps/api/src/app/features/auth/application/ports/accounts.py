"""Application port for auth-owned account persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from datetime import datetime

    from returns.result import Result

    from app.features.auth.application.dto.authentication import AuthAccount, NewAuthAccount
    from app.features.auth.domain.errors import AuthError
    from app.features.auth.domain.tenancy import LegalRole


class AuthAccountStore(Protocol):
    """Persistence seam for authentication-owned account state."""

    async def find_by_email(self, email: str) -> Result[AuthAccount | None, AuthError]:
        """Find account by email.

        Returns:
            - Success(account) if found
            - Success(None) if not found (maps to "invalid credentials")
            - Failure(AuthInfrastructureError) on DB error
        """
        ...

    async def find_by_id(self, account_id: str) -> Result[AuthAccount | None, AuthError]:
        """Find account by ID.

        Returns:
            - Success(account) if found
            - Success(None) if not found
            - Failure(AuthInfrastructureError) on DB error
        """
        ...

    async def find_by_verification_token_hash(
        self, token_hash: str
    ) -> Result[AuthAccount | None, AuthError]:
        """Find account by verification token hash."""
        ...

    async def find_by_reset_token_hash(
        self, token_hash: str
    ) -> Result[AuthAccount | None, AuthError]:
        """Find account by password reset token hash."""
        ...

    async def create(self, account: NewAuthAccount) -> Result[AuthAccount, AuthError]:
        """Create a new account.

        Returns:
            - Success(AuthAccount) on success
            - Failure(AuthConflictError) if email exists
            - Failure(AuthInfrastructureError) on DB error
        """
        ...

    async def replace_password_hash(
        self, account_id: str, password_hash: str
    ) -> Result[None, AuthError]:
        """Replace password hash (transparent rehash on login)."""
        ...

    async def mark_email_verified(self, account_id: str) -> Result[None, AuthError]:
        """Mark email as verified and clear verification token."""
        ...

    async def set_verification_token_hash(
        self, account_id: str, token_hash: str
    ) -> Result[None, AuthError]:
        """Set new verification token hash (resend verification)."""
        ...

    async def set_reset_token(
        self,
        account_id: str,
        token_hash: str,
        expires_at: datetime,
    ) -> Result[None, AuthError]:
        """Set password reset token with expiry."""
        ...

    async def clear_reset_token(self, account_id: str) -> Result[None, AuthError]:
        """Clear password reset token after successful reset."""
        ...

    async def consume_reset_token_and_replace_password(
        self,
        account_id: str,
        expected_token_hash: str,
        new_password_hash: str,
    ) -> Result[None, AuthError]:
        """Atomically consume a valid reset token and replace the password.

        Single atomic operation: validates token hash and expiry, then
        replaces password hash and clears reset token state.
        """
        ...

    async def email_exists(self, email: str) -> Result[bool, AuthError]:
        """Check if email is already registered."""
        ...

    async def update_profile(
        self, account_id: str, *, full_name: str
    ) -> Result[AuthAccount, AuthError]:
        """Persist profile-owned fields and return the refreshed account."""
        ...

    async def set_avatar_url(
        self, account_id: str, avatar_url: str | None
    ) -> Result[None, AuthError]:
        """Persist the public avatar URL for an account."""
        ...

    async def link_oauth_account(
        self,
        account_id: str,
        provider: str,
        provider_user_id: str,
        provider_email: str | None,
    ) -> Result[None, AuthError]:
        """Link one provider identity to an existing account.

        A provider may occur at most once per account. Repeating the exact
        provider/user-id pair is idempotent; attempting to replace that
        provider's identity returns ``AuthConflictError``.
        """
        ...

    async def find_by_oauth_identity(
        self, provider: str, provider_user_id: str
    ) -> Result[AuthAccount | None, AuthError]:
        """Find the account that owns one provider subject, if any."""
        ...

    async def unlink_oauth_account(self, account_id: str, provider: str) -> Result[None, AuthError]:
        """Remove a provider identity when another sign-in method remains."""
        ...

    async def set_tenant_binding(
        self,
        account_id: str,
        *,
        tenant_id: str,
        legal_roles: tuple[LegalRole, ...],
        tenant_role_revision: int | None = None,
        role_revision: int | None = None,
    ) -> Result[None, AuthError]:
        """Synchronize the SQL-authoritative tenant membership mirror.

        Revision-monotonic compare-and-set: a mirror write whose tenant
        revision is older than the currently mirrored one is rejected so a
        stale writer can never overwrite newer authorization state.  A
        successful write also completes the account's provisioning lifecycle.
        """
        ...
