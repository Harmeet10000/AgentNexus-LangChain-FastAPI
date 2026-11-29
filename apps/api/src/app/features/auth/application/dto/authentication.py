"""Application-owned authentication request and response models."""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.features.auth.domain.enums import UserRole
from app.features.auth.domain.tenancy import LegalRole, ProvisioningState


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: Annotated[str, Field(min_length=8, max_length=128)]
    full_name: Annotated[str | None, Field(default=None, max_length=256)]

    @field_validator("password")
    @classmethod
    def password_strong_enough(cls, v: str) -> str:
        if not any(c.isupper() for c in v):
            msg = "Must contain at least one uppercase letter"
            raise ValueError(msg)
        if not any(c.isdigit() for c in v):
            msg = "Must contain at least one digit"
            raise ValueError(msg)
        return v


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: Annotated[str, Field(min_length=1, max_length=128)]
    device_name: Annotated[str | None, Field(default=None, max_length=128)]


class TokenResponse(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True, serialize_by_alias=True)

    access_token: str = Field(serialization_alias="accessToken")
    refresh_token: str = Field(serialization_alias="refreshToken")
    token_type: str = Field(default="bearer", serialization_alias="tokenType")
    expires_in: int = Field(serialization_alias="expiresIn")


class UserResponse(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True, serialize_by_alias=True)

    id: str
    email: str
    full_name: str | None = Field(default=None, serialization_alias="fullName")
    avatar_url: str | None = Field(default=None, serialization_alias="avatarUrl")
    role: str
    is_verified: bool = Field(serialization_alias="isVerified")
    is_active: bool = Field(serialization_alias="isActive")
    created_at: datetime = Field(serialization_alias="createdAt")


class SessionResponse(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True, serialize_by_alias=True)

    session_id: str = Field(serialization_alias="sessionId")
    device_id: str = Field(serialization_alias="deviceId")
    device_name: str | None = Field(default=None, serialization_alias="deviceName")
    ip_address: str | None = Field(default=None, serialization_alias="ipAddress")
    user_agent: str | None = Field(default=None, serialization_alias="userAgent")
    created_at: datetime = Field(serialization_alias="createdAt")
    expires_at: datetime = Field(serialization_alias="expiresAt")
    is_current: bool = Field(default=False, serialization_alias="isCurrent")


class SessionData(BaseModel):
    """Redis-serializable session record. Frozen for safe pipeline use."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    user_id: str
    device_id: str
    created_at: datetime
    expires_at: datetime
    ttl: int
    authz_revision: int = 0
    family_id: str | None = None
    device_name: str | None = None
    ip_address: str | None = None
    user_agent: str | None = None


class RefreshRotationOutcome(BaseModel):
    """Result of the Redis Lua refresh-token rotation protocol."""

    status: str
    family_id: str
    generation: int | None = None
    user_id: str | None = None
    session_id: str | None = None
    device_id: str | None = None
    authz_revision: int | None = None
    expires_at: int | None = None


class OAuthLinkIntent(BaseModel):
    """Short-lived, Redis-backed account-link transaction.

    The raw OAuth state and action token are never persisted.  The state key
    and action key are SHA-256 digests, while this value binds the provider
    callback to the authenticated session and authorization generation.
    """

    model_config = ConfigDict(frozen=True)

    state_digest: str
    user_id: str
    session_id: str
    provider: str
    # The local email at link start is part of the transaction binding.  It
    # prevents an account-email change between callback and confirmation from
    # silently changing which local identity the provider assertion applies to.
    account_email: str | None = None
    authz_revision: int
    created_at: datetime
    expires_at: datetime
    action_digest: str | None = None
    provider_user_id: str | None = None
    provider_email: str | None = None
    full_name: str | None = None

    @property
    def ready_for_confirmation(self) -> bool:
        return self.action_digest is not None and self.provider_user_id is not None


class OAuthAccountInput(BaseModel):
    """Provider identity to attach while creating or linking an account."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    provider_user_id: str
    provider_email: str | None = None


class AuthAccount(BaseModel):
    """Immutable authentication-owned account state.

    Returned by the account store; never a Beanie Document.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    email: str
    full_name: str | None
    password_hash: str | None
    is_active: bool
    is_verified: bool
    role: UserRole
    tenant_id: str = ""
    legal_roles: tuple[LegalRole, ...] = (LegalRole.ANALYST,)
    permissions: frozenset[str]
    # Platform/session authorization generation.  Kept separate from the SQL
    # tenant membership generation below.
    role_revision: int = 0
    tenant_role_revision: int = 0
    # Personal-tenant provisioning lifecycle.  New accounts are written with an
    # explicit ``pending``; only a revision-monotonic mirror sync completes it.
    provisioning_state: ProvisioningState = ProvisioningState.COMPLETED
    session_revocation_pending: bool = False
    session_revocation_pending_at: datetime | None = None
    avatar_url: str | None = None
    oauth_accounts: tuple[OAuthAccountInput, ...] = ()
    oauth_providers: tuple[str, ...] = ()
    verification_token_hash: str | None = None
    reset_token_hash: str | None = None
    reset_token_expires_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class NewAuthAccount(BaseModel):
    """Input for creating a new account."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    email: str
    password_hash: str | None
    full_name: str | None = None
    role: UserRole = UserRole.USER
    tenant_id: str | None = None
    legal_roles: tuple[LegalRole, ...] = (LegalRole.ANALYST,)
    tenant_role_revision: int = 0
    provisioning_state: ProvisioningState = ProvisioningState.COMPLETED
    is_verified: bool = False
    is_active: bool = True
    verification_token_hash: str | None = None
    oauth_account: OAuthAccountInput | None = None


class OAuthLinkConfirmationResponse(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True, serialize_by_alias=True)

    action_token: str = Field(serialization_alias="actionToken")
    provider: str
    provider_email: str = Field(serialization_alias="providerEmail")
    provider_user_id: str = Field(serialization_alias="providerUserId")
    full_name: str | None = Field(default=None, serialization_alias="fullName")
    expires_at: datetime = Field(serialization_alias="expiresAt")
