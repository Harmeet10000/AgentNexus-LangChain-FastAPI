"""Application-owned authentication request and response models."""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.features.auth.domain.tenancy import LegalRole, ProvisioningState
from app.features.auth.domain.user import UserRole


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


class OAuthAccountInput(BaseModel):
    """Provider identity to attach while creating or linking an account."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    provider_user_id: str
    provider_email: str | None = None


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
