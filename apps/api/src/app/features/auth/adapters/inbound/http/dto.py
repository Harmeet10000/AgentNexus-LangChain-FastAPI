from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.features.auth.domain.tenancy import LegalRole

# ── Requests ──────────────────────────────────────────────────────────────────


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str


class LogoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str


class VerifyEmailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str


class ResendVerificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr


class ForgotPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    new_password: Annotated[str, Field(min_length=8, max_length=128)]

    @field_validator("new_password")
    @classmethod
    def password_strong_enough(cls, v: str) -> str:
        if not any(c.isupper() for c in v):
            msg = "Must contain at least one uppercase letter"
            raise ValueError(msg)
        if not any(c.isdigit() for c in v):
            msg = "Must contain at least one digit"
            raise ValueError(msg)
        return v


# ── Responses ─────────────────────────────────────────────────────────────────


class OAuthAuthorizeResponse(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True, serialize_by_alias=True)

    authorization_url: str = Field(serialization_alias="authorizationUrl")
    provider: str


class TenantChoiceResponse(BaseModel):
    model_config = ConfigDict(frozen=True, serialize_by_alias=True)

    tenant_id: str = Field(serialization_alias="tenantId")
    display_name: str = Field(serialization_alias="displayName")
    can_manage_corpus: bool = Field(serialization_alias="canManageCorpus")


class TenantChoicesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenants: list[TenantChoiceResponse]


class OAuthLinkConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: bool


class UpdateTenantMembershipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    legal_roles: tuple[LegalRole, ...] = (LegalRole.ANALYST,)
    expected_revision: int | None = Field(default=None, ge=0)


class UpdateSelfReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowed: bool
