"""Auth token claims DTO."""

from pydantic import BaseModel, ConfigDict


class TokenClaims(BaseModel):
    model_config = ConfigDict(frozen=True)

    sub: str
    jti: str
    sid: str | None
    role: str
    permissions: list[str]
    token_type: str
    scope: str = ""
    authz_revision: int | None = None
    device_id: str | None = None
    impersonated_by: str | None = None  # impersonation provenance
    audience: str | None = None
    family_id: str | None = None
    parent_jti: str | None = None
    refresh_generation: int | None = None
    refresh_secret: str | None = None
