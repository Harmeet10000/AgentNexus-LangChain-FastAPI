"""Synchronous, transport-neutral surface of the auth feature.

Only immutable auth DTOs, application ports, and auth application operations
are exported here. Concrete collaborators are intentionally not re-exported;
composition belongs to the caller's wiring layer.
"""

from app.features.auth.application.dto.public import (
    AccountRead,
    ImpersonationToken,
    PasswordChange,
    ProfileMutation,
    RoleAdministration,
    SessionRevocation,
    StatusAdministration,
)
from app.features.auth.application.public_operations import (
    CredentialAccountPort,
    PasswordHasher,
    ProfileAccountPort,
    SessionPort,
    change_password,
    get_account_by_email,
    get_account_by_id,
    issue_impersonation_token,
    mutate_profile,
    revoke_all_sessions,
    revoke_session,
    set_account_status,
    update_account_role,
)
from app.features.auth.domain.enums import UserRole
from app.features.auth.domain.tenancy import LegalRole

__all__ = [
    "AccountRead",
    "CredentialAccountPort",
    "ImpersonationToken",
    "LegalRole",
    "PasswordChange",
    "PasswordHasher",
    "ProfileAccountPort",
    "ProfileMutation",
    "RoleAdministration",
    "SessionPort",
    "SessionRevocation",
    "StatusAdministration",
    "UserRole",
    "change_password",
    "get_account_by_email",
    "get_account_by_id",
    "issue_impersonation_token",
    "mutate_profile",
    "revoke_all_sessions",
    "revoke_session",
    "set_account_status",
    "update_account_role",
]
