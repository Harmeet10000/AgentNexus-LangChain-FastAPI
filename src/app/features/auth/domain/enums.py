"""Auth role and permission vocabulary."""

from enum import StrEnum


class UserRole(StrEnum):
    ADMIN = "admin"
    MODERATOR = "moderator"
    USER = "user"


class Permission(StrEnum):
    USERS_READ = "users:read"
    USERS_WRITE = "users:write"
    USERS_DELETE = "users:delete"
    CONTENT_READ = "content:read"
    CONTENT_WRITE = "content:write"
    CONTENT_DELETE = "content:delete"
    ADMIN_PANEL = "admin:panel"
    PROFILE_READ = "profile:read"
    PROFILE_WRITE = "profile:write"


# Single source of truth for role → permission mapping.
# ADMIN uses frozenset(Permission) — automatically includes any Permission added later.
ROLE_PERMISSIONS: dict[UserRole, frozenset[Permission]] = {
    UserRole.ADMIN: frozenset(Permission),
    UserRole.MODERATOR: frozenset(
        {
            Permission.USERS_READ,
            Permission.CONTENT_READ,
            Permission.CONTENT_WRITE,
            Permission.CONTENT_DELETE,
            Permission.PROFILE_READ,
            Permission.PROFILE_WRITE,
        }
    ),
    UserRole.USER: frozenset(
        {
            Permission.CONTENT_READ,
            Permission.PROFILE_READ,
            Permission.PROFILE_WRITE,
        }
    ),
}
