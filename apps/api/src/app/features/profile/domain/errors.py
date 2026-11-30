"""Profile feature typed errors."""

from enum import StrEnum
from typing import ClassVar, assert_never

from returns.result import Result

from app.kernel.errors import ErrorKind, FeatureError


class ProfileCode(StrEnum):
    OAUTH_CREDENTIAL_CHANGE = "OAUTH_CREDENTIAL_CHANGE"
    CURRENT_CREDENTIAL_INVALID = "CURRENT_CREDENTIAL_INVALID"
    CREDENTIAL_UNCHANGED = "CREDENTIAL_UNCHANGED"
    STORAGE_UNAVAILABLE = "PROFILE_STORAGE_UNAVAILABLE"
    AVATAR_UPLOAD_FAILED = "AVATAR_UPLOAD_FAILED"
    PERSISTENCE_ERROR = "PROFILE_PERSISTENCE_ERROR"
    SESSION_REVOCATION_ERROR = "PROFILE_SESSION_REVOCATION_ERROR"


class ProfileConflictError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.CONFLICT
    code: ClassVar[ProfileCode] = ProfileCode.CREDENTIAL_UNCHANGED
    retryable: ClassVar[bool] = False

    operation: str


class ProfileAuthenticationError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.AUTHENTICATION
    code: ClassVar[ProfileCode] = ProfileCode.CURRENT_CREDENTIAL_INVALID
    retryable: ClassVar[bool] = False


class ProfileValidationError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.VALIDATION
    code: ClassVar[ProfileCode] = ProfileCode.AVATAR_UPLOAD_FAILED


class ProfileInfrastructureError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.INFRASTRUCTURE
    code: ClassVar[ProfileCode] = ProfileCode.PERSISTENCE_ERROR
    retryable: ClassVar[bool] = True

    operation: str


class ProfileStorageError(FeatureError):
    kind: ClassVar[ErrorKind] = ErrorKind.INFRASTRUCTURE
    code: ClassVar[ProfileCode] = ProfileCode.STORAGE_UNAVAILABLE
    retryable: ClassVar[bool] = True


type ProfileError = (
    ProfileConflictError
    | ProfileAuthenticationError
    | ProfileValidationError
    | ProfileInfrastructureError
    | ProfileStorageError
)
type ProfileResult[T] = Result[T, ProfileError]


def assert_profile_error_handled(error: ProfileError) -> ProfileError:
    """Exhaustive guard for the profile error union.

    Every member is handled identically because HTTP status comes from
    ``error.kind``. The returned value is the same error; the point is the
    ``assert_never`` close, which makes adding a new error a type error at
    every terminal that calls this guard.
    """
    match error:
        case ProfileConflictError():
            return error
        case ProfileAuthenticationError():
            return error
        case ProfileValidationError():
            return error
        case ProfileInfrastructureError():
            return error
        case ProfileStorageError():
            return error
        case _ as never:
            assert_never(never)
