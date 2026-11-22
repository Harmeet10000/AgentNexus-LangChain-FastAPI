"""Application-owned contracts for pending role-change session revocation.

The reconciler owns fencing decisions, retry policy and reporting. These ports
carry only transport-neutral values; Mongo documents, Redis keys, scripts,
TTLs, raw encodings and driver errors stay in outbound adapters.
"""

from __future__ import annotations

from datetime import datetime  # noqa: TC003 — Pydantic resolves model fields at runtime
from typing import TYPE_CHECKING, Protocol

from pydantic import Field

from app.kernel.models import StrictModel

if TYPE_CHECKING:
    from returns.result import Result

    from app.features.auth.domain.errors import AuthError


class PendingRevocationStateError(Exception):
    """Failure translated from a state adapter at its outbound boundary."""

    def __init__(self, message: str, *, operation: str, user_id: str | None = None) -> None:
        super().__init__(message)
        self.operation = operation
        self.user_id = user_id


class PendingRevocationAccount(StrictModel):
    """Persistence-neutral account state consumed by reconciliation."""

    id: str
    role_revision: int
    session_revocation_pending: bool
    session_revocation_pending_at: datetime | None = None


class PendingRevocationLease(StrictModel):
    """Opaque fencing identity returned by a lease adapter."""

    user_id: str
    owner_token: str


class RetryState(StrictModel):
    """Application-owned retry/backoff/poison state for one revision."""

    revision: int
    attempts: int = Field(default=0, ge=0)
    next_attempt_at: float = Field(default=0, ge=0)
    last_error_category: str | None = None
    poisoned: bool = False


class RetryStatePage(StrictModel):
    """Transport-neutral page of abandoned retry-state candidates."""

    cursor: int
    user_ids: tuple[str, ...]


class PendingRevocationAccountReader(Protocol):
    """Bounded discovery of accounts whose sessions await revocation."""

    async def list_pending(self, limit: int, offset: int) -> list[PendingRevocationAccount]: ...

    async def get(self, user_id: str) -> PendingRevocationAccount | None: ...

    async def count_pending(self) -> int: ...


class PendingRevocationMarkerWriter(Protocol):
    """CAS-guarded completion of one projected pending marker."""

    async def clear_marker(
        self, account: PendingRevocationAccount, revision: int
    ) -> Result[PendingRevocationAccount, AuthError]: ...


class PendingRevocationSessionRevoker(Protocol):
    """Epoch-fenced revocation of every active session for one account."""

    async def revoke_all(self, user_id: str, revision: int) -> Result[list[str], AuthError]: ...


class PendingRevocationCursorStore(Protocol):
    """Resume cursor for the bounded pending-account traversal."""

    async def read_offset(self) -> int: ...

    async def write_offset(self, offset: int, *, ttl_seconds: int) -> None: ...


class PendingRevocationLeaseStore(Protocol):
    """Lease acquisition, ownership checks and ownership-guarded release."""

    async def acquire(self, user_id: str, *, ttl_seconds: int) -> PendingRevocationLease | None: ...

    async def is_owner(self, lease: PendingRevocationLease) -> bool: ...

    async def release(self, lease: PendingRevocationLease) -> bool: ...


class PendingRevocationRetryStateStore(Protocol):
    """Retry/backoff/poison state guarded by an active lease."""

    async def read(self, user_id: str, revision: int) -> RetryState: ...

    async def write_if_owner(self, lease: PendingRevocationLease, state: RetryState) -> bool: ...

    async def delete_if_owner(self, lease: PendingRevocationLease) -> bool: ...


class PendingRevocationRetryGcStore(Protocol):
    """Cursor and candidate discovery for abandoned retry-state cleanup."""

    async def read_cursor(self) -> int: ...

    async def write_cursor(self, cursor: int, *, ttl_seconds: int) -> None: ...

    async def list_abandoned(self, *, cursor: int, limit: int) -> RetryStatePage: ...


__all__ = [
    "PendingRevocationAccount",
    "PendingRevocationAccountReader",
    "PendingRevocationCursorStore",
    "PendingRevocationLease",
    "PendingRevocationLeaseStore",
    "PendingRevocationMarkerWriter",
    "PendingRevocationRetryGcStore",
    "PendingRevocationRetryStateStore",
    "PendingRevocationSessionRevoker",
    "PendingRevocationStateError",
    "RetryState",
    "RetryStatePage",
]
