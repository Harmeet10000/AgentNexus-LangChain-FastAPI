"""Application-owned contracts for auth session-index repair.

The runner owns policy, classification and reporting. This port carries only
transport-neutral values; store-specific mechanics belong to the outbound
adapter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from app.kernel.models import StrictModel

if TYPE_CHECKING:
    from collections.abc import Sequence


class SessionIndexStoreError(Exception):
    """Failure translated from the outbound store at its boundary.

    ``operation`` and ``cursor`` let the application keep its structured
    failure counters without importing store-specific error types or knowing
    store command names.
    """

    def __init__(
        self, message: str, *, operation: str, cursor: int | None = None
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.cursor = cursor


class IndexRef(StrictModel):
    """Opaque location and owning user for one session-membership index."""

    key: str
    user_id: str


class IndexSnapshot(StrictModel):
    """Transport-neutral view of one index and its session records."""

    ttl: int
    member_count: int
    members: tuple[str, ...]
    record_values: tuple[str | None, ...]
    deferred: bool = False


class IndexMutation(StrictModel):
    """Result of a CAS-guarded stale-member removal."""

    removed: int
    exists: bool
    ttl: int


class SessionRecordRef(StrictModel):
    """One session record observed during an orphan scan."""

    key: str
    raw_value: str | None
    error: str | None = None


class OrphanRestore(StrictModel):
    """Result of one CAS-guarded orphan membership restoration."""

    restored: bool
    ttl: int


class SessionIndexRepairStore(Protocol):
    """Outbound boundary for the bounded session-index repair use case."""

    async def scan_indexes(
        self, *, cursor: int, limit: int, scan_count: int
    ) -> tuple[int, tuple[IndexRef, ...]]: ...

    async def read_index(
        self,
        ref: IndexRef,
        *,
        member_limit: int,
        scan_count: int,
    ) -> IndexSnapshot: ...

    async def remove_stale_members(
        self,
        ref: IndexRef,
        stale_pairs: Sequence[tuple[str, str]],
        *,
        desired_ttl: int,
    ) -> IndexMutation: ...

    async def scan_sessions(
        self, *, cursor: int, limit: int, scan_count: int
    ) -> tuple[int, tuple[SessionRecordRef, ...]]: ...

    async def is_member(self, user_id: str, session_id: str) -> bool: ...

    async def restore_orphan(
        self, session_id: str, *, user_id: str, raw_value: str, ttl: int
    ) -> OrphanRestore: ...
