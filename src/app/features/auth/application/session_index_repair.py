"""Bounded, idempotent repair of Redis auth session membership indexes.

The session record is authoritative. An index is only a revocation/discovery
accelerator, so this repair never deletes a session record. Apply mode may
restore a valid orphan membership, while every membership removal is guarded
by an exact value comparison; a concurrent login that replaces the record
therefore cannot be removed by an older repair observation.

This module owns policy, classification, bounded orchestration and reporting.
All store-specific mechanics and errors are owned by the injected outbound
store.
"""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import Field, ValidationError

from app.features.auth.application.dto.authentication import SessionData
from app.features.auth.application.ports.session_index_repair import (
    IndexRef,
    SessionIndexRepairStore,
    SessionIndexStoreError,
)
from app.kernel.models import MutableModel, StrictModel
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from typing import Any


class RepairPolicy(StrictModel):
    """Transport-neutral bounds for one repair invocation."""

    batch_limit: int
    member_limit: int
    scan_count: int
    operation_timeout: float


class RepairRequest(StrictModel):
    """Transport-neutral invocation parameters for one bounded repair."""

    cursor: int = 0
    dry_run: bool = True
    orphan_cursor: int = 0
    orphan_limit: int = 0


class IndexRepair(StrictModel):
    """The observed and proposed state for one user-session index."""

    key: str
    user_id: str
    ttl_before: int
    ttl_after: int
    members_before: int
    live_members: int
    stale_members: int
    malformed_members: int
    removed_members: int = 0
    extended: bool = False
    deferred: bool = False
    error: str | None = None


class RepairSummary(MutableModel):
    """Serializable operational result for one bounded repair invocation."""

    dry_run: bool
    scanned_indexes: int = 0
    repaired_indexes: int = 0
    deferred_indexes: int = 0
    ttl_violations: int = 0
    memberships_removed: int = 0
    orphan_memberships_restored: int = 0
    malformed_records: int = 0
    orphan_sessions: int = 0
    failures: int = 0
    timed_out: int = 0
    complete: bool = False
    next_cursor: int = 0
    next_orphan_cursor: int = 0
    indexes: list[IndexRepair] = Field(default_factory=list)
    orphan_session_ids: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly report suitable for operators and CI."""
        return self.model_dump(mode="json")


class SessionIndexRepair:
    """Run a bounded repair through an injected outbound store."""

    def __init__(
        self,
        store: SessionIndexRepairStore,
        *,
        batch_limit: int = 100,
        member_limit: int = 1_000,
        scan_count: int = 100,
        operation_timeout: float = 2.0,
    ) -> None:
        if batch_limit < 1 or member_limit < 1 or scan_count < 1:
            message = "repair limits must be positive"
            raise ValueError(message)
        if operation_timeout <= 0:
            message = "operation_timeout must be positive"
            raise ValueError(message)
        self._store = store
        self._policy = RepairPolicy(
            batch_limit=batch_limit,
            member_limit=member_limit,
            scan_count=scan_count,
            operation_timeout=operation_timeout,
        )

    @staticmethod
    def _remaining_ttl(session: SessionData, now: datetime) -> int:
        expires_at = session.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        return max(0, math.ceil((expires_at - now).total_seconds()))

    @staticmethod
    def _request(
        *, cursor: int, dry_run: bool, orphan_cursor: int, orphan_limit: int
    ) -> RepairRequest:
        if cursor < 0 or orphan_cursor < 0 or orphan_limit < 0:
            message = "cursors and limits must not be negative"
            raise ValueError(message)
        return RepairRequest(
            cursor=cursor,
            dry_run=dry_run,
            orphan_cursor=orphan_cursor,
            orphan_limit=orphan_limit,
        )

    @staticmethod
    def _orphan_failure_event(operation: str) -> str:
        if operation == "orphan_scan":
            return "auth_session_index_orphan_scan_failed"
        if operation == "orphan_page":
            return "auth_session_index_orphan_page_failed"
        return "auth_session_index_orphan_failed"

    async def _inspect_index(
        self,
        ref: IndexRef,
        *,
        dry_run: bool,
    ) -> IndexRepair:
        async with asyncio.timeout(self._policy.operation_timeout):
            snapshot = await self._store.read_index(
                ref,
                member_limit=self._policy.member_limit,
                scan_count=self._policy.scan_count,
            )
            if snapshot.deferred:
                return IndexRepair(
                    key=ref.key,
                    user_id=ref.user_id,
                    ttl_before=snapshot.ttl,
                    ttl_after=snapshot.ttl,
                    members_before=snapshot.member_count,
                    live_members=0,
                    stale_members=0,
                    malformed_members=0,
                    deferred=True,
                )

            now = datetime.now(UTC)
            stale_pairs: list[tuple[str, str]] = []
            live_members = 0
            malformed_members = 0
            max_ttl = 0
            for session_id, raw_value in zip(
                snapshot.members, snapshot.record_values, strict=True
            ):
                raw_text = "" if raw_value is None else raw_value
                if raw_value is None:
                    stale_pairs.append((session_id, raw_text))
                    continue
                try:
                    session = SessionData.model_validate_json(raw_text)
                except ValidationError:
                    malformed_members += 1
                    stale_pairs.append((session_id, raw_text))
                    continue
                if session.session_id != session_id or session.user_id != ref.user_id:
                    malformed_members += 1
                    stale_pairs.append((session_id, raw_text))
                    continue
                remaining = self._remaining_ttl(session, now)
                if remaining == 0:
                    stale_pairs.append((session_id, raw_text))
                    continue
                live_members += 1
                max_ttl = max(max_ttl, remaining)

            ttl_after = (
                snapshot.ttl if snapshot.ttl == -1 else max(snapshot.ttl, max_ttl)
            )
            repair = IndexRepair(
                key=ref.key,
                user_id=ref.user_id,
                ttl_before=snapshot.ttl,
                ttl_after=ttl_after,
                members_before=snapshot.member_count,
                live_members=live_members,
                stale_members=len(stale_pairs),
                malformed_members=malformed_members,
                extended=snapshot.ttl >= 0 and max_ttl > snapshot.ttl,
            )
            if dry_run:
                return repair

            mutation = await self._store.remove_stale_members(
                ref,
                stale_pairs,
                desired_ttl=max_ttl,
            )
            return IndexRepair(
                key=repair.key,
                user_id=repair.user_id,
                ttl_before=repair.ttl_before,
                ttl_after=mutation.ttl if mutation.exists else -2,
                members_before=repair.members_before,
                live_members=repair.live_members,
                stale_members=repair.stale_members,
                malformed_members=repair.malformed_members,
                removed_members=mutation.removed,
                extended=mutation.ttl > repair.ttl_before,
                deferred=repair.deferred,
                error=repair.error,
            )

    async def _scan_orphans(self, request: RepairRequest, summary: RepairSummary) -> None:
        current = request.orphan_cursor
        checked = 0
        while checked < request.orphan_limit:
            try:
                current, records = await self._store.scan_sessions(
                    cursor=current,
                    limit=request.orphan_limit - checked,
                    scan_count=self._policy.scan_count,
                )
            except SessionIndexStoreError as exc:
                summary.failures += 1
                summary.next_orphan_cursor = (
                    exc.cursor if exc.cursor is not None else current
                )
                logger.bind(
                    error=str(exc),
                    cursor=summary.next_orphan_cursor,
                ).warning(self._orphan_failure_event(exc.operation))
                return

            if not records:
                if current == 0:
                    break
                continue

            for record in records:
                checked += 1
                if record.error is not None:
                    summary.failures += 1
                    continue
                if record.raw_value is None:
                    continue
                try:
                    session = SessionData.model_validate_json(record.raw_value)
                except ValidationError:
                    summary.malformed_records += 1
                    continue
                remaining = self._remaining_ttl(session, datetime.now(UTC))
                if remaining == 0:
                    continue
                try:
                    indexed = await self._store.is_member(session.user_id, session.session_id)
                except SessionIndexStoreError as exc:
                    summary.failures += 1
                    logger.bind(key=record.key, error=str(exc)).warning(
                        "auth_session_index_orphan_check_failed"
                    )
                    continue
                if not indexed:
                    summary.orphan_sessions += 1
                    if len(summary.orphan_session_ids) < 100:
                        summary.orphan_session_ids.append(session.session_id)
                    if request.dry_run:
                        continue
                    try:
                        async with asyncio.timeout(self._policy.operation_timeout):
                            restored = await self._store.restore_orphan(
                                session.session_id,
                                user_id=session.user_id,
                                raw_value=record.raw_value,
                                ttl=remaining,
                            )
                        if restored.restored:
                            summary.orphan_memberships_restored += 1
                    except TimeoutError:
                        summary.timed_out += 1
                        summary.failures += 1
                    except SessionIndexStoreError as exc:
                        summary.failures += 1
                        logger.bind(key=record.key, error=str(exc)).warning(
                            "auth_session_index_orphan_repair_failed"
                        )
            if current == 0 or checked >= request.orphan_limit:
                break
        summary.next_orphan_cursor = int(current)

    async def run(
        self,
        *,
        cursor: int = 0,
        dry_run: bool = True,
        orphan_cursor: int = 0,
        orphan_limit: int = 0,
    ) -> RepairSummary:
        """Repair at most ``batch_limit`` indexes and return a resumable report."""
        request = self._request(
            cursor=cursor,
            dry_run=dry_run,
            orphan_cursor=orphan_cursor,
            orphan_limit=orphan_limit,
        )
        summary = RepairSummary(dry_run=request.dry_run)
        current = request.cursor
        try:
            while summary.scanned_indexes < self._policy.batch_limit:
                current, refs = await self._store.scan_indexes(
                    cursor=current,
                    limit=self._policy.batch_limit - summary.scanned_indexes,
                    scan_count=self._policy.scan_count,
                )
                # The store treats COUNT as a hint and may return more than the
                # requested page size. Process the complete page rather than
                # advancing the cursor past unprocessed indexes.
                for ref in refs:
                    summary.scanned_indexes += 1
                    try:
                        repair = await self._inspect_index(ref, dry_run=request.dry_run)
                    except TimeoutError:
                        summary.timed_out += 1
                        summary.failures += 1
                        repair = IndexRepair(
                            key=ref.key,
                            user_id=ref.user_id,
                            ttl_before=-3,
                            ttl_after=-3,
                            members_before=0,
                            live_members=0,
                            stale_members=0,
                            malformed_members=0,
                            error="operation timed out",
                        )
                    except (SessionIndexStoreError, ValueError, ValidationError) as exc:
                        summary.failures += 1
                        repair = IndexRepair(
                            key=ref.key,
                            user_id=ref.user_id,
                            ttl_before=-3,
                            ttl_after=-3,
                            members_before=0,
                            live_members=0,
                            stale_members=0,
                            malformed_members=0,
                            error=str(exc),
                        )
                    summary.indexes.append(repair)
                    summary.malformed_records += repair.malformed_members
                    summary.memberships_removed += repair.removed_members
                    if repair.ttl_before >= 0 and repair.ttl_after > repair.ttl_before:
                        summary.ttl_violations += 1
                    if repair.deferred:
                        summary.deferred_indexes += 1
                    elif repair.error is None:
                        summary.repaired_indexes += 1
                if current == 0 or summary.scanned_indexes >= self._policy.batch_limit:
                    break
            summary.next_cursor = int(current)
            summary.complete = current == 0
            if request.orphan_limit:
                await self._scan_orphans(request, summary)
        except (TimeoutError, SessionIndexStoreError) as exc:
            summary.failures += 1
            logger.bind(error=str(exc), dry_run=request.dry_run).warning(
                "auth_session_index_repair_failed"
            )
        logger.bind(**summary.as_dict()).info("auth_session_index_repair_completed")
        return summary
