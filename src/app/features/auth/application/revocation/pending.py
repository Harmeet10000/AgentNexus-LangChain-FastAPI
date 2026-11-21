"""Durable reconciliation of role-change session revocation markers.

The request path remains the security boundary: a pending marker and the
authorization epoch prevent stale sessions from authorizing work. This module
is only eventual cleanup. It is intentionally scheduler- and store-agnostic so
Celery, the recovery command, and tests share the same fencing and retry
semantics.
"""

from __future__ import annotations

import secrets
import time
from asyncio import timeout
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from returns.result import Failure

from app.features.auth.application.ports.pending_revocation import RetryState
from app.kernel.models import ConfigModel, StrictModel
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from typing import Any

    from returns.result import Result

    from app.features.auth.application.ports.pending_revocation import (
        PendingRevocationAccount,
        PendingRevocationCursorStore,
        PendingRevocationLease,
        PendingRevocationLeaseStore,
        PendingRevocationRetryGcStore,
        PendingRevocationRetryStateStore,
        RetryStatePage,
    )
    from app.features.auth.domain.errors import AuthError


type AccountResult = Result[PendingRevocationAccount, AuthError]
type SessionRevocationResult = Result[list[str], AuthError]
type ListUsers = Callable[[int, int], Awaitable[list[PendingRevocationAccount]]]
type GetUser = Callable[[str], Awaitable[PendingRevocationAccount | None]]
type RevokeSessions = Callable[[str, int], Awaitable[SessionRevocationResult]]
type ClearMarker = Callable[[PendingRevocationAccount, int], Awaitable[AccountResult]]
type CountUsers = Callable[[], Awaitable[int]]


class PendingRevocationConfig(ConfigModel):
    """Bounded operational policy for one reconciliation pass."""

    batch_size: int = 50
    lease_seconds: int = 120
    max_attempts: int = 8
    backoff_base_seconds: int = 15
    backoff_max_seconds: int = 900
    jitter_seconds: int = 5
    oldest_alert_seconds: int = 300
    max_runtime_seconds: int = 45


class ReconciliationReport(StrictModel):
    scanned: int = 0
    attempted: int = 0
    succeeded: int = 0
    skipped: int = 0
    stale_revision: int = 0
    retryable_failure: int = 0
    permanent_failure: int = 0
    poisoned: int = 0
    oldest_pending_age_seconds: float = 0
    alert_oldest_pending: bool = False
    queue_depth: int = 0
    cleaned_retry_records: int = 0
    preview: tuple[dict[str, object], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping suitable for structured logs / CLI."""
        return self.model_dump(mode="json")


class PendingRevocationReconciler:
    """Process a bounded snapshot with store-backed leases and revision fencing."""

    def __init__(
        self,
        *,
        cursor_store: PendingRevocationCursorStore,
        lease_store: PendingRevocationLeaseStore,
        retry_state_store: PendingRevocationRetryStateStore,
        retry_gc_store: PendingRevocationRetryGcStore,
        list_pending: ListUsers,
        get_user: GetUser,
        revoke_sessions: RevokeSessions,
        clear_marker: ClearMarker,
        count_pending: CountUsers | None = None,
        config: PendingRevocationConfig | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        random: Callable[[int], int] = secrets.randbelow,
    ) -> None:
        self._cursor_store = cursor_store
        self._lease_store = lease_store
        self._retry_state_store = retry_state_store
        self._retry_gc_store = retry_gc_store
        self._list_pending = list_pending
        self._get_user = get_user
        self._revoke_sessions = revoke_sessions
        self._clear_marker = clear_marker
        self._count_pending = count_pending
        self._config = config or PendingRevocationConfig()
        self._clock = clock
        self._monotonic = monotonic
        self._random = random

    async def run(  # noqa: PLR0912, PLR0914 — bounded orchestration has explicit states
        self,
        *,
        user_id: str | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, object]:
        """Reconcile at most one bounded batch; safe to invoke on every beat."""
        started = self._monotonic()
        deadline = started + self._config.max_runtime_seconds
        offset = 0
        try:
            offset_raw = await self._await_budget(self._cursor_store.read_offset(), deadline)
            offset = max(0, int(cast("int", offset_raw)))
        except Exception as exc:  # noqa: BLE001 — state outage must not clear markers
            exc.add_note("operation=pending_reconcile, stage=cursor_read")
        if user_id is not None:
            selected = await self._get_user_with_deadline(user_id, deadline)
            users = [selected] if selected is not None else []
        else:
            users = await self._list_pending_with_deadline(
                self._config.batch_size, offset, deadline
            )
        queue_depth = len(users)
        if self._count_pending is not None:
            try:
                queue_depth = await self._count_with_deadline(deadline)
            except Exception as exc:  # noqa: BLE001 — depth is advisory; cleanup can continue
                exc.add_note("operation=pending_reconcile, stage=queue_depth")
        # The work page can start after the oldest entries because the cursor
        # deliberately advances past deferred/poisoned users. Read the head
        # separately so the alert describes the queue, not just this page.
        oldest_users = users if offset == 0 else []
        if not oldest_users and user_id is None and self._monotonic() < deadline:
            try:
                oldest_users = await self._list_pending_with_deadline(1, 0, deadline)
            except Exception as exc:  # noqa: BLE001 — alerting is advisory
                exc.add_note("operation=pending_reconcile, stage=oldest_pending_read")
        oldest = self._oldest_age(oldest_users)
        report = ReconciliationReport(
            scanned=len(users),
            oldest_pending_age_seconds=oldest,
            alert_oldest_pending=oldest >= self._config.oldest_alert_seconds,
            queue_depth=queue_depth,
        )
        if report.alert_oldest_pending:
            logger.bind(
                oldest_pending_age_seconds=oldest,
                queue_depth=queue_depth,
            ).warning("auth_pending_revocation_oldest_alert")

        for user in users:
            if self._monotonic() >= deadline:
                break
            if not user.session_revocation_pending:
                continue
            if dry_run:
                state = await self._read_retry_state(user.id, user.role_revision, deadline)
                preview = (
                    *report.preview,
                    {
                        "user_id": str(user.id),
                        "revision": user.role_revision,
                        "action": (
                            "deferred"
                            if (state.poisoned or state.next_attempt_at > self._clock())
                            and not force
                            else "would_revoke"
                        ),
                    },
                )
                report = report.model_copy(update={"preview": preview})
            result = await self._process_user(user, dry_run=dry_run, force=force, deadline=deadline)
            report = report.model_copy(
                update={
                    "attempted": report.attempted + result.get("attempted", 0),
                    "succeeded": report.succeeded + result.get("succeeded", 0),
                    "skipped": report.skipped + result.get("skipped", 0),
                    "stale_revision": report.stale_revision + result.get("stale_revision", 0),
                    "retryable_failure": report.retryable_failure
                    + result.get("retryable_failure", 0),
                    "permanent_failure": report.permanent_failure
                    + result.get("permanent_failure", 0),
                    "poisoned": report.poisoned + result.get("poisoned", 0),
                },
            )
        if user_id is None and not dry_run:
            # Mongo ``skip`` is not a stable cursor while successful users are
            # removed from the queue. Advance only through a page that made
            # no progress (for example, all users are in backoff); otherwise
            # restart at the head so a deletion cannot skip later users.
            next_offset = (
                offset + len(users)
                if len(users) >= self._config.batch_size
                and report.succeeded == 0
                and report.stale_revision == 0
                else 0
            )
            try:
                await self._await_budget(
                    self._cursor_store.write_offset(
                        next_offset, ttl_seconds=self._config.backoff_max_seconds * 4
                    ),
                    deadline,
                )
            except Exception as exc:  # noqa: BLE001 — cursor is advisory only
                exc.add_note("operation=pending_reconcile, stage=cursor_write")
            cleaned = await self._cleanup_abandoned_retry_records(deadline)
            report = report.model_copy(update={"cleaned_retry_records": cleaned})
        logger.bind(**report.as_dict()).info("auth_pending_revocation_reconciliation_finished")
        return report.as_dict()

    async def _cleanup_abandoned_retry_records(self, deadline: float) -> int:
        """Bounded garbage collection for users cleared outside this worker.

        The normal success path deletes retry state. This sweep handles an
        administrator completing the role change through another path or a
        user being deleted, while leaving records for pending users untouched.
        """
        cleaned = 0
        try:
            cursor_raw = await self._await_budget(self._retry_gc_store.read_cursor(), deadline)
            cursor = int(cast("int", cursor_raw) or 0)
            page = cast(
                "RetryStatePage",
                await self._await_budget(
                    self._retry_gc_store.list_abandoned(
                        cursor=cursor, limit=self._config.batch_size
                    ),
                    deadline,
                ),
            )
            await self._await_budget(
                self._retry_gc_store.write_cursor(
                    page.cursor, ttl_seconds=self._config.backoff_max_seconds * 4
                ),
                deadline,
            )
            for user_id in page.user_ids[: self._config.batch_size]:
                lease = cast(
                    "PendingRevocationLease | None",
                    await self._await_budget(
                        self._lease_store.acquire(
                            user_id, ttl_seconds=self._config.lease_seconds
                        ),
                        deadline,
                    ),
                )
                if lease is None:
                    continue
                try:
                    user = await self._get_user_with_deadline(user_id, deadline)
                    if user is None or not user.session_revocation_pending:
                        deleted = cast(
                            "bool",
                            await self._await_budget(
                                self._retry_state_store.delete_if_owner(lease), deadline
                            ),
                        )
                        cleaned += int(bool(deleted))
                except Exception as exc:  # noqa: BLE001 — never delete on lookup outage
                    exc.add_note("operation=pending_reconcile, stage=retry_gc_lookup")
                finally:
                    try:
                        await self._await_budget(self._lease_store.release(lease), deadline)
                    except Exception as exc:  # noqa: BLE001 — lease TTL is the final fence
                        exc.add_note("operation=pending_reconcile, stage=retry_gc_lease_release")
        except Exception as exc:  # noqa: BLE001 — retry GC is advisory
            exc.add_note("operation=pending_reconcile, stage=retry_gc")
        if cleaned:
            logger.bind(cleaned_retry_records=cleaned).info(
                "auth_pending_revocation_retry_records_cleaned"
            )
        return cleaned

    def _oldest_age(self, users: list[PendingRevocationAccount]) -> float:
        # A legacy marker has no timestamp. Treat it as oldest rather than
        # silently allowing it to disappear from the operational alert.
        pending = [
            getattr(user, "session_revocation_pending_at", None)
            or datetime.fromtimestamp(0, UTC)
            for user in users
            if user.session_revocation_pending
        ]
        if not pending:
            return 0
        oldest = min(pending)
        if oldest.tzinfo is None:
            oldest = oldest.replace(tzinfo=UTC)
        return max(0.0, self._clock() - oldest.timestamp())

    async def _process_user(  # noqa: PLR0912 — lease/retry state machine branches are explicit
        self,
        user: PendingRevocationAccount,
        *,
        dry_run: bool,
        force: bool,
        deadline: float,
    ) -> dict[str, int]:
        user_id = str(user.id)
        revision = user.role_revision
        try:
            state = await self._read_retry_state(user_id, revision, deadline)
            if not force and (state.poisoned or state.next_attempt_at > self._clock()):
                return {"skipped": 1}
            if dry_run:
                return {"attempted": 0, "skipped": 1}
            lease = cast(
                "PendingRevocationLease | None",
                await self._await_budget(
                    self._lease_store.acquire(user_id, ttl_seconds=self._config.lease_seconds),
                    deadline,
                ),
            )
            if lease is None:
                return {"skipped": 1}
            try:
                # Re-read state after the lease: another worker may have just
                # scheduled a backoff or marked this revision poisoned.
                state = await self._read_retry_state(user_id, revision, deadline)
                if not force and (state.poisoned or state.next_attempt_at > self._clock()):
                    return {"skipped": 1}
                try:
                    current = await self._get_user_with_deadline(user_id, deadline)
                except Exception as exc:  # noqa: BLE001 — retry policy handles Mongo outage
                    return await self._record_exception(state, exc, lease=lease, deadline=deadline)
                if (
                    current is None
                    or not current.session_revocation_pending
                    or current.role_revision != revision
                ):
                    return {"stale_revision": 1}
                owner = cast(
                    "bool",
                    await self._await_budget(self._lease_store.is_owner(lease), deadline),
                )
                if not owner:
                    return {"skipped": 1}
                try:
                    revoke = await self._revoke_sessions_with_deadline(user_id, revision, deadline)
                except Exception as exc:  # noqa: BLE001 — adapter boundary
                    return await self._record_exception(state, exc, lease=lease, deadline=deadline)
                if isinstance(revoke, Failure):
                    return await self._record_failure(
                        state, revoke.failure(), lease=lease, deadline=deadline
                    )
                try:
                    cleared = await self._clear_marker_with_deadline(current, revision, deadline)
                except Exception as exc:  # noqa: BLE001 — adapter boundary
                    return await self._record_exception(state, exc, lease=lease, deadline=deadline)
                if isinstance(cleared, Failure):
                    return await self._record_failure(
                        state, cleared.failure(), lease=lease, deadline=deadline
                    )
                after = cleared.unwrap()
                if after.session_revocation_pending or after.role_revision != revision:
                    logger.bind(user_id=user_id, revision=revision).info(
                        "auth_pending_revocation_stale_revision"
                    )
                    return {"stale_revision": 1}
                await self._await_budget(
                    self._retry_state_store.delete_if_owner(lease), deadline
                )
                logger.bind(user_id=user_id, revision=revision).info(
                    "auth_pending_revocation_succeeded"
                )
                return {"attempted": 1, "succeeded": 1}
            finally:
                try:
                    await self._await_budget(self._lease_store.release(lease), deadline)
                except Exception as exc:  # noqa: BLE001 — lease TTL is the final fence
                    exc.add_note("operation=pending_reconcile, stage=lease_release")
                    logger.bind(user_id=user_id).warning(
                        "auth_pending_revocation_lease_release_deferred"
                    )
        except Exception as exc:  # noqa: BLE001 — state boundary; marker remains set
            exc.add_note(f"user_id={user_id}, revision={revision}, operation=pending_reconcile")
            logger.bind(
                user_id=user_id, revision=revision, error_category=type(exc).__name__
            ).warning("auth_pending_revocation_retryable_failure")
            return {"attempted": 1, "retryable_failure": 1}

    async def _read_retry_state(self, user_id: str, revision: int, deadline: float) -> RetryState:
        state = await self._await_budget(
            self._retry_state_store.read(user_id, revision), deadline
        )
        return cast("RetryState", state)

    async def _get_user_with_deadline(
        self, user_id: str, deadline: float
    ) -> PendingRevocationAccount | None:
        value = await self._await_budget(self._get_user(user_id), deadline)
        return cast("PendingRevocationAccount | None", value)

    async def _list_pending_with_deadline(
        self, limit: int, offset: int, deadline: float
    ) -> list[PendingRevocationAccount]:
        value = await self._await_budget(self._list_pending(limit, offset), deadline)
        return cast("list[PendingRevocationAccount]", value)

    async def _count_with_deadline(self, deadline: float) -> int:
        count_pending = self._count_pending
        if count_pending is None:
            return 0
        value = await self._await_budget(count_pending(), deadline)
        return cast("int", value)

    async def _revoke_sessions_with_deadline(
        self, user_id: str, revision: int, deadline: float
    ) -> SessionRevocationResult:
        value = await self._await_budget(self._revoke_sessions(user_id, revision), deadline)
        return cast("SessionRevocationResult", value)

    async def _clear_marker_with_deadline(
        self, user: PendingRevocationAccount, revision: int, deadline: float
    ) -> AccountResult:
        value = await self._await_budget(self._clear_marker(user, revision), deadline)
        return cast("AccountResult", value)

    async def _await_budget(self, awaitable: Awaitable[object], deadline: float) -> object:
        remaining = deadline - self._monotonic()
        if remaining <= 0:
            message = "pending revocation pass exceeded its runtime budget"
            raise TimeoutError(message)
        async with timeout(remaining):
            return await awaitable

    async def _record_failure(
        self,
        state: RetryState,
        error: AuthError,
        *,
        lease: PendingRevocationLease,
        deadline: float,
    ) -> dict[str, int]:
        return await self._record_failure_details(
            state,
            type(error).__name__,
            bool(getattr(error, "retryable", True)),
            lease=lease,
            deadline=deadline,
        )

    async def _record_exception(
        self,
        state: RetryState,
        error: Exception,
        *,
        lease: PendingRevocationLease,
        deadline: float,
    ) -> dict[str, int]:
        try:
            return await self._record_failure_details(
                state,
                type(error).__name__,
                True,
                lease=lease,
                deadline=deadline,
            )
        except Exception as record_error:  # noqa: BLE001 — state adapter may be the failed dependency
            record_error.add_note("operation=pending_reconcile, stage=retry_state_write")
            logger.bind(error_category=type(error).__name__).warning(
                "auth_pending_revocation_retry_state_unavailable"
            )
            return {"attempted": 1, "retryable_failure": 1}

    async def _record_failure_details(
        self,
        state: RetryState,
        category: str,
        retryable: bool,
        *,
        lease: PendingRevocationLease,
        deadline: float,
    ) -> dict[str, int]:
        attempts = state.attempts + 1
        poisoned = (not retryable) or attempts >= self._config.max_attempts
        if poisoned:
            next_attempt = 0
        else:
            delay = min(
                self._config.backoff_max_seconds,
                self._config.backoff_base_seconds * (2 ** (attempts - 1)),
            )
            jitter = (
                self._random(self._config.jitter_seconds + 1) if self._config.jitter_seconds else 0
            )
            next_attempt = self._clock() + delay + jitter
        next_state = RetryState(
            revision=state.revision,
            attempts=attempts,
            next_attempt_at=next_attempt,
            last_error_category=category,
            poisoned=poisoned,
        )
        # Retry state is durable until success. More importantly, the lease
        # token fences a slow worker whose lease expired and was reacquired by
        # another worker; it must never overwrite the newer worker's retry
        # budget or poison state.
        saved = cast(
            "bool",
            await self._await_budget(
                self._retry_state_store.write_if_owner(lease, next_state), deadline
            ),
        )
        if not saved:
            logger.bind(user_id=lease.user_id).info(
                "auth_pending_revocation_lease_lost_before_retry_write"
            )
            return {"attempted": 1, "retryable_failure": 1}
        logger.bind(
            error_category=category,
            attempts=attempts,
            poisoned=poisoned,
        ).warning(
            "auth_pending_revocation_permanent_failure"
            if poisoned
            else "auth_pending_revocation_retry_scheduled"
        )
        return {
            "attempted": 1,
            "permanent_failure" if not retryable else "retryable_failure": 1,
            "poisoned": int(poisoned),
        }
