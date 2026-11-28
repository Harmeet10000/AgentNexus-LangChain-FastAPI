"""Policy-gated, tenant-scoped document soft-delete and recovery lifecycle.

The authoritative DB marker hides the document/chunk versions immediately;
source and chunks remain available for the configured recovery window. The
graph adapter invalidates exact version/contract groups, and caches plus
idempotency records are discarded because recovery must never restore them.
The retention worker hard-purges content after the window. Both approval gates
default closed, and synthetic acceptance is process-local and development/test
only.

This is NOT a model-callable operation: no tool in the Agent Saul registry
exposes deletion (`application/tools/registry.py`), at any gate state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field
from returns.result import Failure, Success

from app.capabilities.retrieval.graphiti.grouping import build_graphiti_group_id
from app.features.auth.domain.tenancy import LegalRole
from app.features.documents.application.access_audit import (
    DocumentAccessAuditEvent,
    DocumentAccessAuditRecorder,
)
from app.features.documents.domain.errors import (
    DeletionPolicyNotApprovedError,
    DocumentFeedbackAuthorizationError,
    DocumentGraphWriteError,
    DocumentNotFoundError,
    DocumentRecoveryUnavailableError,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.features.auth.public import AuthorizationContext
    from app.features.documents.domain.errors import DocumentResult
    from app.platform.config.settings import Settings

DELETION_SOFT_EVENT = "soft_delete"
DELETION_HARD_EVENT = "hard_purge"
DELETION_RECOVERED_EVENT = "recovered"

#: The audit action the production tombstone adapter writes. Append-only rows
#: in `audit_logs` are the tombstone store until policy approval adds a
#: dedicated table; the retention windows are configuration, not literals.
DELETION_TOMBSTONE_ACTION = "document.deleted"

#: The access-audit operation label for deletion attempts (no content fields).
DELETION_ACCESS_AUDIT_OPERATION = "delete"

_REMOVED_CACHE_KEYS = "cache_keys"
_REMOVED_IDEMPOTENCY_RECORDS = "idempotency_records"


class DeletionEventCode(StrEnum):
    """The deletion event vocabulary a tombstone record carries."""

    SOFT_DELETE = DELETION_SOFT_EVENT
    HARD_PURGE = DELETION_HARD_EVENT
    RECOVERED = DELETION_RECOVERED_EVENT


class DeletionState(StrEnum):
    DELETING = "deleting"
    DELETED = "deleted"
    RECOVERING = "recovering"
    RECOVERED = "recovered"


class DeletionStage(StrEnum):
    """Closed persisted lifecycle vocabulary, ordered only by ``_DELETION_STAGE_ORDER``."""

    STARTED = "started"  # legacy marker; canonical visibility was committed with it
    CANONICAL_VISIBILITY_COMMITTED = "canonical_visibility_committed"
    GRAPH_INVALIDATED = "graph_inactive"  # preserve the persisted spelling
    CACHE_PURGED = "cache_purged"
    IDEMPOTENCY_PURGED = "idempotency_purged"
    TOMBSTONE_RECORDED = "tombstone_recorded"
    DELETION_COMPLETE = "deletion_complete"
    # Expiry stages happen only after the soft-delete lifecycle is complete.
    EXPIRY_GRAPH_PURGED = "expiry_graph_purged"
    ORIGINAL_PURGED = "original_purged"
    EXPIRY_CACHE_PURGED = "expiry_cache_purged"
    EXPIRY_IDEMPOTENCY_PURGED = "expiry_idempotency_purged"
    HARD_TOMBSTONE_RECORDED = "hard_tombstone_recorded"
    PURGE_COMPLETE = "purge_complete"
    # Recovery uses the same database column but has a separate transition.
    CANONICAL_RESTORED = "canonical_restored"
    GRAPH_ACTIVE = "graph_active"


_DELETION_STAGE_ORDER = (
    DeletionStage.STARTED,
    DeletionStage.CANONICAL_VISIBILITY_COMMITTED,
    DeletionStage.GRAPH_INVALIDATED,
    DeletionStage.CACHE_PURGED,
    DeletionStage.IDEMPOTENCY_PURGED,
    DeletionStage.TOMBSTONE_RECORDED,
    DeletionStage.DELETION_COMPLETE,
    DeletionStage.EXPIRY_GRAPH_PURGED,
    DeletionStage.ORIGINAL_PURGED,
    DeletionStage.EXPIRY_CACHE_PURGED,
    DeletionStage.EXPIRY_IDEMPOTENCY_PURGED,
    DeletionStage.HARD_TOMBSTONE_RECORDED,
    DeletionStage.PURGE_COMPLETE,
)
_DELETION_STAGE_RANK = {stage: rank for rank, stage in enumerate(_DELETION_STAGE_ORDER)}


def deletion_stage_at_least(current: DeletionStage | None, target: DeletionStage) -> bool:
    if current is None or current in {DeletionStage.CANONICAL_RESTORED, DeletionStage.GRAPH_ACTIVE}:
        return False
    return _DELETION_STAGE_RANK[current] >= _DELETION_STAGE_RANK[target]


def deletion_group_ids(
    *,
    tenant_id: str,
    document_id: str,
    partitions: Sequence[tuple[int, int | None]],
) -> tuple[str, ...]:
    """Translate the deletion inventory's partitions into Graphiti group ids.

    Versions below 1 predate the canonical partitioning (no canonical group id
    was ever written for them), and a partition the writer's own validation
    would have rejected cannot exist in the graph — both are skipped instead of
    failing the deletion.
    """
    group_ids: list[str] = []
    for version, contract_index in partitions:
        if version < 1:
            continue
        try:
            group_ids.append(
                build_graphiti_group_id(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    document_version=version,
                    contract_index=contract_index,
                )
            )
        except ValueError:
            continue
    return tuple(dict.fromkeys(group_ids))


@dataclass(frozen=True, slots=True)
class DeletionPolicyGate:
    """The D1 policy gate — the named-constant settings decision.

    Checked before anything else in the sequence, so a closed gate never
    observes — let alone removes — a single artifact. The two windows are
    REQUIRES-LEGAL-CONFIRMATION (L1, task 7.3).
    """

    approved: bool
    soft_window_days: int
    tombstone_retention_days: int

    @classmethod
    def from_settings(cls, settings: Settings) -> DeletionPolicyGate:
        non_dev_environment = settings.ENVIRONMENT not in {"development", "test"}
        synthetic_process_acceptance = (
            settings.ENVIRONMENT in {"development", "test"}
            and os.environ.get("DELETION_SYNTHETIC_ACCEPTANCE", "").lower() == "true"
        )
        return cls(
            approved=settings.DELETION_POLICY_APPROVED
            and settings.DELETION_LEGAL_SECURITY_APPROVED
            and (non_dev_environment or synthetic_process_acceptance),
            soft_window_days=settings.DELETION_SOFT_WINDOW_DAYS,
            tombstone_retention_days=settings.AUDIT_TOMBSTONE_RETENTION_DAYS,
        )

    def soft_window(self) -> timedelta:
        return timedelta(days=self.soft_window_days)

    def tombstone_retention(self) -> timedelta:
        return timedelta(days=self.tombstone_retention_days)

    def refusal(self) -> DeletionPolicyNotApprovedError | None:
        """The typed gate refusal while the policy is unapproved, else None.

        The refusal is typed (`deletion_policy_not_approved`) — never a silent
        no-op, never a 500 (draft Decision 5; spec "Delete is blocked before
        policy approval"). Result-based like every documents feature error:
        callers return `Failure(refusal())` rather than raising, because the
        typed error models are pydantic values, not exceptions.
        """
        if self.approved:
            return None
        return DeletionPolicyNotApprovedError(
            message="Document deletion requires retention policy approval "
            "and legal/security sign-off",
            details={
                "policy": "deletion-policy-draft",
                "soft_window_days": self.soft_window_days,
                "tombstone_retention_days": self.tombstone_retention_days,
            },
            source="document_deletion_policy_gate",
        )


class DeletionDocumentRecord(BaseModel):
    """The content-free document identity the removal sequence needs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    tenant_id: str
    object_uri: str
    user_id: str
    deleted_at: datetime | None = None
    purge_after: datetime | None = None
    actor_id: str | None = None
    deletion_state: DeletionState | None = None
    deletion_stage: DeletionStage | None = None
    min_document_version: int | None = None
    max_document_version: int | None = None
    graphiti_partitions: tuple[tuple[int, int | None], ...] = ()
    idempotent_recovery_count: int = 0
    last_idempotent_recovery_stage: DeletionStage | None = None


@dataclass(frozen=True, slots=True)
class DeletionInventory:
    """Content-free artifact inventory captured before removal begins."""

    chunk_count: int
    min_document_version: int
    max_document_version: int
    graphiti_episode_ids: tuple[str, ...] = ()
    graphiti_partitions: tuple[tuple[int, int | None], ...] = ()


class GraphEdgeIdentity(BaseModel):
    """Content-free, reversible identity for one invalidated graph edge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    edge_uuid: str
    group_id: str


class DeletionTombstone(BaseModel):
    """The content-free audit record retained after content purge.

    Spec fields: document id, tenant id, deletion event type, timestamp,
    authenticated actor, and the document's version range at deletion.
    Retained for `AUDIT_TOMBSTONE_RETENTION_DAYS` after the purge.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    tenant_id: str
    event_type: str
    actor_id: str
    version_range: tuple[int, int]
    retention_days: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class DocumentDeletionOutcome(BaseModel):
    """The idempotent result of a delete attempt: what was removed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    tenant_id: str
    outcome: Literal["deleted", "already_deleted"]
    actor_id: str
    removed: dict[str, int]
    idempotent_recoveries: int = 0


class DocumentRecoveryOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    tenant_id: str
    outcome: Literal["recovered", "already_recovered"]
    actor_id: str


class DocumentDeletionStatus(BaseModel):
    """The content-free deletion status the machinery tracks for one document.

    Deletion executes synchronously inside one request — there is no in-flight
    state to expose. What the machinery retains is exactly: the policy gate's
    named constants and whether it is open, plus the tombstone when a deletion
    has happened. Like the tombstone itself, none of this carries document
    content, so the status read is safe to serve regardless of gate state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    tenant_id: str
    policy_approved: bool
    soft_window_days: int
    tombstone_retention_days: int
    tombstone: DeletionTombstone | None = None


class OriginalObjectRemover(Protocol):
    """Removes the original artifact behind an object-store URI.

    Adapters MUST translate backend failures into a `Failure` wrapping a
    `FeatureError` from `app.features.documents.domain.errors` (storage
    failures map to `DocumentStorageError`) so the deletion sequence fails
    typed.
    """

    async def delete_original(self, *, object_uri: str) -> DocumentResult[int]: ...


class GraphitiEpisodeRemover(Protocol):
    """Invalidates, restores, or purges graph data for document partitions.

    Adapters MUST translate backend failures into a `Failure` wrapping
    `DocumentGraphWriteError`. The service passes episode ids harvested from
    retained chunk rows and canonical group ids for each
    ``(document_version, contract_index)`` partition. Reversible edge UUIDs
    are collected and persisted before deactivation.
    """

    async def delete_document_episodes(
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
    ) -> DocumentResult[int]: ...

    async def collect_invalidated_edge_identities(
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
    ) -> DocumentResult[tuple[GraphEdgeIdentity, ...]]: ...

    async def set_document_episodes_active(
        self,
        *,
        tenant_id: str,
        document_id: str,
        episode_ids: Sequence[str],
        group_ids: Sequence[str],
        edge_uuids: Sequence[str],
        active: bool,
    ) -> DocumentResult[int]: ...


class RetrievalCachePurger(Protocol):
    """Purges the regenerable search/answer cache namespace.

    Cache keys are content hashes (not per-document keys), so the adapter
    purges the whole `documents:*` namespace — tenant-safe (no cached value
    survives its key cross-tenant) and complete for the deleted document.
    """

    async def purge_document_caches(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[int]: ...


class IdempotencyRecordPurger(Protocol):
    """Purges `IdempotencyGuard` records reachable from the document's users.

    The Postgres `tool_executions` rows are digest-keyed with a `user_id`
    column, so the adapter deletes by user scope plus the tenant identity the
    read tools persist under, plus the Redis idempotency namespace; both
    stores are TTL-bounded and regenerable.
    """

    async def purge_idempotency_records(
        self,
        *,
        tenant_id: str,
        document_id: str,
        document_user_ids: Sequence[str],
    ) -> DocumentResult[int]: ...


class DeletionTombstoneStore(Protocol):
    """Records and reads deletion tombstones (append-only)."""

    async def record(self, tombstone: DeletionTombstone) -> DocumentResult[None]: ...

    async def exists(self, *, tenant_id: str, document_id: str) -> bool: ...

    async def latest(self, *, tenant_id: str, document_id: str) -> DeletionTombstone | None:
        """The most recent tombstone for the tenant-scoped document, or None.

        `None` is an honest absence: no deletion has been tombstoned (or the
        lookup degraded — adapters mirror `exists`' failure semantics). This is
        the read behind `DocumentDeletionService.deletion_status`.
        """


class DocumentDeletionRepository(Protocol):
    """The tenant-bound repository surface the deletion sequence needs."""

    async def load_document_for_deletion(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentResult[DeletionDocumentRecord]: ...

    async def collect_deletion_inventory(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentResult[DeletionInventory]: ...

    async def delete_document_artifacts(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentResult[int]: ...

    async def soft_delete_document(
        self,
        *,
        tenant_id: str,
        document_id: str,
        deleted_at: datetime,
        purge_after: datetime,
        actor_id: str,
    ) -> DocumentResult[bool]: ...

    async def checkpoint_deletion(
        self,
        *,
        tenant_id: str,
        document_id: str,
        stage: DeletionStage,
        state: DeletionState | None = None,
    ) -> DocumentResult[None]: ...

    async def get_deletion_state(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[DeletionState | None]: ...

    async def lock_deletion_for_resume(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[DeletionDocumentRecord]: ...

    async def checkpoint_deletion_inventory(
        self,
        *,
        tenant_id: str,
        document_id: str,
        inventory: DeletionInventory,
    ) -> DocumentResult[None]: ...

    async def record_idempotent_recovery(
        self, *, tenant_id: str, document_id: str, stage: DeletionStage
    ) -> DocumentResult[bool]: ...

    async def lock_document_for_recovery_graph_write(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[bool]: ...

    async def finish_recovery_graph_write(self) -> DocumentResult[None]: ...

    async def restore_soft_deleted_document(
        self, *, tenant_id: str, document_id: str, now: datetime
    ) -> DocumentResult[bool]: ...

    async def record_graph_invalidation_identities(
        self,
        *,
        tenant_id: str,
        document_id: str,
        identities: Sequence[GraphEdgeIdentity],
        expires_at: datetime,
    ) -> DocumentResult[int]: ...

    async def list_graph_invalidation_identities(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[tuple[GraphEdgeIdentity, ...]]: ...

    async def list_incomplete_deletions(
        self, *, limit: int = 50
    ) -> DocumentResult[tuple[DeletionDocumentRecord, ...]]: ...

    async def clear_graph_invalidation_identities(
        self, *, tenant_id: str, document_id: str
    ) -> DocumentResult[int]: ...

    async def is_soft_deleted_recoverable(
        self, *, tenant_id: str, document_id: str, now: datetime
    ) -> DocumentResult[bool]: ...


class DocumentDeletionService:
    """Executes the gated, idempotent deletion sequence for one document."""

    def __init__(
        self,
        *,
        policy_gate: DeletionPolicyGate,
        repository: DocumentDeletionRepository,
        tombstones: DeletionTombstoneStore,
        original_remover: OriginalObjectRemover,
        episode_remover: GraphitiEpisodeRemover,
        cache_purger: RetrievalCachePurger,
        idempotency_purger: IdempotencyRecordPurger,
        access_audit: DocumentAccessAuditRecorder | None = None,
    ) -> None:
        self._gate = policy_gate
        self._repository = repository
        self._tombstones = tombstones
        self._original_remover = original_remover
        self._episode_remover = episode_remover
        self._cache_purger = cache_purger
        self._idempotency_purger = idempotency_purger
        self._access_audit = access_audit

    async def delete_document(  # noqa: PLR0912, PLR0914, PLR0915 — lifecycle stages stay explicit
        self, *, tenant_id: str, document_id: str, actor_id: str
    ) -> DocumentResult[DocumentDeletionOutcome]:
        """Resume at the first incomplete durable stage after hiding canonically."""
        gate_refusal = self._gate.refusal()
        if gate_refusal is not None:
            return Failure(gate_refusal)

        existing_tombstone = await self._tombstones.latest(
            tenant_id=tenant_id, document_id=document_id
        )
        if existing_tombstone is not None:
            state_result = await self._repository.get_deletion_state(
                tenant_id=tenant_id, document_id=document_id
            )
            if isinstance(state_result, Failure):
                return Failure(state_result.failure())
            if state_result.unwrap() in {None, DeletionState.DELETED}:
                outcome = DocumentDeletionOutcome(
                    document_id=document_id,
                    tenant_id=tenant_id,
                    outcome="already_deleted",
                    actor_id=existing_tombstone.actor_id,
                    removed={},
                )
                await self._record_access_audit(outcome)
                return Success(outcome)

        loaded = await self._repository.load_document_for_deletion(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(loaded, Failure):
            return loaded
        document = loaded.unwrap()

        if document.deletion_state is DeletionState.DELETED and deletion_stage_at_least(
            document.deletion_stage, DeletionStage.DELETION_COMPLETE
        ):
            outcome = DocumentDeletionOutcome(
                document_id=document_id,
                tenant_id=tenant_id,
                outcome="already_deleted",
                actor_id=document.actor_id or actor_id,
                removed={},
            )
            await self._record_access_audit(outcome)
            return Success(outcome)

        if document.deletion_state in {DeletionState.RECOVERING, DeletionState.RECOVERED}:
            return Failure(
                DocumentRecoveryUnavailableError(
                    message="The document is in a recovery transition",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )

        if document.deletion_state is None:
            now = datetime.now(tz=UTC)
            hidden = await self._repository.soft_delete_document(
                tenant_id=tenant_id,
                document_id=document_id,
                deleted_at=now,
                purge_after=now + self._gate.soft_window(),
                actor_id=actor_id,
            )
            if isinstance(hidden, Failure):
                return Failure(hidden.failure())

        # A tenant-scoped FOR UPDATE read serializes concurrent maintenance and
        # user retries. Stage checkpoints are committed after each effect.
        locked = await self._repository.lock_deletion_for_resume(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(locked, Failure):
            return Failure(locked.failure())
        document = locked.unwrap()
        if document.deletion_state in {DeletionState.RECOVERING, DeletionState.RECOVERED}:
            return Failure(
                DocumentRecoveryUnavailableError(
                    message="The document lifecycle changed to recovery",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )
        if document.deletion_state is DeletionState.DELETED and deletion_stage_at_least(
            document.deletion_stage, DeletionStage.DELETION_COMPLETE
        ):
            return Success(
                DocumentDeletionOutcome(
                    document_id=document_id,
                    tenant_id=tenant_id,
                    outcome="already_deleted",
                    actor_id=document.actor_id or actor_id,
                    removed={},
                )
            )

        inventory_result = await self._repository.collect_deletion_inventory(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(inventory_result, Failure):
            return Failure(inventory_result.failure())
        inventory = inventory_result.unwrap()
        if document.min_document_version is not None and document.max_document_version is not None:
            inventory = DeletionInventory(
                chunk_count=inventory.chunk_count,
                min_document_version=document.min_document_version,
                max_document_version=document.max_document_version,
                graphiti_episode_ids=inventory.graphiti_episode_ids,
                graphiti_partitions=document.graphiti_partitions or inventory.graphiti_partitions,
            )
        saved_inventory = await self._repository.checkpoint_deletion_inventory(
            tenant_id=tenant_id, document_id=document_id, inventory=inventory
        )
        if isinstance(saved_inventory, Failure):
            return Failure(saved_inventory.failure())

        current = document.deletion_stage or DeletionStage.STARTED
        group_ids = deletion_group_ids(
            tenant_id=tenant_id, document_id=document_id, partitions=inventory.graphiti_partitions
        )
        removed: dict[str, int] = {"soft_hidden_chunk_rows": inventory.chunk_count}
        recoveries = 0

        if not deletion_stage_at_least(current, DeletionStage.GRAPH_INVALIDATED):
            identities_result = await self._repository.list_graph_invalidation_identities(
                tenant_id=tenant_id, document_id=document_id
            )
            if isinstance(identities_result, Failure):
                return Failure(identities_result.failure())
            identities = identities_result.unwrap()
            if not identities:
                collected = await self._episode_remover.collect_invalidated_edge_identities(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    episode_ids=inventory.graphiti_episode_ids,
                    group_ids=group_ids,
                )
                if isinstance(collected, Failure):
                    return Failure(collected.failure())
                identities = collected.unwrap()
                saved = await self._repository.record_graph_invalidation_identities(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    identities=identities,
                    expires_at=document.purge_after
                    or datetime.now(tz=UTC) + self._gate.soft_window(),
                )
                if isinstance(saved, Failure):
                    return Failure(saved.failure())
            recovery = await self._repository.record_idempotent_recovery(
                tenant_id=tenant_id,
                document_id=document_id,
                stage=DeletionStage.GRAPH_INVALIDATED,
            )
            if isinstance(recovery, Failure):
                return Failure(recovery.failure())
            recoveries += int(recovery.unwrap())
            graph_result = await self._episode_remover.set_document_episodes_active(
                tenant_id=tenant_id,
                document_id=document_id,
                episode_ids=inventory.graphiti_episode_ids,
                group_ids=group_ids,
                edge_uuids=tuple(item.edge_uuid for item in identities),
                active=False,
            )
            if isinstance(graph_result, Failure):
                return Failure(graph_result.failure())
            removed["graphiti_episodes_invalidated"] = graph_result.unwrap()
            checkpoint = await self._repository.checkpoint_deletion(
                tenant_id=tenant_id,
                document_id=document_id,
                stage=DeletionStage.GRAPH_INVALIDATED,
            )
            if isinstance(checkpoint, Failure):
                return Failure(checkpoint.failure())
            current = DeletionStage.GRAPH_INVALIDATED

        if not deletion_stage_at_least(current, DeletionStage.CACHE_PURGED):
            recovery = await self._repository.record_idempotent_recovery(
                tenant_id=tenant_id, document_id=document_id, stage=DeletionStage.CACHE_PURGED
            )
            if isinstance(recovery, Failure):
                return Failure(recovery.failure())
            recoveries += int(recovery.unwrap())
            result = await self._cache_purger.purge_document_caches(
                tenant_id=tenant_id, document_id=document_id
            )
            if isinstance(result, Failure):
                return Failure(result.failure())
            removed[_REMOVED_CACHE_KEYS] = result.unwrap()
            checkpoint = await self._repository.checkpoint_deletion(
                tenant_id=tenant_id, document_id=document_id, stage=DeletionStage.CACHE_PURGED
            )
            if isinstance(checkpoint, Failure):
                return Failure(checkpoint.failure())
            current = DeletionStage.CACHE_PURGED

        if not deletion_stage_at_least(current, DeletionStage.IDEMPOTENCY_PURGED):
            recovery = await self._repository.record_idempotent_recovery(
                tenant_id=tenant_id,
                document_id=document_id,
                stage=DeletionStage.IDEMPOTENCY_PURGED,
            )
            if isinstance(recovery, Failure):
                return Failure(recovery.failure())
            recoveries += int(recovery.unwrap())
            result = await self._idempotency_purger.purge_idempotency_records(
                tenant_id=tenant_id,
                document_id=document_id,
                document_user_ids=(document.user_id,),
            )
            if isinstance(result, Failure):
                return Failure(result.failure())
            removed[_REMOVED_IDEMPOTENCY_RECORDS] = result.unwrap()
            checkpoint = await self._repository.checkpoint_deletion(
                tenant_id=tenant_id,
                document_id=document_id,
                stage=DeletionStage.IDEMPOTENCY_PURGED,
            )
            if isinstance(checkpoint, Failure):
                return Failure(checkpoint.failure())
            current = DeletionStage.IDEMPOTENCY_PURGED

        if not deletion_stage_at_least(current, DeletionStage.TOMBSTONE_RECORDED):
            recovery = await self._repository.record_idempotent_recovery(
                tenant_id=tenant_id,
                document_id=document_id,
                stage=DeletionStage.TOMBSTONE_RECORDED,
            )
            if isinstance(recovery, Failure):
                return Failure(recovery.failure())
            recoveries += int(recovery.unwrap())
            latest = await self._tombstones.latest(tenant_id=tenant_id, document_id=document_id)
            if latest is None or latest.event_type != DELETION_SOFT_EVENT:
                tombstone = await self._tombstones.record(
                    DeletionTombstone(
                        document_id=document_id,
                        tenant_id=tenant_id,
                        event_type=DELETION_SOFT_EVENT,
                        actor_id=document.actor_id or actor_id,
                        version_range=(
                            inventory.min_document_version,
                            inventory.max_document_version,
                        ),
                        retention_days=self._gate.tombstone_retention_days,
                    )
                )
                if isinstance(tombstone, Failure):
                    return Failure(tombstone.failure())
            checkpoint = await self._repository.checkpoint_deletion(
                tenant_id=tenant_id,
                document_id=document_id,
                stage=DeletionStage.TOMBSTONE_RECORDED,
            )
            if isinstance(checkpoint, Failure):
                return Failure(checkpoint.failure())

        complete = await self._repository.checkpoint_deletion(
            tenant_id=tenant_id,
            document_id=document_id,
            stage=DeletionStage.DELETION_COMPLETE,
            state=DeletionState.DELETED,
        )
        if isinstance(complete, Failure):
            return Failure(complete.failure())
        outcome = DocumentDeletionOutcome(
            document_id=document_id,
            tenant_id=tenant_id,
            outcome="deleted",
            actor_id=document.actor_id or actor_id,
            removed={},
            idempotent_recoveries=recoveries,
        )
        await self._record_access_audit(outcome)
        return Success(outcome)

    async def _record_access_audit(self, outcome: DocumentDeletionOutcome) -> None:
        """Append the non-content audit record; never blocks the outcome.

        The append-only access audit is one of the two records a deletion MUST
        retain; no removal path touches it. A recorder failure is logged and
        swallowed by the recorder implementation, not here.
        """
        if self._access_audit is None:
            return
        await self._access_audit.append(
            DocumentAccessAuditEvent(
                tenant_id=outcome.tenant_id,
                principal_id=outcome.actor_id,
                operation=DELETION_ACCESS_AUDIT_OPERATION,
                requested_document_ids=(outcome.document_id,),
                document_ids=(outcome.document_id,),
                policy="deletion_policy_d1",
                outcome=outcome.outcome,
            )
        )

    async def deletion_status(
        self,
        *,
        tenant_id: str,
        document_id: str,
    ) -> DocumentDeletionStatus:
        """Read the content-free deletion status the machinery tracks.

        A status read is NOT a delete attempt: the policy gate's typed refusal
        blocks removals, never the question of whether one happened — a closed
        gate still reports its constants so a client can see why deletion is
        disabled. The tombstone lookup is tenant-scoped by the store, and a
        degraded lookup answers `tombstone=None` (not-deleted) with the same
        failure semantics `DeletionTombstoneStore.exists` already pins, rather
        than failing the read.
        """
        tombstone = await self._tombstones.latest(
            tenant_id=tenant_id,
            document_id=document_id,
        )
        return DocumentDeletionStatus(
            document_id=document_id,
            tenant_id=tenant_id,
            policy_approved=self._gate.approved,
            soft_window_days=self._gate.soft_window_days,
            tombstone_retention_days=self._gate.tombstone_retention_days,
            tombstone=tombstone,
        )

    async def recover_document(  # noqa: PLR0912, PLR0914 — typed lifecycle states remain explicit
        self, *, authorization: AuthorizationContext, document_id: str
    ) -> DocumentResult[DocumentRecoveryOutcome]:
        """Restore an admin-authorized document inside its configured window."""
        tenant_id = authorization.tenant_id
        actor_id = authorization.user_id
        if not authorization.has_legal_role(LegalRole.CORPUS_ADMIN):
            return Failure(
                DocumentFeedbackAuthorizationError(
                    message="Corpus-admin authority is required for document recovery",
                    source="document_deletion_service",
                )
            )
        gate_refusal = self._gate.refusal()
        if gate_refusal is not None:
            return Failure(gate_refusal)
        current = await self._tombstones.latest(tenant_id=tenant_id, document_id=document_id)
        if current is not None and current.event_type == DELETION_RECOVERED_EVENT:
            clear_identities = getattr(
                self._repository, "clear_graph_invalidation_identities", None
            )
            if clear_identities is not None:
                await clear_identities(tenant_id=tenant_id, document_id=document_id)
            await self._record_recovery_audit(
                tenant_id=tenant_id,
                document_id=document_id,
                actor_id=actor_id,
                outcome="already_recovered",
            )
            return Success(
                DocumentRecoveryOutcome(
                    document_id=document_id,
                    tenant_id=tenant_id,
                    outcome="already_recovered",
                    actor_id=actor_id,
                )
            )
        if current is not None and current.event_type != DELETION_SOFT_EVENT:
            return Failure(
                DocumentNotFoundError(
                    message="Document not found",
                    details={"tenant_id": tenant_id, "document_id": document_id},
                    source="document_deletion_service",
                )
            )
        recoverable = await self._repository.is_soft_deleted_recoverable(
            tenant_id=tenant_id, document_id=document_id, now=datetime.now(tz=UTC)
        )
        if isinstance(recoverable, Failure):
            return Failure(recoverable.failure())
        if not recoverable.unwrap():
            return Failure(
                DocumentRecoveryUnavailableError(
                    message="The document recovery window has expired",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )
        doc_result = await self._repository.load_document_for_deletion(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(doc_result, Failure):
            return Failure(doc_result.failure())
        deletion_record = doc_result.unwrap()
        if deletion_record.deletion_state is DeletionState.DELETING:
            return Failure(
                DocumentRecoveryUnavailableError(
                    message="The deletion is still reconciling and cannot be recovered yet",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )
        marker_is_recoverable = (
            deletion_record.deleted_at is not None
            and deletion_record.purge_after is not None
            and deletion_record.purge_after > datetime.now(tz=UTC)
        )
        recovery_transition_is_resumable = deletion_record.deletion_state in {
            "recovering",
            "recovered",
        }
        if current is None and not (marker_is_recoverable or recovery_transition_is_resumable):
            return Failure(
                DocumentNotFoundError(
                    message="Document not found",
                    details={"tenant_id": tenant_id, "document_id": document_id},
                    source="document_deletion_service",
                )
            )
        inventory_result = await self._repository.collect_deletion_inventory(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(inventory_result, Failure):
            return Failure(inventory_result.failure())
        inventory = inventory_result.unwrap()
        group_ids = deletion_group_ids(
            tenant_id=tenant_id,
            document_id=document_id,
            partitions=inventory.graphiti_partitions,
        )
        identities_result = await self._repository.list_graph_invalidation_identities(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(identities_result, Failure):
            return Failure(identities_result.failure())
        edge_uuids = tuple(identity.edge_uuid for identity in identities_result.unwrap())
        # Restore canonical visibility first. If the database deadline check
        # or commit fails, Graphiti remains inactive. If graph activation then
        # fails, the canonical document is visible and a retry can safely
        # repeat the idempotent activation.
        restored = await self._repository.restore_soft_deleted_document(
            tenant_id=tenant_id, document_id=document_id, now=datetime.now(tz=UTC)
        )
        if isinstance(restored, Failure):
            return Failure(restored.failure())
        if not restored.unwrap():
            return Failure(
                DocumentRecoveryUnavailableError(
                    message="The document recovery window has expired",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )
        graph_visibility = getattr(self._episode_remover, "set_document_episodes_active", None)
        if graph_visibility is None:
            return Failure(
                DocumentGraphWriteError(
                    message="Graph adapter does not support recoverable restoration",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )
        recovery_fence = await self._repository.lock_document_for_recovery_graph_write(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(recovery_fence, Failure):
            return Failure(recovery_fence.failure())
        if not recovery_fence.unwrap():
            return Failure(
                DocumentRecoveryUnavailableError(
                    message="The document lifecycle changed during recovery",
                    details={"document_id": document_id},
                    source="document_deletion_service",
                )
            )
        graph_result = await graph_visibility(
            tenant_id=tenant_id,
            document_id=document_id,
            episode_ids=inventory.graphiti_episode_ids,
            group_ids=group_ids,
            edge_uuids=edge_uuids,
            active=True,
        )
        finish_graph_result = await self._repository.finish_recovery_graph_write()
        if isinstance(finish_graph_result, Failure):
            return Failure(finish_graph_result.failure())
        if isinstance(graph_result, Failure):
            return Failure(graph_result.failure())
        lifecycle_result = await self._repository.checkpoint_deletion(
            tenant_id=tenant_id,
            document_id=document_id,
            stage=DeletionStage.GRAPH_ACTIVE,
            state=DeletionState.RECOVERED,
        )
        if isinstance(lifecycle_result, Failure):
            return Failure(lifecycle_result.failure())
        tombstone_result = await self._tombstones.record(
            DeletionTombstone(
                document_id=document_id,
                tenant_id=tenant_id,
                event_type=DELETION_RECOVERED_EVENT,
                actor_id=actor_id,
                version_range=(
                    current.version_range
                    if current is not None
                    else (inventory.min_document_version, inventory.max_document_version)
                ),
                retention_days=self._gate.tombstone_retention_days,
            )
        )
        if isinstance(tombstone_result, Failure):
            return Failure(tombstone_result.failure())
        clear_result = await self._repository.clear_graph_invalidation_identities(
            tenant_id=tenant_id, document_id=document_id
        )
        if isinstance(clear_result, Failure):
            return Failure(clear_result.failure())
        await self._record_recovery_audit(
            tenant_id=tenant_id,
            document_id=document_id,
            actor_id=actor_id,
            outcome="recovered",
        )
        return Success(
            DocumentRecoveryOutcome(
                document_id=document_id,
                tenant_id=tenant_id,
                outcome="recovered",
                actor_id=actor_id,
            )
        )

    async def _record_recovery_audit(
        self, *, tenant_id: str, document_id: str, actor_id: str, outcome: str
    ) -> None:
        if self._access_audit is None:
            return
        await self._access_audit.append(
            DocumentAccessAuditEvent(
                tenant_id=tenant_id,
                principal_id=actor_id,
                operation="document.recovered",
                requested_document_ids=(document_id,),
                document_ids=(document_id,),
                policy="deletion_policy_d1",
                outcome=outcome,
            )
        )
