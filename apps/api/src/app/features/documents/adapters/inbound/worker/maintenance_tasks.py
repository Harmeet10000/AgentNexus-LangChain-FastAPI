"""C7: periodic maintenance/observation tasks (default worker).

Deliberately separate from ``jobs.documents``: the ingestion worker imports
that module wholesale, and a default-queued task registered there would fail
the ingestion profile's completeness check (unexpected task name). The sweep
uses a task-local Postgres resource — never the ingest task module or its
optional ingestion capability stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from returns.result import Failure
from sqlalchemy import text

from app.features.audit.module import build_audit_reader, build_audit_recorder
from app.features.documents.adapters.outbound.deletion.cache import RedisRetrievalCachePurger
from app.features.documents.adapters.outbound.deletion.graphiti import DriverGraphitiEpisodeRemover
from app.features.documents.adapters.outbound.deletion.idempotency import (
    RedisIdempotencyRecordPurger,
)
from app.features.documents.adapters.outbound.deletion.storage import StorageOriginalObjectRemover
from app.features.documents.adapters.outbound.deletion.tombstone import (
    AuditLogDeletionTombstoneStore,
)
from app.features.documents.adapters.outbound.postgres.deletion_repository import (
    PostgresDocumentDeletionRepository,
)
from app.features.documents.adapters.outbound.postgres.document_repository import (
    DocumentRepository,
)
from app.features.documents.application.commands.delete_document import (
    DeletionInventory,
    DeletionPolicyGate,
    DeletionStage,
    DeletionTombstone,
    DocumentDeletionService,
    deletion_group_ids,
    deletion_stage_at_least,
)
from app.platform.db.neo4j import close_neo4j_driver, init_neo4j
from app.platform.db.postgres import init_db
from app.platform.db.redis import create_redis_client
from app.platform.messaging.names import DOCUMENTS_DELETION_EXPIRY, DOCUMENTS_STUCK_SWEEP
from app.platform.observability.degradation import STUCK_DOCUMENTS, record_degradation
from app.platform.observability.logging import logger
from app.platform.worker.celery.app import get_worker_celery_app
from app.platform.worker.celery.task import ResilientTask
from app.platform.worker.execution.runtime import run
from app.utils import ServiceUnavailableException
from app.utils.storage import StorageService

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

celery_app = get_worker_celery_app()


@celery_app.task(name=DOCUMENTS_STUCK_SWEEP, bind=True, base=ResilientTask)
def sweep_stuck_documents(_self: ResilientTask) -> dict[str, object]:
    """C7: observe every non-terminal document past the stuck-age threshold.

    The per-task safety net (``_warn_if_previous_attempt_stuck``) only fires
    when someone re-attempts ingestion; a document that lost its terminal
    transition and is never retried sat unobserved forever. This beat pass
    makes the observation periodic. It is deliberately OBSERVATION-ONLY —
    log + degradation counter, never a status write — because re-drive
    belongs to the idempotent resume driver, not to a scheduler that cannot
    tell a lost worker from a legitimately long Docling run.
    """
    from app.platform.config import get_settings  # noqa: PLC0415 — task-time settings read

    threshold_seconds = get_settings().DOCUMENTS_STUCK_STATUS_HOURS * 3600
    try:
        engine, session_local = run(init_db())
        try:
            # Keep database I/O on the default worker's persistent event loop.
            stuck = run(_scan(session_local=session_local, threshold_seconds=threshold_seconds))
        finally:
            run(engine.dispose())
    except Exception as exc:  # noqa: BLE001 — a scan outage degrades, never kills the beat pass
        exc.add_note("operation=stuck_document_sweep")
        logger.bind(error=str(exc)).exception("stuck_document_sweep_failed")
        return {"status": "error", "scanned": 0}

    for document_id, stuck_status, age_seconds in stuck:
        logger.bind(
            document_id=document_id,
            stuck_status=stuck_status,
            age_seconds=round(age_seconds, 1),
        ).warning("documents_ingest_stuck_detected")
        record_degradation(STUCK_DOCUMENTS, surface="stuck_sweep", stuck_status=stuck_status)
    if stuck:
        logger.bind(count=len(stuck)).warning("documents_stuck_sweep_report")
    return {"status": "swept", "scanned": len(stuck)}


async def _scan(
    *, session_local: async_sessionmaker[AsyncSession], threshold_seconds: float
) -> list[tuple[str, str, float]]:
    async with session_local() as session:
        repo = DocumentRepository(session)
        result = await repo.find_stuck_documents(threshold_seconds=threshold_seconds)
        if isinstance(result, Failure):
            raise ServiceUnavailableException(
                detail="Stuck-document scan failed",
                data={"operation": "stuck_document_sweep"},
            )
        return result.unwrap()


@celery_app.task(name=DOCUMENTS_DELETION_EXPIRY, bind=True, base=ResilientTask)
def sweep_expired_document_deletions(_self: ResilientTask) -> dict[str, object]:
    """Hard-purge a bounded batch after the configured soft-delete window."""
    from app.platform.config import get_settings  # noqa: PLC0415 — task-time gate

    settings = get_settings()
    gate = DeletionPolicyGate.from_settings(settings)
    if not gate.approved:
        engine, session_local = run(init_db())
        try:
            expired = run(_expire_tombstones(session_local, settings))
        finally:
            run(engine.dispose())
        return {"status": "policy_closed", "purged": 0, "tombstones_expired": expired}
    try:
        engine, session_local = run(init_db())
        graph_driver = run(init_neo4j())
        redis = create_redis_client(settings.REDIS_URL)
        storage = StorageService.from_settings(settings=settings)
        result = run(
            _purge_expired_batch(
                session_local=session_local,
                engine=engine,
                graph_driver=graph_driver,
                redis=redis,
                storage=storage,
                settings=settings,
                limit=50,
            )
        )
    except Exception as exc:
        exc.add_note("operation=document_deletion_expiry_sweep")
        logger.bind(error=str(exc)).exception("document_deletion_expiry_sweep_failed")
        raise _self.retry(exc=exc) from exc
    finally:
        if "graph_driver" in locals():
            run(close_neo4j_driver(graph_driver))
        if "redis" in locals():
            run(redis.aclose())
        if "engine" in locals():
            run(engine.dispose())
    return {"status": "swept", "purged": result}


async def _purge_expired_batch(  # noqa: PLR0912, PLR0914, PLR0915 — lifecycle stages stay explicit
    *, session_local, engine, graph_driver, redis, storage, settings, limit: int
) -> int:
    from datetime import UTC, datetime  # noqa: PLC0415 — task-time clock

    purged = 0
    async with session_local() as session:
        repository = DocumentRepository(session)
        deletion_repository = PostgresDocumentDeletionRepository(repository)
        tombstones = AuditLogDeletionTombstoneStore(
            recorder=build_audit_recorder(session),
            reader=build_audit_reader(session),
        )
        incomplete_result = await deletion_repository.list_incomplete_deletions(limit=50)
        if isinstance(incomplete_result, Failure):
            raise ServiceUnavailableException(detail="Incomplete deletion scan failed")
        reconciler = DocumentDeletionService(
            policy_gate=DeletionPolicyGate.from_settings(settings),
            repository=deletion_repository,
            tombstones=tombstones,
            original_remover=StorageOriginalObjectRemover(storage),
            episode_remover=DriverGraphitiEpisodeRemover(
                graph_driver, database=settings.NEO4J_DATABASE
            ),
            cache_purger=RedisRetrievalCachePurger(redis),
            idempotency_purger=RedisIdempotencyRecordPurger(db_engine=engine, redis=redis),
        )
        for document in incomplete_result.unwrap():
            reconciled = await reconciler.delete_document(
                tenant_id=document.tenant_id,
                document_id=document.document_id,
                actor_id=document.actor_id or "deletion_reconciler",
            )
            if isinstance(reconciled, Failure):
                raise ServiceUnavailableException(
                    detail="Incomplete deletion reconciliation failed",
                    data={"document_id": document.document_id},
                )
        candidates = await deletion_repository.list_expired_soft_deletions(
            now=datetime.now(tz=UTC), limit=limit
        )
        if isinstance(candidates, Failure):
            raise ServiceUnavailableException(detail="Expired deletion scan failed")
        for document in candidates.unwrap():
            locked = await deletion_repository.lock_deletion_for_resume(
                tenant_id=document.tenant_id, document_id=document.document_id
            )
            if isinstance(locked, Failure):
                raise ServiceUnavailableException(detail="Expired deletion lock failed")
            locked_document = locked.unwrap()
            stage = locked_document.deletion_stage or DeletionStage.TOMBSTONE_RECORDED
            inventory_result = await repository.collect_deletion_inventory(
                tenant_id=locked_document.tenant_id, document_id=locked_document.document_id
            )
            if isinstance(inventory_result, Failure):
                raise ServiceUnavailableException(detail="Expired deletion inventory failed")
            inventory = inventory_result.unwrap()
            if (
                locked_document.min_document_version is not None
                and locked_document.max_document_version is not None
            ):
                inventory = DeletionInventory(
                    chunk_count=inventory.chunk_count,
                    min_document_version=locked_document.min_document_version,
                    max_document_version=locked_document.max_document_version,
                    graphiti_episode_ids=inventory.graphiti_episode_ids,
                    graphiti_partitions=locked_document.graphiti_partitions
                    or inventory.graphiti_partitions,
                )
            groups = deletion_group_ids(
                tenant_id=locked_document.tenant_id,
                document_id=locked_document.document_id,
                partitions=inventory.graphiti_partitions,
            )
            if not deletion_stage_at_least(stage, DeletionStage.EXPIRY_GRAPH_PURGED):
                replay_record = await deletion_repository.record_idempotent_recovery(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.EXPIRY_GRAPH_PURGED,
                )
                if isinstance(replay_record, Failure):
                    raise ServiceUnavailableException(detail="Expired graph recovery record failed")
                graph_result = await DriverGraphitiEpisodeRemover(
                    graph_driver, database=settings.NEO4J_DATABASE
                ).delete_document_episodes(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    episode_ids=inventory.graphiti_episode_ids,
                    group_ids=groups,
                )
                if isinstance(graph_result, Failure):
                    raise ServiceUnavailableException(detail="Expired graph purge failed")
                checkpoint = await deletion_repository.checkpoint_deletion(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.EXPIRY_GRAPH_PURGED,
                )
                if isinstance(checkpoint, Failure):
                    raise ServiceUnavailableException(detail="Expired graph checkpoint failed")
                stage = DeletionStage.EXPIRY_GRAPH_PURGED
            if not deletion_stage_at_least(stage, DeletionStage.ORIGINAL_PURGED):
                replay_record = await deletion_repository.record_idempotent_recovery(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.ORIGINAL_PURGED,
                )
                if isinstance(replay_record, Failure):
                    raise ServiceUnavailableException(
                        detail="Expired original recovery record failed"
                    )
                original_result = await StorageOriginalObjectRemover(storage).delete_original(
                    object_uri=locked_document.object_uri
                )
                if isinstance(original_result, Failure):
                    raise ServiceUnavailableException(detail="Expired original purge failed")
                checkpoint = await deletion_repository.checkpoint_deletion(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.ORIGINAL_PURGED,
                )
                if isinstance(checkpoint, Failure):
                    raise ServiceUnavailableException(detail="Expired original checkpoint failed")
                stage = DeletionStage.ORIGINAL_PURGED
            if not deletion_stage_at_least(stage, DeletionStage.EXPIRY_CACHE_PURGED):
                cache_result = await RedisRetrievalCachePurger(redis).purge_document_caches(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                )
                if isinstance(cache_result, Failure):
                    raise ServiceUnavailableException(detail="Expired cache purge failed")
                checkpoint = await deletion_repository.checkpoint_deletion(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.EXPIRY_CACHE_PURGED,
                )
                if isinstance(checkpoint, Failure):
                    raise ServiceUnavailableException(detail="Expired cache checkpoint failed")
                stage = DeletionStage.EXPIRY_CACHE_PURGED
            if not deletion_stage_at_least(stage, DeletionStage.EXPIRY_IDEMPOTENCY_PURGED):
                idempotency_result = await RedisIdempotencyRecordPurger(
                    db_engine=engine, redis=redis
                ).purge_idempotency_records(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    document_user_ids=(locked_document.user_id,),
                )
                if isinstance(idempotency_result, Failure):
                    raise ServiceUnavailableException(detail="Expired idempotency purge failed")
                checkpoint = await deletion_repository.checkpoint_deletion(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.EXPIRY_IDEMPOTENCY_PURGED,
                )
                if isinstance(checkpoint, Failure):
                    raise ServiceUnavailableException(
                        detail="Expired idempotency checkpoint failed"
                    )
                stage = DeletionStage.EXPIRY_IDEMPOTENCY_PURGED
            existing = await tombstones.latest(
                tenant_id=locked_document.tenant_id, document_id=locked_document.document_id
            )
            if existing is None or existing.event_type != "hard_purge":
                tombstone_result = await tombstones.record(
                    DeletionTombstone(
                        document_id=locked_document.document_id,
                        tenant_id=locked_document.tenant_id,
                        event_type="hard_purge",
                        actor_id=existing.actor_id
                        if existing is not None
                        else locked_document.actor_id or "retention_worker",
                        version_range=(
                            locked_document.min_document_version or inventory.min_document_version,
                            locked_document.max_document_version or inventory.max_document_version,
                        ),
                        retention_days=settings.AUDIT_TOMBSTONE_RETENTION_DAYS,
                    )
                )
                if isinstance(tombstone_result, Failure):
                    raise ServiceUnavailableException(detail="Hard-purge tombstone write failed")
            if not deletion_stage_at_least(stage, DeletionStage.HARD_TOMBSTONE_RECORDED):
                checkpoint = await deletion_repository.checkpoint_deletion(
                    tenant_id=locked_document.tenant_id,
                    document_id=locked_document.document_id,
                    stage=DeletionStage.HARD_TOMBSTONE_RECORDED,
                )
                if isinstance(checkpoint, Failure):
                    raise ServiceUnavailableException(detail="Hard-tombstone checkpoint failed")
            rows = await deletion_repository.delete_document_artifacts(
                tenant_id=locked_document.tenant_id, document_id=locked_document.document_id
            )
            if isinstance(rows, Failure):
                raise ServiceUnavailableException(detail="Expired Postgres purge failed")
            purged += 1
    await _expire_tombstones(session_local, settings)
    return purged


async def _expire_tombstones(session_local, settings) -> int:
    from datetime import UTC, datetime, timedelta  # noqa: PLC0415 — task-time clock

    async with session_local() as session:
        now = datetime.now(tz=UTC)
        await session.execute(
            text(
                """DELETE FROM document_deletion_graph_identities AS identity
                   WHERE identity.expires_at <= :now
                     AND EXISTS (
                         SELECT 1 FROM documents AS document
                         WHERE document.id = identity.document_id
                           AND document.tenant_id = identity.tenant_id
                           AND document.deletion_state = 'deleted'
                     )"""
            ),
            {"now": now},
        )
        result = await session.execute(
            text(
                """
                DELETE FROM audit_logs AS lifecycle_audit
                WHERE lifecycle_audit.entity_type = 'document'
                  AND lifecycle_audit.action IN ('document.deleted', 'delete', 'document.recovered')
                  AND EXISTS (
                      SELECT 1 FROM audit_logs AS hard_purge
                      WHERE hard_purge.entity_type = 'document'
                        AND hard_purge.entity_id = lifecycle_audit.entity_id
                        AND hard_purge.action = 'document.deleted'
                        AND hard_purge.metadata_->>'tenant_id' = lifecycle_audit.metadata_->>'tenant_id'
                        AND hard_purge.metadata_->>'event_type' = 'hard_purge'
                        AND hard_purge.created_at <= :cutoff
                  )
                """
            ),
            {"cutoff": now - timedelta(days=settings.AUDIT_TOMBSTONE_RETENTION_DAYS)},
        )
        await session.commit()
        return int(result.rowcount or 0)
