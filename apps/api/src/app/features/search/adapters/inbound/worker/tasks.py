"""Celery execution boundary for site-search ingest jobs.

Mirrors the feature-owned worker adapter structure (typed payload validation
via the catalog, Redis idempotency lock, autoretry on infrastructure
exceptions, note-carrying error handling per EXCEPTION-RULES) with one
deliberate simplification: search ingest needs only Postgres and the embedding
provider, so it provisions a task-local session via ``init_db`` instead of the
document capability's graphiti/ingestion-graph stack.

The task body converts the pipeline's ``Result`` boundary into raises — Celery
entrypoints raise; the autoretry policy owns retry and dead-letter. Retryable
infrastructure failures map to the exceptions in ``autoretry_for``; terminal
failures (configuration drift, uniqueness conflicts) raise
``SearchIngestTerminalError``, which ``dont_autoretry_for`` exempts from the
retry loop — a retry cannot fix them and the document would stay pending
through every backoff.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.features.search.adapters.outbound.embeddings import ProviderSearchEmbeddings
from app.features.search.adapters.outbound.postgres.search_repository import (
    PostgresSearchRepository,
)
from app.features.search.adapters.outbound.redis import RedisSearchCache
from app.features.search.application.ingestion import (
    SearchIngestTerminalError,
    process_search_ingestion_document,
)
from app.platform.config import get_settings
from app.platform.messaging.names import SEARCH_INGEST
from app.platform.observability.logging import logger
from app.platform.worker.celery.app import get_worker_celery_app
from app.platform.worker.celery.task import ResilientTask
from app.platform.worker.execution.runtime import run
from app.utils import InfrastructureException, ServiceUnavailableException

celery_app = get_worker_celery_app()

if TYPE_CHECKING:
    from typing import Any


def _redis_task_lock_enabled() -> bool:
    """Return whether the optional Redis-backed outer task lock is configured."""
    return bool(get_settings().REDIS_URL)


async def run_search_ingestion_task(
    *,
    document_id: str,
    tenant_id: str,
    content: str,
    event_id: str | None = None,
    doc_metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """Compose task-local adapters around the search ingestion use case."""
    from app.platform.db.postgres import init_db  # noqa: PLC0415 — worker-only composition

    engine, session_local = await init_db()
    try:
        async with session_local() as session, session.begin():
            return await process_search_ingestion_document(
                repo=PostgresSearchRepository(session),
                embeddings=ProviderSearchEmbeddings(),
                document_id=document_id,
                tenant_id=tenant_id,
                content=content,
                event_id=event_id,
                doc_metadata=doc_metadata,
            )
    finally:
        await engine.dispose()


@celery_app.task(
    name=SEARCH_INGEST,
    bind=True,
    base=ResilientTask,
    autoretry_for=(
        *ResilientTask.autoretry_for,
        InfrastructureException,
        ServiceUnavailableException,
    ),
    dont_autoretry_for=(SearchIngestTerminalError,),
    soft_time_limit=1500,
    time_limit=1620,
)
def search_ingest(
    self: ResilientTask,
    *,
    document_id: str,
    tenant_id: str,
    content: str,
    content_hash: str,
    title: str,
    source_uri: str | None = None,
    doc_metadata: dict[str, Any] | None = None,
    event_id: str | None = None,
) -> dict[str, object]:
    del (
        content_hash,
        title,
        source_uri,
    )  # identity fields; chunking needs content only.  doc_metadata flows to
    # the pipeline: it is what metadata filters match against.
    # Redis availability gates EVERYTHING cache-shaped: with an empty REDIS_URL
    # there is no client to construct, so the lock check must run before any
    # get_redis_client() call.
    redis_lock_enabled = _redis_task_lock_enabled()
    idempotency_key = f"search-ingest:{tenant_id}:{document_id}"
    if redis_lock_enabled and not self.acquire_idempotency_lock(
        idempotency_key,
        metadata={"document_id": document_id, "tenant_id": tenant_id},
    ):
        logger.bind(document_id=document_id, task_id=self.request.id).info("search_ingest_locked")
        return {"status": "skipped", "document_id": document_id, "tenant_id": tenant_id}

    async def _run_owned_pipeline() -> dict[str, object]:
        cache = RedisSearchCache(self.get_redis_client()) if redis_lock_enabled else None
        # Only the worker that won the idempotency lock records its dispatch
        # id: a skipped redelivery must not overwrite the winner's mapping.
        if cache is not None:
            await cache.record_celery_task_id(event_id=event_id, task_id=self.request.id)
        result = await run_search_ingestion_task(
            document_id=document_id,
            tenant_id=tenant_id,
            content=content,
            event_id=event_id,
            doc_metadata=doc_metadata,
        )
        # Fresh ingest must not serve stale cached searches for the remainder
        # of the cache TTL: bump the tenant's cache version so every digest
        # computed afterwards misses (the old keys simply expire).
        if cache is not None:
            await cache.bump_tenant_cache_generation(tenant_id)
        return result

    try:
        # The worker's cached async Redis client is bound to the persistent
        # per-process loop; running the pipeline on a fresh asyncio.run loop
        # would reuse open connections across loops.  runtime.run retains one
        # loop between tasks, so every Redis call — lock, task-id link, cache
        # bump — stays on the same event loop.
        result = run(_run_owned_pipeline())
    except Exception as exc:
        exc.add_note(f"operation=tasks.search_ingest, document_id={document_id}")
        if redis_lock_enabled:
            self.release_idempotency_processing_lock(idempotency_key)
        raise
    if redis_lock_enabled:
        self.mark_idempotency_completed(idempotency_key, metadata={"document_id": document_id})
    return result
