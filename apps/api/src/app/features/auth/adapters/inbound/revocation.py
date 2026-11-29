"""Composition root for pending role-change revocation workers and CLI.

Celery processes do not run the HTTP lifespan, so this inbound adapter owns the
process-local Mongo client and the concrete outward adapters. The reconciler
itself stays scheduler- and persistence-agnostic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.features.auth.adapters.outbound.mongodb.account_repository import (
    RedisRefreshTokenRepository,
)
from app.features.auth.adapters.outbound.mongodb.models import UserDocument
from app.features.auth.adapters.outbound.mongodb.pending_revocation_accounts import (
    MongoPendingRevocationAccountStore,
)
from app.features.auth.adapters.outbound.redis.pending_revocation_cursor import (
    RedisPendingRevocationCursorStore,
)
from app.features.auth.adapters.outbound.redis.pending_revocation_leases import (
    RedisPendingRevocationLeaseStore,
)
from app.features.auth.adapters.outbound.redis.pending_revocation_retry_states import (
    RedisPendingRevocationRetryGcStore,
    RedisPendingRevocationRetryStateStore,
)
from app.features.auth.adapters.outbound.redis.pending_revocation_sessions import (
    RedisPendingRevocationSessionRevoker,
)
from app.features.auth.application.revocation.pending import (
    PendingRevocationConfig,
    PendingRevocationReconciler,
)
from app.features.auth.application.token_audit_log import TokenAuditLog
from app.platform.db.mongodb import close_mongo_client, create_mongo_client

if TYPE_CHECKING:
    from typing import Any

    from motor.motor_asyncio import AsyncIOMotorClient
    from redis.asyncio import Redis

    from app.platform.config import Settings


class _PendingRevocationResources:
    mongo_client: AsyncIOMotorClient[Any] | None = None


_resources = _PendingRevocationResources()


async def build_pending_revocation_reconciler(
    redis: Redis, settings: Settings
) -> PendingRevocationReconciler:
    """Wire application policy to concrete Mongo and Redis outbound adapters."""
    if _resources.mongo_client is None:
        _resources.mongo_client, _ = await create_mongo_client(
            uri=settings.MONGODB_URI,
            db_name=settings.MONGODB_DB_NAME,
            document_models=[UserDocument, TokenAuditLog],
        )

    config = PendingRevocationConfig(
        batch_size=settings.AUTH_PENDING_REVOCATION_BATCH_SIZE,
        lease_seconds=settings.AUTH_PENDING_REVOCATION_LEASE_SECONDS,
        max_attempts=settings.AUTH_PENDING_REVOCATION_MAX_ATTEMPTS,
        backoff_base_seconds=settings.AUTH_PENDING_REVOCATION_BACKOFF_BASE_SECONDS,
        backoff_max_seconds=settings.AUTH_PENDING_REVOCATION_BACKOFF_MAX_SECONDS,
        jitter_seconds=settings.AUTH_PENDING_REVOCATION_BACKOFF_JITTER_SECONDS,
        oldest_alert_seconds=settings.AUTH_PENDING_REVOCATION_OLDEST_ALERT_SECONDS,
        max_runtime_seconds=settings.AUTH_PENDING_REVOCATION_MAX_RUNTIME_SECONDS,
    )
    accounts = MongoPendingRevocationAccountStore()
    sessions = RedisPendingRevocationSessionRevoker(RedisRefreshTokenRepository(redis))
    cursor_store = RedisPendingRevocationCursorStore(redis)
    lease_store = RedisPendingRevocationLeaseStore(redis)
    retry_state_store = RedisPendingRevocationRetryStateStore(redis)
    retry_gc_store = RedisPendingRevocationRetryGcStore(redis)

    return PendingRevocationReconciler(
        cursor_store=cursor_store,
        lease_store=lease_store,
        retry_state_store=retry_state_store,
        retry_gc_store=retry_gc_store,
        list_pending=accounts.list_pending,
        get_user=accounts.get,
        revoke_sessions=sessions.revoke_all,
        clear_marker=accounts.clear_marker,
        count_pending=accounts.count_pending,
        config=config,
    )


def close_pending_revocation_resources() -> None:
    """Close the child-owned Mongo client during Celery/CLI shutdown."""
    if _resources.mongo_client is not None:
        close_mongo_client(_resources.mongo_client)
        _resources.mongo_client = None


__all__ = ["build_pending_revocation_reconciler", "close_pending_revocation_resources"]
