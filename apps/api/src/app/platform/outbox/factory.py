"""Outbox-relay connection establishment."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from app.platform.db.postgres import get_database_url
from app.platform.messaging import JobBus
from app.platform.observability.logging import logger
from app.platform.outbox import OutboxRelay

if TYPE_CHECKING:
    from celery import Celery
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.platform.messaging import DirectPublicationAdapter


async def create_outbox_relay(
    publisher: DirectPublicationAdapter | JobBus | Celery,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    listener_notification_timeout_seconds: float = 30.0,
) -> OutboxRelay:
    """Build the relay and run its startup scan.

    New callers inject the direct publication adapter (or JobBus). The Celery
    argument remains accepted as a staged-rollout compatibility wrapper; it is
    converted once here so relay publication has one implementation.
    Task ownership (spawning and cancelling the listener) stays with the caller.
    """
    dsn = get_database_url(flavour="plain")
    if isinstance(publisher, JobBus) or hasattr(publisher, "publish"):
        resolved_publisher = cast("DirectPublicationAdapter | JobBus", publisher)
    else:
        # Keep the legacy raw-Celery call shape at this composition seam only.
        from app.platform.broker.celery_producer import (  # noqa: PLC0415 — only the legacy raw-Celery path needs producer settings and signal registration
            DirectPublicationAdapter as CeleryDirectPublicationAdapter,
        )

        resolved_publisher = CeleryDirectPublicationAdapter(cast("Celery", publisher))
    relay = OutboxRelay(
        database_url=dsn,
        publisher=resolved_publisher,
        session_factory=session_factory,
        listener_notification_timeout_seconds=listener_notification_timeout_seconds,
    )
    await relay.run_startup_scan()
    logger.info("Outbox relay started")
    return relay
