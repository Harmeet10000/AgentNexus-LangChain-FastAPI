"""Import-safe composition descriptor for the auth slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.platform.module import Module

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any


def build_routes() -> Sequence[Any]:
    """Bind auth-owned HTTP routers only in an API process."""
    from .adapters.inbound.http.admin_users_router import (  # noqa: PLC0415
        router as admin_users_router,
    )
    from .adapters.inbound.http.router import router as auth_router  # noqa: PLC0415
    from .adapters.inbound.http.tenant_router import router as tenant_router  # noqa: PLC0415

    return (auth_router, tenant_router, admin_users_router)


def build_consumers() -> Sequence[Any]:
    """Bind auth-owned Celery consumers only in a worker process."""
    from .adapters.inbound.worker.tasks import (  # noqa: PLC0415
        reconcile_pending_revocations,
        send_password_reset_email,
        send_verification_email,
    )

    return (
        send_verification_email,
        send_password_reset_email,
        reconcile_pending_revocations,
    )


def build_schedules() -> Mapping[str, Any]:
    """Build the auth-owned periodic schedule only in a scheduler process."""
    from celery.schedules import crontab  # noqa: PLC0415

    from app.platform.messaging.names import AUTH_PENDING_REVOCATION_RECONCILE  # noqa: PLC0415

    return {
        "auth-pending-revocation-reconcile": {
            "task": AUTH_PENDING_REVOCATION_RECONCILE,
            "schedule": crontab(minute="*/1"),
            "options": {"expires": 55},
        }
    }


MODULE = Module(
    name="auth",
    routes=(build_routes,),
    consumers=(build_consumers,),
    schedules=(build_schedules,),
)
