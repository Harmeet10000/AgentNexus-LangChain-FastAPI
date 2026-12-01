"""Import-safe composition descriptor for the Agent Saul slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.platform.messaging.names import AGENT_MEMORY_CONSOLIDATION, AGENT_SAUL_TRANSCRIPT_SWEEP
from app.platform.module import Module

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any


def build_routes() -> Sequence[Any]:
    """Bind Agent Saul-owned HTTP routes only in an API process."""
    from .adapters.inbound.http.router import (  # noqa: PLC0415 — only the API process loads these FastAPI routes
        router,
    )

    return (router,)


def build_consumers() -> Sequence[Any]:
    """Bind Agent Saul-owned Celery consumers only in a worker process."""
    from .adapters.inbound.worker.tasks import (  # noqa: PLC0415 — only the matching worker loads and registers these Celery tasks
        agent_memory_consolidation,
        chat_transcript_sweep,
    )

    return (agent_memory_consolidation, chat_transcript_sweep)


def build_schedules() -> Mapping[str, Any]:
    """Build Agent Saul periodic work only in the scheduler process."""
    from celery.schedules import (  # noqa: PLC0415 — only the scheduler process loads Celery's schedule implementation
        crontab,
    )

    return {
        "agent-memory-consolidation-nightly": {
            "task": AGENT_MEMORY_CONSOLIDATION,
            "schedule": crontab(hour=3, minute=30),
            "kwargs": {"tenant_ids": []},
        },
        "agent-saul-transcript-sweep-periodic": {
            "task": AGENT_SAUL_TRANSCRIPT_SWEEP,
            "schedule": crontab(minute="*/15"),
            "options": {"expires": 60},
        },
    }


MODULE = Module(
    name="agent_saul",
    routes=(build_routes,),
    consumers=(build_consumers,),
    schedules=(build_schedules,),
)
