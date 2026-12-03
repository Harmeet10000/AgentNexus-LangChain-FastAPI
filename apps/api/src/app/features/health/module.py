"""Health slice composition descriptor and process-local service factory."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from starlette.requests import Request  # noqa: TC002 — FastAPI resolves Request at runtime

from app.platform.module import Module

if TYPE_CHECKING:
    from typing import Any

# Composition imports below are intentionally inside the factory (D5): loading
# the descriptor for worker/scheduler discovery must not pull in API drivers.


def _routes() -> tuple[Any, ...]:
    """Load HTTP routes only when an API composition root asks for routes."""
    from .adapters.inbound.http.router import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        deep_health_router,
        router,
    )

    return (router, deep_health_router)


def get_health_service(request: Request) -> Any:
    """Build the application service from startup-owned app state.

    Driver imports intentionally live inside this factory. Importing the
    descriptor for worker or scheduler discovery therefore remains cheap and
    independent of the API's database clients.
    """
    from app.features.health.adapters.outbound.celery.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        CeleryProbe,
    )
    from app.features.health.adapters.outbound.mongodb.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        MongoDBProbe,
    )
    from app.features.health.adapters.outbound.neo4j.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        AgentMemoryProbe,
        GraphitiProbe,
        Neo4jProbe,
    )
    from app.features.health.adapters.outbound.postgres.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        PostgresProbe,
    )
    from app.features.health.adapters.outbound.redis.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        RedisProbe,
    )
    from app.features.health.adapters.outbound.system.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        DiskProbe,
        MemoryProbe,
        SystemProbe,
    )
    from app.features.health.application.service import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        HealthService,
    )
    from app.platform.config import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        get_settings,
    )

    state = request.app.state
    settings = get_settings()
    start_time = time.time()
    return HealthService(
        probes=(
            MongoDBProbe(getattr(state, "mongo_client", None)),
            RedisProbe(getattr(state, "redis", None)),
            PostgresProbe(getattr(state, "db_session_local", None)),
            Neo4jProbe(getattr(state, "neo4j_driver", None)),
            GraphitiProbe(getattr(state, "graphiti", None)),
            AgentMemoryProbe(
                getattr(state, "cognee_config", None),
                getattr(state, "neo4j_driver", None),
            ),
            CeleryProbe(getattr(state, "celery", None)),
            MemoryProbe(),
            DiskProbe(),
            SystemProbe(settings.ENVIRONMENT, start_time),
        ),
        environment=settings.ENVIRONMENT,
        start_time=start_time,
    )


def build_startup_probes() -> tuple[Any, ...]:
    """Return the canonical dependency inventory consulted by startup policies."""
    from .adapters.outbound.mongodb.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        check_mongodb,
    )
    from .adapters.outbound.neo4j.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        check_cognee,
        check_graphiti,
        check_neo4j,
        check_neo4j_plugins,
    )
    from .adapters.outbound.postgres.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        check_postgres,
    )
    from .adapters.outbound.redis.probe import (  # noqa: PLC0415 — deferred composition import keeps descriptor discovery free of API drivers
        check_redis,
    )

    return (
        check_postgres,
        check_redis,
        check_mongodb,
        check_neo4j,
        check_neo4j_plugins,
        check_graphiti,
        check_cognee,
    )


MODULE = Module(name="health", routes=(_routes,))
