"""Cognee connection establishment: long-term episodic + procedural memory.

Cognee role:
  - Episodic: store final approved reports → queryable as "what did I review before?"
  - Procedural: store workflow patterns → "how was this clause type resolved before?"

Cognee reuses the SAME Neo4j and Postgres instances as the rest of the app.
Configuration uses the same env vars / settings — Cognee creates its own
internal connection pools but points at the same database endpoints.

Cognee does NOT replace Graphiti:
  Graphiti → structural legal knowledge graph (clause → relationship → entity)
  Cognee   → episodic + procedural memory (final reports, workflow history)

Initialization (in lifespan.py):
    from app.platform.graph.cognee import setup_cognee

    cognee_config = await setup_cognee(settings)
    app.state.cognee_config = cognee_config

    # On shutdown (no explicit close needed — Cognee manages its own pools)
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import cognee
from cognee.infrastructure.databases.cache.config import get_cache_config
from cognee.infrastructure.databases.cache.get_cache_engine import create_cache_engine
from pydantic import BaseModel, ConfigDict, Field

from app.platform.db.postgres import get_database_fields as _database_fields
from app.platform.observability.logging import logger

if TYPE_CHECKING:
    from app.platform.config import Settings
    from app.platform.db.postgres import DatabaseConnectionFields


class CogneeSetupConfig(BaseModel):
    """Credential-free summary of Cognee configuration (no secrets)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    llm_model: str = Field(description="LLM model name")
    embedding_model: str = Field(description="Embedding model name")
    embedding_dimension: int = Field(description="Embedding dimension")
    neo4j_uri: str = Field(description="Neo4j URI (without credentials)")
    postgres_host: str = Field(description="Postgres host")
    postgres_database: str = Field(description="Postgres database")
    vector_provider: str = Field(description="Vector provider")
    schema_name: str = Field(description="Cognee DB schema")
    access_control_enabled: bool = Field(description="Whether access control is enabled")


# ---------------------------------------------------------------------------
# Factory: Setup Cognee with Neo4j + Postgres
# ---------------------------------------------------------------------------

_ACCESS_CONTROL_ENV_KEY = "ENABLE_BACKEND_ACCESS_CONTROL"

# Placeholder defaults from the settings surface. A connection field still
# holding one of these is a configuration that was never made, and using it
# would point agent memory at nothing.
_PLACEHOLDER_VALUES = frozenset({"localhost", "db", "user"})


def _export_cognee_subprocess_env(
    settings: Settings, database_fields: DatabaseConnectionFields
) -> None:
    """Export the process environment Cognee's subprocesses inherit.

    All values come from ``settings`` and the application's own database
    accessor — never hardcoded here. Two consumers need real environ:
    the access-control flag (read by Cognee's default branch before the
    first ``set_*_config`` call — Task 4.2) and the system-database identity
    (Cognee's schema migrations run in a SUBPROCESS ``python -m alembic``,
    which never sees the in-memory ``set_relational_db_config`` call).
    """
    os.environ[_ACCESS_CONTROL_ENV_KEY] = (
        "true" if settings.COGNEE_ACCESS_CONTROL_ENABLED else "false"
    )
    os.environ["DB_PROVIDER"] = "postgres"
    os.environ["DB_HOST"] = database_fields.host
    os.environ["DB_PORT"] = str(database_fields.port)
    os.environ["DB_USERNAME"] = database_fields.username
    os.environ["DB_PASSWORD"] = database_fields.password.get_secret_value()
    os.environ["DB_NAME"] = database_fields.database
    logger.bind(service="cognee", db_host=database_fields.host).debug(
        "Cognee subprocess environment exported"
    )


def _configure_cognee_runtime_environment(settings: Settings) -> None:
    """Point Cognee's cache and migration switches at the platform contract.

    Cognee's session cache defaults to a local SQLite/filesystem path. In this
    application that path is empty because the relational database is supplied
    by the platform, so session recall fails with ``FileNotFoundError`` before
    it can reach the graph. The application already owns a bounded Upstash
    Redis client configuration; export only its non-secret connection fields
    to Cognee's own Redis adapter.

    Cognee also ships a separate Alembic chain. Its migration ledger cannot
    share the application's public ``alembic_version`` table, so the app
    migration ``0040`` owns the small additive ``pipeline_runs`` compatibility
    surface and Cognee's automatic migration runner must stay disabled here.
    """
    redis_scheme = urlparse(settings.REDIS_URL).scheme.lower()
    os.environ["CACHE_BACKEND"] = "redis"
    os.environ["CACHE_HOST"] = settings.REDIS_HOST
    os.environ["CACHE_PORT"] = str(settings.REDIS_PORT)
    os.environ["CACHE_USERNAME"] = settings.REDIS_USERNAME
    os.environ["CACHE_PASSWORD"] = (
        settings.REDIS_PASSWORD.get_secret_value() if settings.REDIS_PASSWORD is not None else ""
    )
    os.environ["CACHE_SSL"] = "true" if redis_scheme == "rediss" else "false"
    os.environ["ENABLE_AUTO_MIGRATIONS"] = "false"

    # Cognee's cache settings are lru-cached and some of its model imports
    # resolve them before the application lifespan has configured the platform
    # environment. Clear only those factories after exporting the values; this
    # is safe before the first request and makes startup order-independent.
    get_cache_config.cache_clear()
    create_cache_engine.cache_clear()


class CogneeSetupError(RuntimeError):
    """Named configuration failure — the memory subsystem cannot start as configured."""


class CogneeDimensionMismatchError(CogneeSetupError):
    """Memory embeddings would not match document embeddings. Boot-stopping."""


async def setup_cognee(settings: Settings) -> CogneeSetupConfig:
    """Configure Cognee to use the same Neo4j + Postgres as the app.

    Cognee creates its own internal connection pools — these are separate
    from app.state.neo4j_driver and app.state.db_engine. The databases
    are the same; the pools are distinct.

    Args:
        settings: Application settings with Neo4j + Postgres credentials.

    Returns:
        A typed, credential-free configuration summary.

    Raises:
        CogneeDimensionMismatchError: If the memory embedding dimension does not
            equal the document embedding dimension. Decision 15 hard-fail class:
            this must stop the boot, not degrade.
        CogneeSetupError: On divergent or placeholder connection settings.
    """
    from app.capabilities.retrieval.embeddings import (  # noqa: PLC0415 — that module reads settings at import time, after Cognee setup is requested
        CHUNK_EMBEDDING_DIM,
    )

    logger.bind(service="cognee").info("Configuring Cognee")

    # Task 4.5 — the relational identity comes from the application's own accessor,
    # so agent memory and the application pool cannot disagree silently.
    database_fields = _database_fields()
    _export_cognee_subprocess_env(settings, database_fields)
    _configure_cognee_runtime_environment(settings)

    if (
        database_fields.host in _PLACEHOLDER_VALUES
        or database_fields.database in _PLACEHOLDER_VALUES
    ):
        msg = (
            "Postgres connection fields still hold placeholder defaults; refusing to "
            f"point agent memory at host={database_fields.host!r} db={database_fields.database!r}"
        )
        raise CogneeSetupError(msg)
    if (
        database_fields.host != settings.POSTGRES_HOST
        or database_fields.port != settings.POSTGRES_PORT
        or database_fields.database != settings.POSTGRES_DB_NAME
    ):
        msg = (
            "Discrete Postgres settings disagree with POSTGRES_URL — agent memory would "
            "connect to a different database than the application"
        )
        raise CogneeSetupError(msg)

    # Task 4.3 — memory embeddings must be comparable with document embeddings;
    # pin both model and dimension, and refuse to boot on divergence.
    expected_dimension = CHUNK_EMBEDDING_DIM
    if expected_dimension != settings.EMBEDDING_DIMENSION:
        msg = (
            f"EMBEDDING_DIMENSION={settings.EMBEDDING_DIMENSION} but the document "
            f"embedder stores width {expected_dimension}; agent memory would embed "
            "into an incomparable space"
        )
        raise CogneeDimensionMismatchError(msg)

    try:
        cognee.config.set_llm_config(
            config_dict={
                "llm_provider": "gemini",
                "llm_model": settings.GEMINI_FLASH_MODEL,
                "llm_api_key": settings.GEMINI_API_KEY.get_secret_value(),
            }
        )
        cognee.config.set_embedding_config(
            config_dict={
                "embedding_provider": "gemini",
                "embedding_model": settings.GEMINI_EMBEDDING_MODEL,
                "embedding_dimensions": settings.EMBEDDING_DIMENSION,
                "embedding_api_key": settings.GEMINI_API_KEY.get_secret_value(),
            }
        )
        cognee.config.set_graph_db_config(
            {
                "graph_database_provider": "neo4j",
                "graph_database_url": settings.NEO4J_URI,
                "graph_database_username": settings.NEO4J_USERNAME,
                "graph_database_password": settings.NEO4J_PASSWORD.get_secret_value(),
            }
        )
        cognee.config.set_relational_db_config(
            {
                "db_provider": "postgres",
                "db_host": database_fields.host,
                "db_port": str(database_fields.port),
                "db_username": database_fields.username,
                "db_password": database_fields.password.get_secret_value(),
                "db_name": database_fields.database,
                "db_path": "",
            }
        )
        # Task 4.4 — explicit vector store; the library default writes embeddings
        # to local files, which is defect two of item 152.
        cognee.config.set_vector_db_config({"vector_db_provider": settings.COGNEE_VECTOR_PROVIDER})
    except Exception as exc:
        exc.add_note("service=cognee, operation=setup_cognee")
        logger.bind(service="cognee").exception("Failed to configure Cognee")
        raise
    else:
        logger.bind(service="cognee").info("Cognee configured successfully")
        return CogneeSetupConfig(
            llm_model=settings.GEMINI_FLASH_MODEL,
            embedding_model=settings.GEMINI_EMBEDDING_MODEL,
            embedding_dimension=settings.EMBEDDING_DIMENSION,
            neo4j_uri=settings.NEO4J_URI,
            postgres_host=database_fields.host,
            postgres_database=database_fields.database,
            vector_provider=settings.COGNEE_VECTOR_PROVIDER,
            schema_name=settings.COGNEE_DB_SCHEMA,
            access_control_enabled=settings.COGNEE_ACCESS_CONTROL_ENABLED,
        )


__all__ = [
    "CogneeDimensionMismatchError",
    "CogneeSetupConfig",
    "CogneeSetupError",
    "setup_cognee",
]
