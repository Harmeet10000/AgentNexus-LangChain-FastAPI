import asyncio
from collections.abc import MutableMapping
from logging.config import fileConfig
from typing import Literal

from sqlalchemy.engine import Connection
from sqlalchemy.schema import SchemaItem

from alembic import context
from app.platform.db.postgres import init_db
from app.platform.observability.logging import logger
from database import Base
from database.alembic_defaults import compare_json_server_default

# ---------------------------------------------------------------------------
# Drop-safety contract: every module below declares SQLAlchemy models that
# register tables on Base.metadata. A missing import = a future autogenerate
# proposing DROP for that table.
# ---------------------------------------------------------------------------
# ponytail: data-driven import so the list is one source of truth, order is
# still load-bearing (payments before subscriptions due to cycle via
# subscriptions.dependencies). Adding a new model = one string in
# database.registry.MODEL_MODULE_NAMES.
from database.registry import MODEL_MODULE_NAMES, register_models

# Side-effect imports — each executes its module body and registers tables.
_MODEL_MODULES = register_models()

# Alembic Config object
config = context.config

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Cognee owns its own schema — never let autogenerate touch it.
MEMORY_SCHEMA_NAME = "cognee_memory"
type AlembicObjectType = Literal[
    "schema",
    "table",
    "column",
    "index",
    "unique_constraint",
    "foreign_key_constraint",
]
type AlembicParentNames = MutableMapping[
    Literal["schema_name", "table_name", "schema_qualified_table_name"], str | None
]


def _is_memory_schema(schema: str | None) -> bool:
    return schema is not None and schema != "public" and schema == MEMORY_SCHEMA_NAME


def include_object(
    obj: SchemaItem,
    name: str | None,
    type_: AlembicObjectType,
    reflected: bool,
    compare_to: SchemaItem | None,
) -> bool:
    """Exclude non-app schemas and reflected public tables the app does not own."""
    schema = getattr(obj, "schema", None)
    if _is_memory_schema(schema):
        return False
    # A reflected table with no metadata counterpart belongs to another system
    # sharing the public schema (Cognee in the live environment). Including it
    # makes autogenerate propose destructive DROP operations for that system.
    if type_ == "table" and reflected and compare_to is None:
        return False
    return not (schema is not None and schema != "public")


def include_name(
    name: str | None, type_: AlembicObjectType, parent_names: AlembicParentNames
) -> bool:
    """Alembic include_name — filter schema names themselves."""
    return not (type_ == "schema" and name == MEMORY_SCHEMA_NAME)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = config.get_main_option("sqlalchemy.url")
    if not url:
        url = "postgresql+asyncpg://localhost/dummy"

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=compare_json_server_default,
        include_object=include_object,
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Run migrations with the provided database connection."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=compare_json_server_default,
        render_as_batch=True,
        include_object=include_object,
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


async def _run_migrations() -> None:
    logger.info("Starting database migrations")
    engine, _ = await init_db()
    logger.info("Database engine initialized for migrations")
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
        logger.info("Database migrations completed successfully")
    await engine.dispose()
    logger.info("Database engine disposed")


async def run_async_migrations() -> None:
    """Run migrations in async mode using init_db() to get the engine."""
    try:
        await _run_migrations()
    except Exception as e:
        logger.bind(error=str(e)).exception("Migration failed")
        raise


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    try:
        asyncio.run(run_async_migrations())
    except Exception as e:
        logger.bind(error=str(e)).exception("Failed to run migrations")
        raise


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
