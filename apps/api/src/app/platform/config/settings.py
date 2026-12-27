# src/settings.py

import ipaddress
import warnings
from decimal import Decimal
from functools import cache
from typing import Final, Literal, override

from cryptography.exceptions import UnsupportedAlgorithm
from joserfc.errors import JoseError
from joserfc.jwk import RSAKey
from pydantic import Field, PrivateAttr, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PRODUCTION_SECRET_FIELDS: dict[str, list[str]] = {
    "JWT_SECRET_KEY": [
        "super-secret-change-this-in-production",
        "local-development-only-jwt-key-do-not-use-in-production",
    ],
    "NEO4J_PASSWORD": ["password"],
    "GEMINI_API_KEY": [""],
    "RESEND_API_KEY": [""],
    "OAUTH_STATE_SECRET": ["your-oauth-state-secret"],
    "S3_ACCESS_KEY_ID": [""],
    "S3_SECRET_ACCESS_KEY": [""],
    "TAVILY_API_KEY": [""],
    "RERANKER_API_KEY": [""],
    "PINECONE_API_KEY": [""],
    "RABBITMQ_DEFAULT_PASS": ["guest"],
    "RABBITMQ_DEFAULT_USER": ["guest"],
    "POSTGRES_PASSWORD": ["pass"],
    "LANGEXTRACT_API_KEY": ["empty-langextract-api-key"],
}

_JWT_RSA_MIN_BITS = 2048
_JWT_SECRET_MIN_BYTES = 32


def _load_jwt_rsa_key_pair(private_material: str, public_material: str) -> tuple[RSAKey, RSAKey]:
    """Parse and validate RSA keys without exposing secret material in errors."""
    try:
        private_key = RSAKey.import_key(private_material.replace("\\n", "\n"))
        public_key = RSAKey.import_key(public_material.replace("\\n", "\n"))
    except (JoseError, TypeError, ValueError, UnsupportedAlgorithm) as exc:
        exc.add_note("operation=import_jwt_rsa_key_pair")
        message = "Invalid JWT RSA key configuration"
        raise RuntimeError(message) from exc

    valid_roles = private_key.is_private and not public_key.is_private
    valid_size = (
        private_key.private_key is not None
        and private_key.private_key.key_size >= _JWT_RSA_MIN_BITS
        and public_key.public_key.key_size >= _JWT_RSA_MIN_BITS
    )
    matching_pair = (
        private_key.public_key.public_numbers() == public_key.public_key.public_numbers()
    )
    if not valid_roles or not valid_size or not matching_pair:
        message = "Invalid JWT RSA key configuration"
        raise RuntimeError(message)
    return private_key, public_key


#: The width ``search_chunks.embedding`` is created with — pinned here (the
#: single home of the value) because the vector column is concrete for the life
#: of the database, and the embedding-producer setting must never drift from
#: it. The ORM models re-export this name; validators fail fast on drift.
SEARCH_EMBEDDING_DIM: Final[int] = 768


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    _jwt_private_rsa_key: RSAKey | None = PrivateAttr(default=None)
    _jwt_public_rsa_key: RSAKey | None = PrivateAttr(default=None)
    _jwt_previous_private_rsa_key: RSAKey | None = PrivateAttr(default=None)
    _jwt_previous_public_rsa_key: RSAKey | None = PrivateAttr(default=None)

    # Pydantic will now automatically look for the exact UPPERCASE name
    # defined in the class (e.g., Settings.APP_NAME will look for the APP_NAME env var).
    model_config = SettingsConfigDict(
        env_file=".env.development",
        env_file_encoding="utf-8",
        # Case sensitivity is set to True for clarity, but False works too
        # since we are enforcing the case in the model now.
        case_sensitive=True,
        frozen=True,  # Immutable configuration
        extra="ignore",  # Prevents "pollution" from unknown env vars
        hide_input_in_errors=True,
    )

    @field_validator("UVICORN_FORWARDED_ALLOW_IPS")
    @classmethod
    def validate_uvicorn_forwarded_allow_ips(cls, value: str) -> str:
        """Validate and canonicalize Uvicorn's forwarded-header trust entries."""
        entries = [entry.strip() for entry in value.split(",")]
        if not entries or any(not entry for entry in entries):
            message = "UVICORN_FORWARDED_ALLOW_IPS must be a non-empty IP list"
            raise ValueError(message)
        if "*" in entries:
            if entries != ["*"]:
                message = "'*' must be the only forwarded-header trust entry"
                raise ValueError(message)

            # Uvicorn treats this as trust-all, so it has no meaningful list
            # ordering or duplication semantics.
            return "*"

        normalized_entries: set[str] = set()
        for entry in entries:
            try:
                if "/" in entry:
                    normalized_entries.add(str(ipaddress.ip_network(entry, strict=False)))
                else:
                    # Keep a literal IP as a host, rather than serializing it
                    # as an equivalent /32 or /128 network.
                    normalized_entries.add(str(ipaddress.ip_address(entry)))
            except ValueError as error:
                message = "UVICORN_FORWARDED_ALLOW_IPS entries must be IP addresses or CIDRs"
                raise ValueError(message) from error

        return ",".join(sorted(normalized_entries))

    @field_validator("ENVIRONMENT", mode="after")
    @classmethod
    def normalize_environment(cls, value: str) -> str:
        """Production gates compare lowercase; normalize once at load."""
        return value.strip().lower()

    @model_validator(mode="before")
    @classmethod
    def enable_otel_in_production(cls, values: dict[str, object]) -> dict[str, object]:
        # Mode="before" sees the raw value; normalize exactly like the
        # ENVIRONMENT field validator will, or " Production " slips past.
        environment = values.get("ENVIRONMENT") if isinstance(values, dict) else None
        if (
            isinstance(values, dict)
            and "OTEL_ENABLED" not in values
            and isinstance(environment, str)
            and environment.strip().lower() == "production"
        ):
            values["OTEL_ENABLED"] = True
        return values

    @model_validator(mode="before")
    @classmethod
    def validate_embedding_dimension(cls, values: dict[str, object]) -> dict[str, object]:
        if not isinstance(values, dict):
            return values

        dim = values.get("EMBEDDING_DIMENSION")
        model = values.get("GEMINI_EMBEDDING_MODEL", "")
        # mode="before" sees raw env strings: coerce before ANY comparison. A
        # perfectly valid EMBEDDING_DIMENSION=768 from the environment otherwise
        # trips the model warning below (the string "768" != int 768) and would
        # kill startup at the pinned search-column check.
        dim_int: int | None = None
        if dim is not None:
            try:
                dim_int = int(str(dim))
            except ValueError:
                dim_int = None
        embedding_model_dimensions: dict[str, int] = {
            "gemini-embedding-2-preview": 768,
            "text-embedding-004": 768,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
        }
        if isinstance(model, str) and model in embedding_model_dimensions:
            expected = embedding_model_dimensions[model]
            if dim_int is not None and dim_int != expected:
                warnings.warn(
                    f"EMBEDDING_DIMENSION={dim_int} but {model} expects {expected}",
                    stacklevel=2,
                )

        # The site-search column (search_chunks.embedding) is pinned at
        # SEARCH_EMBEDDING_DIM (below), unlike the documents column which
        # derives from this setting. A mismatch cannot be retried or converted
        # at runtime — every search write and vector comparison would be
        # wrong-width — so it is rejected at load, not at first ingest.
        if dim_int is not None and dim_int != SEARCH_EMBEDDING_DIM:
            drifted = (
                f"EMBEDDING_DIMENSION={dim_int} but search_chunks.embedding stores "
                f"{SEARCH_EMBEDDING_DIM}; the setting cannot drift from the "
                "pinned search column (re-embedding would be required and no "
                "conversion exists)."
            )
            raise ValueError(drifted)
        return values

    # --- Application Settings ---
    APP_NAME: str = Field(default="LangChain FastAPI Production")
    APP_VERSION: str = Field(default="1.0.0")
    # ponytail: baked at `docker build --build-arg GIT_SHA=...` (prod.Dockerfile), fallback = unknown locally.
    GIT_SHA: str = Field(default="unknown")
    BUILD_DATE: str = Field(default="unknown")
    ENVIRONMENT: str = Field(default="development")
    API_PREFIX: str = Field(default="/api/v1")
    # Wildcard origins cannot be combined safely with credentialed requests.
    # Keep local development convenient, but never make the insecure wildcard
    # the default that a production process inherits.
    CORS_ORIGINS: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    CORS_ALLOW_METHODS: list[str] = Field(
        default_factory=lambda: ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"]
    )
    CORS_ALLOW_HEADERS: list[str] = Field(
        default_factory=lambda: [
            "Content-Type",
            "Authorization",
            "X-Correlation-ID",
            "Accept",
            "Cache-Control",
            "Connection",
        ]
    )
    CORS_EXPOSE_HEADERS: list[str] = Field(
        default_factory=lambda: [
            "X-Total-Count",
            "X-Correlation-ID",
            "X-Process-Time",
            "Link",
            "Deprecation",
            "Sunset",
        ]
    )
    CORS_ALLOW_CREDENTIALS: bool = Field(default=True)
    CORS_MAX_AGE: int = Field(default=3600)

    # --- Server Configuration ---
    HOST: str = Field(default="0.0.0.0")  # noqa: S104 — bind address, not a hardcoded secret

    # --- Server Configuration ---
    PORT: int = Field(default=5000)
    WORKERS: int = Field(default=1)

    # --- API Versioning ---
    API_SUNSET_DATE: str = Field(default="2027-06-15")
    API_V2_BASE_PATH: str = Field(default="/api/v2")
    STRICT_ENVELOPE_ENFORCE: bool = Field(default=False)
    PLAYWRIGHT_HOST_PLATFORM_OVERRIDE: str | None = Field(default=None)

    # --- MCP Configuration ---
    MCP_ENABLE_STDIO: bool = Field(default=True)
    MCP_ENABLE_HTTP: bool = Field(default=True)
    MCP_SERVER_NAME: str = Field(default="LangChain FastAPI MCP")
    MCP_HTTP_PATH: str = Field(default="/mcp")
    MCP_HTTP_TRANSPORT: str = Field(default="http")
    MCP_RUN_TRANSPORT: str = Field(default="stdio")
    MCP_HOST: str = Field(default="0.0.0.0")  # noqa: S104 — bind address, not a hardcoded secret
    MCP_PORT: int = Field(default=8001)
    MCP_LOG_LEVEL: str = Field(default="INFO")
    MCP_REQUIRE_AUTH: bool = Field(default=True)
    MCP_REQUEST_TIMEOUT_SECONDS: int = Field(default=30)
    MCP_DEFAULT_PAGE_SIZE: int = Field(default=10)
    MCP_MAX_PAGE_SIZE: int = Field(default=50)
    MCP_MAX_RESULT_BYTES: int = Field(default=524288)
    MCP_SERVER_ENABLED_TOOLS: list[str] = Field(default_factory=list)
    MCP_RATE_LIMIT_BURST: int = Field(default=20)
    MCP_RATE_LIMIT_RATE: int = Field(default=20)
    MCP_RATE_LIMIT_PERIOD_SECONDS: int = Field(default=60)
    MCP_CLIENT_ENABLED: bool = Field(default=True)
    MCP_CLIENT_SERVER_CONFIGS: str = Field(default="[]")
    MCP_CLIENT_DEFAULT_TIMEOUT_SECONDS: int = Field(default=15)
    MCP_CLIENT_MAX_CONCURRENCY: int = Field(default=10)
    MCP_CLIENT_RETRY_ATTEMPTS: int = Field(default=3)
    MCP_CLIENT_CIRCUIT_BREAKER_THRESHOLD: int = Field(default=3)
    MCP_CLIENT_CIRCUIT_BREAKER_COOLDOWN_SECONDS: int = Field(default=60)

    # --- Mongo Database ---
    MONGODB_URI: str = Field(default="mongodb://localhost:27017/langchain_db")
    MONGODB_DB_NAME: str = Field(default="langchain_db")

    # --- PostgreSQL Database ---
    POSTGRES_URL: str = Field(default="postgresql://user:pass@host/db")  # Added this missing field
    POSTGRES_HOST: str = Field(default="localhost", min_length=1)
    POSTGRES_PORT: int = Field(default=5432, ge=1, le=65535)
    POSTGRES_USERNAME: str = Field(default="user", min_length=1)
    POSTGRES_PASSWORD: SecretStr = Field(default=SecretStr("pass"))
    POSTGRES_DB_NAME: str = Field(default="db", min_length=1)
    POSTGRES_MAX_OVERFLOW: int = Field(default=10)  # Added this missing field
    POSTGRES_POOL_SIZE: int = Field(default=5)  # Added this missing field
    POSTGRES_POOL_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0)
    POSTGRES_POOL_RECYCLE_SECONDS: int = Field(default=3600, gt=0)
    # PostgreSQL applies these per connection.  Keep the idle-in-transaction
    # deadline finite: a leaked transaction must still be reclaimed, while
    # retrieval is free to spend time in remote model/reranker calls because
    # those calls no longer hold a database session.
    POSTGRES_STATEMENT_TIMEOUT_MS: int = Field(default=30000, ge=0)
    POSTGRES_IDLE_IN_TRANSACTION_TIMEOUT_MS: int = Field(default=120000, ge=0)
    POSTGRES_LISTENER_NOTIFICATION_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0)

    # --- Neo4j Database ---
    NEO4J_URI: str = Field(default="bolt://localhost:7687")
    NEO4J_USERNAME: str = Field(default="neo4j")
    NEO4J_PASSWORD: SecretStr = Field(default=SecretStr("password"))
    NEO4J_DATABASE: str = Field(default="neo4j")

    # --- Redis Cache ---
    REDIS_URL: str = Field(default="redis://localhost:6379")
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_USERNAME: str = Field(default="default")
    REDIS_PASSWORD: SecretStr | None = Field(default=None)
    REDIS_SOCKET_TIMEOUT: float = Field(default=30.0, gt=0)
    REDIS_SOCKET_CONNECT_TIMEOUT: float = Field(default=120.0, gt=0)

    # Note: REDIS_DB and CACHE_TTL were not in your ENV, so they remain as defaults
    REDIS_DB: int = Field(default=0)
    CACHE_TTL: int = Field(default=3600)

    # G8 (2026-11-15 smoke): per-process Redis connection budgets.  The
    # deployment runs one API process and three worker processes against a
    # Redis Cloud instance that enforces a server-side client cap; every pool
    # used to be unbounded, so a 40-request parallel burst crossed the plan's
    # client limit and Redis then refused EVERY connection with
    # "max number of clients reached" for ~22 minutes with no self-recovery.
    # Documented process budget: API <= 50 + 3 workers <= 16 each = <= 98
    # clients total, well under the client cap of even the smallest paid
    # Redis Cloud tiers, leaving headroom for operational tooling.
    REDIS_MAX_CONNECTIONS: int = Field(default=50, ge=1)
    REDIS_WORKER_MAX_CONNECTIONS: int = Field(default=16, ge=1)
    # Handles must survive the documented 24-hour HITL pause window.
    EVIDENCE_HANDLE_TTL_SECONDS: int = Field(default=86_400, ge=86_400, le=7 * 86_400)

    # ---RabbitMQ Configuration---
    RABBITMQ_URL: str = Field(default="amqp://guest:guest@localhost:5672//")
    RABBITMQ_PRIVATE_URL: str = Field(default="amqp://guest:guest@localhost:5672//")
    RABBITMQ_DEFAULT_USER: str = Field(default="guest")
    RABBITMQ_DEFAULT_PASS: SecretStr = Field(default=SecretStr("guest"))
    RABBITMQ_NODENAME: str = Field(default="rabbit@localhost")
    CELERY_DEFAULT_QUEUE: str = Field(default="default")
    CELERY_DEFAULT_EXCHANGE: str = Field(default="tasks")
    CELERY_DEFAULT_ROUTING_KEY: str = Field(default="task.default")
    CELERY_DEAD_LETTER_EXCHANGE: str = Field(default="tasks.dlx")
    CELERY_DEAD_LETTER_QUEUE: str = Field(default="default.dlq")
    CELERY_DEAD_LETTER_ROUTING_KEY: str = Field(default="task.default.dlq")
    # Ingestion gets its own queue on the same task exchange, consumed by its own
    # worker service. Document ingestion is minutes of model work per message;
    # sharing one queue with sub-second billing and transactional-email tasks
    # means those wait behind it whenever every worker slot is busy. The
    # prefetch-of-one setting does not help: it stops one worker hoarding
    # messages, and does nothing about head-of-line blocking once every slot is
    # occupied. Two queues with disjoint consumers is what removes the coupling.
    CELERY_INGESTION_QUEUE: str = Field(default="ingestion")
    CELERY_INGESTION_ROUTING_KEY: str = Field(default="task.ingestion")
    CELERY_CRAWLER_QUEUE: str = Field(default="crawler")
    CELERY_CRAWLER_ROUTING_KEY: str = Field(default="task.crawler")
    # Worker role profiles are the single command-level source for these
    # values.  Keeping them configurable allows capacity tuning without
    # duplicating flags in Make/Compose.
    CELERY_DEFAULT_CONCURRENCY: int = Field(default=8, ge=1)
    CELERY_INGESTION_CONCURRENCY: int = Field(default=2, ge=1)
    CELERY_CRAWLER_CONCURRENCY: int = Field(default=2, ge=1)
    CELERY_DEFAULT_MAX_TASKS_PER_CHILD: int = Field(default=500, ge=1)
    CELERY_INGESTION_MAX_TASKS_PER_CHILD: int = Field(default=100, ge=1)
    CELERY_CRAWLER_MAX_TASKS_PER_CHILD: int = Field(default=100, ge=1)
    # Celery's --max-memory-per-child unit is KiB.  Torch/transformers/docling
    # give each prefork child a ~0.5-0.9 GiB import baseline before task state,
    # so the cap bounds growth per task rather than the import floor.
    CELERY_DEFAULT_MAX_MEMORY_PER_CHILD: int = Field(default=1_000_000, ge=1)
    CELERY_INGESTION_MAX_MEMORY_PER_CHILD: int = Field(default=1_000_000, ge=1)
    CELERY_CRAWLER_MAX_MEMORY_PER_CHILD: int = Field(default=1_000_000, ge=1)
    CELERY_BEAT_SCHEDULE_FILE: str = Field(default="celerybeat-schedule")
    CELERY_RETRY_MAX_RETRIES: int = Field(default=5)
    CELERY_RETRY_BACKOFF_MAX: int = Field(default=600)
    CELERY_DEFAULT_RETRY_DELAY: int = Field(default=5)
    CELERY_TASK_SOFT_TIME_LIMIT: int = Field(default=270)
    CELERY_TASK_TIME_LIMIT: int = Field(default=300)
    CELERY_TASK_RESULT_EXPIRES: int = Field(default=3600)
    CELERY_WORKER_MAX_TASKS_PER_CHILD: int = Field(default=500)
    CELERY_IDEMPOTENCY_TTL_SECONDS: int = Field(default=86400)
    CELERY_CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = Field(default=5)
    CELERY_CIRCUIT_BREAKER_RECOVERY_TIMEOUT: int = Field(default=60)
    # Pending role-change revocations are eventual cleanup, never the request
    # authorization decision.  The kill switch pauses cleanup without
    # weakening epoch checks or the existing per-request validation.
    AUTH_PENDING_REVOCATION_ENABLED: bool = Field(default=True)
    AUTH_PENDING_REVOCATION_BATCH_SIZE: int = Field(default=50, ge=1, le=500)
    AUTH_PENDING_REVOCATION_LEASE_SECONDS: int = Field(default=120, ge=15, le=900)
    AUTH_PENDING_REVOCATION_MAX_ATTEMPTS: int = Field(default=8, ge=1, le=100)
    AUTH_PENDING_REVOCATION_BACKOFF_BASE_SECONDS: int = Field(default=15, ge=1, le=3600)
    AUTH_PENDING_REVOCATION_BACKOFF_MAX_SECONDS: int = Field(default=900, ge=1, le=86_400)
    AUTH_PENDING_REVOCATION_BACKOFF_JITTER_SECONDS: int = Field(default=5, ge=0, le=300)
    AUTH_PENDING_REVOCATION_OLDEST_ALERT_SECONDS: int = Field(default=300, ge=1)
    AUTH_PENDING_REVOCATION_MAX_RUNTIME_SECONDS: int = Field(default=45, ge=1, le=270)
    CRAWL_JOB_TTL_SECONDS: int = Field(default=86_400, ge=300, le=7_776_000)
    CRAWL_JOB_MAX_RESULT_BYTES: int = Field(default=8_000_000, ge=100_000, le=50_000_000)

    # --- Credit System ---
    CREDIT_EXPIRATION_CRON_HOUR: int = Field(
        default=3, description="Hour of day for credit expiration job (0-23)"
    )
    CREDIT_EXPIRATION_CRON_MINUTE: int = Field(
        default=0, description="Minute of day for credit expiration job (0-59)"
    )
    CREDIT_RECONCILIATION_CRON_HOUR: int = Field(
        default=4, description="Hour of day for credit reconciliation job (0-23)"
    )
    CREDIT_RECONCILIATION_CRON_MINUTE: int = Field(
        default=0, description="Minute of day for credit reconciliation job (0-59)"
    )
    CREDIT_RECONCILIATION_CRON_DAY_OF_WEEK: str = Field(
        default="0", description="Day of week for reconciliation (0=Sunday)"
    )

    # --- Provider-neutral chat model selection ---
    # Gemini remains the backwards-compatible default. Other LangChain
    # providers can be selected without graph changes using AI_MODEL_PROVIDER
    # and the corresponding tier model fields.
    AI_MODEL_PROVIDER: str = Field(default="google_genai", min_length=1)
    AI_FAST_MODEL: str | None = Field(default=None)
    AI_REASONING_MODEL: str | None = Field(default=None)
    AI_VISION_MODEL: str | None = Field(default=None)

    # --- Google Gemini API ---
    GEMINI_API_KEY: SecretStr = Field(default=SecretStr(""))
    GEMINI_FLASH_MODEL: str = Field(default="gemini-3.1-flash")
    GEMINI_PRO_MODEL: str = Field(default="gemini-3.1-pro")
    GEMINI_VISION_MODEL: str = Field(default="gemini-2.5-flash-image")
    GEMINI_EMBEDDING_MODEL: str = Field(default="gemini-embedding-2-preview")
    GEMINI_TEMPERATURE: float = Field(default=0.7, ge=0.0, le=2.0)
    GEMINI_TOP_P: float = Field(default=0.8, ge=0.0, le=1.0)
    GEMINI_TOP_K: int = Field(default=20, gt=0)
    GEMINI_MAX_TOKENS: int = Field(default=2048)
    GEMINI_CONTEXT_CACHE_TTL: str = Field(default="3600s", min_length=1)
    # Provider-specific credentials and defaults used when the selected
    # provider is not Google. Explicit fields prevent accidental routing to a
    # provider with the wrong credential or model family.
    OPENAI_API_KEY: SecretStr = Field(default=SecretStr(""))
    OPENAI_SMALL_MODEL: str = Field(default="gpt-4o-mini", min_length=1)
    OPENAI_LARGE_MODEL: str = Field(default="gpt-4o", min_length=1)
    ANTHROPIC_API_KEY: SecretStr = Field(default=SecretStr(""))
    ANTHROPIC_SMALL_MODEL: str = Field(default="claude-3-5-haiku-latest", min_length=1)
    ANTHROPIC_LARGE_MODEL: str = Field(default="claude-3-5-sonnet-latest", min_length=1)
    LANGEXTRACT_API_KEY: SecretStr = Field(default=SecretStr("empty-langextract-api-key"))
    # LangExtract's model_id is provider-routed; keep this exact and validated
    # so stale settings cannot silently downgrade document extraction.
    LANGEXTRACT_MODEL: Literal["gemini-3.5-flash-lite"] = Field(default="gemini-3.5-flash-lite")
    # Calls are charged per source chunk and extraction pass.  The cap remains
    # global across all contracts and Celery retries, so chunk size is an
    # explicit cost/control knob rather than an implicit provider default.
    LANGEXTRACT_MAX_CONTRACTS: int = Field(default=8, ge=1, le=64)
    LANGEXTRACT_MAX_MODEL_CALLS: int = Field(default=256, ge=0)
    LANGEXTRACT_MAX_CHAR_BUFFER: int = Field(default=1000, ge=1, le=100_000)
    LANGEXTRACT_MAX_INPUT_TOKENS: int = Field(default=200_000, ge=0)
    LANGEXTRACT_MAX_OUTPUT_TOKENS: int = Field(default=100_000, ge=0)
    LANGEXTRACT_MAX_COST_USD: float = Field(default=10.0, ge=0)
    # Pass-2 relationship extraction shares: a dedicated bounded sub-pool so
    # the second pass can never be raided by future passes (defaults mirror
    # the typed fallbacks in extraction.langextract.relationships).
    LANGEXTRACT_RELATIONSHIP_PASS_ENABLED: bool = Field(default=True)
    LANGEXTRACT_RELATIONSHIP_MAX_MODEL_CALLS: int = Field(default=8, ge=0)
    LANGEXTRACT_RELATIONSHIP_MAX_INPUT_TOKENS: int = Field(default=50_000, ge=0)
    LANGEXTRACT_RELATIONSHIP_MAX_OUTPUT_TOKENS: int = Field(default=25_000, ge=0)
    LANGEXTRACT_RELATIONSHIP_MAX_COST_USD: float = Field(default=2.5, ge=0)
    LANGEXTRACT_RELATIONSHIP_MAX_EDGES_PER_BOUNDARY: int = Field(default=32, ge=1)
    # Conservative configurable estimate for Gemini 3.5 Flash-Lite. Token and
    # call caps remain the primary guard when provider pricing changes.
    LANGEXTRACT_COST_PER_1K_TOKENS_USD: float = Field(default=0.0001, ge=0)
    LANGEXTRACT_WALL_CLOCK_SECONDS: float = Field(default=900.0, gt=0, le=3600.0)
    LANGEXTRACT_EXTRACTION_PASSES: int = Field(default=3, ge=1, le=20)
    LANGEXTRACT_MAX_WORKERS: int = Field(default=12, ge=1, le=64)

    # --- Pinecone Vector Database ---
    PINECONE_API_KEY: SecretStr = Field(default=SecretStr(""))
    PINECONE_ENVIRONMENT: str = Field(default="")
    PINECONE_INDEX_NAME: str = Field(default="langchain-index")
    PINECONE_DIMENSION: int = Field(default=768)
    PINECONE_METRIC: str = Field(default="cosine")

    # --- Embedding ---
    EMBEDDING_DIMENSION: int = Field(default=768, gt=0)

    # --- Agent Memory (cognee) ---
    # Schema the memory library owns inside the application database; excluded
    # from alembic autogenerate by apps/api/src/alembic/env.py's include_object filter.
    COGNEE_DB_SCHEMA: str = Field(
        default="cognee_memory",
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )
    # Prefix for conversation-partition names — the only tenant boundary while
    # backend access control is unavailable on this handler/provider pair.
    COGNEE_DATASET_PREFIX: str = Field(default="legal")
    # Vector store the memory library writes embeddings to. Must be explicit:
    # the library default lands them in local files (defect two, item 152).
    COGNEE_VECTOR_PROVIDER: Literal["pgvector"] = Field(default="pgvector")
    # Written into the process environment before the first memory configuration
    # call. MUST stay False on this repository's neo4j+ladybug handler pair:
    # enabling multi-user access control there raises EnvironmentError inside
    # cognee's vector migrations (Decision 6 / NG6). The partition name built by
    # AgentMemoryService.memory_partition is the tenant boundary instead.
    COGNEE_ACCESS_CONTROL_ENABLED: bool = Field(default=False)
    # Agent Saul long-term memory persistence (task 6.10,
    # harden-agent-saul-evidence-pipeline). The write seam is already gated on
    # an authorized human approval at the node; this flag is the deployment
    # gate on top of it — while False, even approved reports perform zero
    # memory writes. Fail-closed default: rollout enables it only after the
    # approved-output gates (9.5) pass.
    AGENT_CONSOLE_ENABLED: bool = Field(default=False)
    AGENT_SAUL_MEMORY_PERSIST_ENABLED: bool = Field(default=False)

    # --- LangSmith ---
    # Renamed to match the variable in your ENV file: LANGSMITH_TRACING=true
    LANGSMITH_TRACING: bool = Field(default=False)
    LANGSMITH_ENDPOINT: str = Field(default="https://api.smith.langchain.com")
    LANGSMITH_API_KEY: SecretStr = Field(
        default=SecretStr("")
    )  # Note: Your ENV had LANGSMITH_API_KEY
    LANGSMITH_PROJECT: str = Field(default="langchain-production")
    LANGCHAIN_PROJECT: str = Field(
        default="langchain-production"
    )  # Note: Your ENV had LANGCHAIN_PROJECT

    # --- Crawl4AI Configuration ---
    CRAWL4AI_HEADLESS: bool = Field(default=True)
    CRAWL4AI_TIMEOUT: int = Field(default=30000)
    CRAWL4AI_USER_AGENT: str = Field(
        default="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )
    CRAWL4AI_PROXY: str | None = Field(default=None)
    CRAWL4AI_PROXY_ENABLED: bool = Field(default=False)
    CRAWL4AI_MAX_DEPTH: int = Field(default=3)
    CRAWL4AI_MAX_PAGES: int = Field(default=10)
    CRAWL4AI_MAX_CONTENT_SIZE: int = Field(default=102400)  # 100KB
    CRAWL4AI_EXCLUDED_TAGS: str = Field(default="nav,footer,header,aside,form")
    CRAWL4AI_WORD_COUNT_THRESHOLD: int = Field(default=30)
    CRAWL4AI_PRUNING_THRESHOLD: float = Field(default=0.5)
    CRAWL4AI_PAGE_TIMEOUT: int = Field(default=30000)
    CRAWL4AI_WAIT_UNTIL: str | None = Field(default=None)
    CRAWL4AI_WAIT_FOR: str | None = Field(default=None)
    CRAWL4AI_VIEWPORT_WIDTH: int = Field(default=1280)
    CRAWL4AI_VIEWPORT_HEIGHT: int = Field(default=720)
    CRAWL4AI_STEALTH: bool = Field(default=False)
    CRAWL4AI_RATE_LIMIT_DELAY_MIN: float = Field(default=0.5)
    CRAWL4AI_RATE_LIMIT_DELAY_MAX: float = Field(default=1.0)

    # --- Crawl4AI: Magic mode ---
    CRAWL4AI_MAGIC: bool = Field(default=False)
    CRAWL4AI_LOCALE: str | None = Field(default=None)
    CRAWL4AI_TIMEZONE_ID: str | None = Field(default=None)
    CRAWL4AI_GEO_LAT: float | None = Field(default=None)
    CRAWL4AI_GEO_LON: float | None = Field(default=None)

    # --- Crawl4AI: Monitor ---
    CRAWL4AI_ENABLE_MONITOR: bool = Field(default=False)

    # --- Crawler Egress Boundary ---
    # The crawler worker reaches public destinations only through the
    # deployment's fail-closed proxy. These fields are the *declaration* of
    # that boundary; the typed policy in app.features.crawler.application.egress rejects an
    # absent or unsafe combination instead of degrading to direct networking.
    CRAWLER_EGRESS_ENABLED: bool = Field(default=True)
    CRAWLER_EGRESS_PROXY_URL: str | None = Field(default=None)
    # Operator-controlled public URL the preflight must be able to fetch
    # through the proxy. It is a probe, not an allowlist entry.
    CRAWLER_EGRESS_PUBLIC_PROBE_URL: str | None = Field(default=None)
    # Loopback URL the preflight must be *denied* by the policy. Plain HTTP so
    # the proxy answers with a denial response instead of a CONNECT failure.
    CRAWLER_EGRESS_LOOPBACK_PROBE_URL: str = Field(default="http://127.0.0.1:9/")
    CRAWLER_EGRESS_PREFLIGHT_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0, le=60)
    # Only HTTP/80 and HTTPS/443 may ever be requested by the browser.
    CRAWLER_EGRESS_ALLOWED_SCHEME_PORTS: str = Field(default="http:80,https:443")
    # Comma-separated hosts allowed to bypass the HTTP proxy. Only internal
    # destinations are accepted; a public name here would reopen the boundary.
    CRAWLER_EGRESS_NO_PROXY: str = Field(default="")
    # Crawler-worker-only endpoint of the fixed-destination managed-Redis
    # relay. When set, the worker reaches Redis *only* through it.
    CRAWLER_REDIS_RELAY_HOST: str | None = Field(default=None)
    CRAWLER_REDIS_RELAY_PORT: int = Field(default=6379, ge=1, le=65535)
    CRAWLER_REDIS_RELAY_CA_FILE: str | None = Field(default=None)
    CRAWLER_REDIS_RELAY_CERT_FILE: str | None = Field(default=None)
    CRAWLER_REDIS_RELAY_KEY_FILE: str | None = Field(default=None)
    # External (provider) processing inside the crawler worker. Off by
    # default: a provider transport that cannot honour the proxy boundary
    # must stay disabled rather than regain direct egress.
    CRAWLER_EXTERNAL_PROCESSING_ENABLED: bool = Field(default=False)

    # --- Tavily Search Configuration ---
    TAVILY_API_KEY: SecretStr = Field(default=SecretStr(""))
    TAVILY_BASE_URL: str = Field(default="https://api.tavily.com")
    TAVILY_MAX_RESULTS_LIMIT: int = Field(default=20)
    TAVILY_TIMEOUT_SECONDS: float = Field(default=30.0)

    # --- Reranker Configuration ---
    RERANKER_PROVIDER: Literal["hosted"] = Field(default="hosted")
    # rerank-v3.5: the current generation on the account (plain rerank-v3.0 is
    # not offered to new accounts — verified against /v1/models, 2026-11-14).
    RERANKER_MODEL: str = Field(default="rerank-v3.5")
    RERANKER_API_KEY: SecretStr = Field(default=SecretStr(""))
    RERANKER_ENDPOINT: str = Field(default="https://api.cohere.com/v2/rerank")
    RERANKER_TIMEOUT_SECONDS: float = Field(default=30.0)
    # The served-path rerank gate. Default ON per the recorded measurement —
    # evals/reports/live_rerank_comparison_legal_retrieval_v2.json (MRR +26.7%
    # relative on the coverable queries, +1.1 s/query, 20/155 Cohere 429s
    # degraded honestly to fused order; the delta is a conservative lower
    # bound on the partial corpus). Full-corpus confirmation is PENDING corpus
    # completion. Flipping OFF reverts the served path to fused order without
    # a deploy; disabled is a normal serving state, never a provisioning
    # failure.
    DOCUMENTS_RERANK_ENABLED: bool = Field(default=True)

    # --- Crawl/Search Rate Limiting ---
    CRAWL_RATE_LIMIT_PER_MINUTE: int = Field(default=10)
    CRAWL_RATE_LIMIT_PER_HOUR: int = Field(default=100)
    SEARCH_RATE_LIMIT_PER_MINUTE: int = Field(default=30)
    SEARCH_RATE_LIMIT_PER_HOUR: int = Field(default=500)

    # --- Site Search (hybrid retrieval feature) ---
    # Defaults ported from the legacy search feature constants; the feature
    # reads these, never module constants, for tunables.
    SEARCH_DEFAULT_PAGE_SIZE: int = Field(default=20, ge=1)
    SEARCH_MAX_PAGE_SIZE: int = Field(default=100, ge=1)
    SEARCH_CACHE_TTL_SECONDS: int = Field(default=900, ge=1)
    SEARCH_RAG_DEFAULT_TOKEN_BUDGET: int = Field(default=2000, ge=1)
    SEARCH_HYBRID_CANDIDATE_LIMIT: int = Field(default=50, ge=1)
    SEARCH_RRF_K: int = Field(default=60, ge=1)
    SEARCH_INGEST_CHUNK_SIZE: int = Field(default=512, ge=1)
    SEARCH_INGEST_CHUNK_OVERLAP: int = Field(default=64, ge=0)
    SEARCH_INGEST_EMBEDDING_BATCH_SIZE: int = Field(default=200, ge=1)
    SEARCH_ANALYZE_THRESHOLD_CHUNKS: int = Field(default=10_000, ge=0)
    SEARCH_DISKANN_QUERY_SEARCH_LIST_SIZE: int = Field(default=100, ge=1)
    SEARCH_DISKANN_QUERY_RESCORE: int = Field(default=50, ge=1)
    SEARCH_CHUNKS_BM25_INDEX_NAME: str = Field(default="search_chunks_bm25_idx")
    SEARCH_TRIGRAM_SIMILARITY_THRESHOLD: float = Field(default=0.1, ge=0.0, le=1.0)
    # How long the task->tenant ownership record written at ingest survives.
    # It is the authorization source for GET /search/ingest/{task_id} while a
    # task is queued (the Celery result payload only carries the tenant after
    # a worker runs), so it must outlive any realistic polling window.
    SEARCH_TASK_OWNER_TTL_SECONDS: int = Field(default=86_400, ge=1)

    # --- Documents ask-path retrieval (fused branches) ---
    # Relationship-graph fusion branch (retrieval-measurement-gate): DEFAULT
    # OFF. The branch registers in the branch registry but joins the fusion
    # only when this flag is set and a Graphiti client is wired; its fusion
    # weight is the measured constant RRF_WEIGHT_GRAPHITI (documents domain
    # constants, citing evals/reports/graphiti_branch_legal_retrieval_v2_wave4.json).
    # Flipping the default on is a later change that cites that report.
    # Disabled is a normal serving state, never a provisioning failure.
    DOCUMENTS_GRAPHITI_FUSION_ENABLED: bool = Field(default=False)
    # Reviewer console surfaces are opt-in. Capture and review APIs remain
    # available to existing callers regardless of this presentation gate.
    RETRIEVAL_FEEDBACK_CONSOLE_ENABLED: bool = Field(default=False)

    # --- Documents ingest-time contextual preambles (contextual-chunk-retrieval) ---
    # DEFAULT OFF until a recorded baseline comparison per document class
    # supports default-on (the spec's measured-adoption requirement). When
    # disabled, ingested chunks are explicitly marked context-free in
    # metadata rather than silently carrying context-less preambles.
    DOCUMENTS_CONTEXTUAL_PREAMBLE_ENABLED: bool = Field(default=False)
    # Per-stage budgets for the retrieval loop (agentic-retrieval-loop G6).
    # Enabled by default with generous, behaviour-preserving defaults; the
    # maps override the module defaults per stage (latency in ms, billable
    # calls per ask). Exhaustion produces the typed degraded outcome naming
    # the stage — never an unbounded run.
    DOCUMENTS_STAGE_BUDGETS_ENABLED: bool = Field(default=True)
    DOCUMENTS_STAGE_BUDGET_LATENCY_MS: dict[str, int] = Field(default_factory=dict)
    DOCUMENTS_STAGE_BUDGET_MAX_CALLS: dict[str, int] = Field(default_factory=dict)
    # Standing degradation alert (task 4.2): fired when budget degradations
    # persist across this many events inside the window — deliberately earlier
    # and distinct from the harden change's pilot-kill criteria (9.8), which
    # consume this alert as an input to a separate, later decision.
    DOCUMENTS_STAGE_BUDGET_ALERT_THRESHOLD: int = Field(default=5, ge=1)
    DOCUMENTS_STAGE_BUDGET_ALERT_WINDOW_SECONDS: int = Field(default=300, ge=1)
    # Section-level context hydration for generation (small-to-big, G5):
    # DEFAULT ON after the 2026-11-27 paired live-generation measurement
    # recovered 4/4 hidden section facts across contracts, filings, judgments,
    # and statutes while preserving the matched-clause citation in every arm.
    # Reversible through the same flag if served-path evidence regresses.
    DOCUMENTS_SECTION_HYDRATION_ENABLED: bool = Field(default=True)

    # --- Explicit retrieval dependency timeouts (harden 5.2) ---
    # Every retrieval-surface dependency (Postgres fusion, Redis cache,
    # Graphiti narrowing) gets an explicit deadline so an outage surfaces as a
    # typed timeout/transient status — never an indistinguishable empty
    # result. The reranker's deadline is the existing RERANKER_TIMEOUT_SECONDS
    # (the HostedReranker's httpx timeout); no second knob is added.
    DOCUMENTS_RETRIEVAL_POSTGRES_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0)
    DOCUMENTS_RETRIEVAL_REDIS_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0)
    DOCUMENTS_RETRIEVAL_GRAPHITI_TIMEOUT_SECONDS: float = Field(default=15.0, gt=0)

    # --- Sustained-rise degradation alerts (harden 5.9 / legal-corpus O1) ---
    # A degradation counter that rises above `threshold` events inside
    # `window_seconds` fires the structured `document_degradation_alert` log
    # event (tenant-safe correlation only — no legal text). The G6 budget
    # alert (DOCUMENTS_STAGE_BUDGET_ALERT_*) is the retrieval-loop instance of
    # the same convention.
    DOCUMENTS_DEGRADATION_ALERTS_ENABLED: bool = Field(default=True)
    DOCUMENTS_DEGRADATION_ALERT_THRESHOLD: int = Field(default=5, ge=1)
    DOCUMENTS_DEGRADATION_ALERT_WINDOW_SECONDS: int = Field(default=300, ge=1)

    # --- Redis Cache for Crawler ---
    REDIS_CRAWL_CACHE_TTL: int = Field(default=3600)  # 1 hour

    # --- Logging ---
    DEBUG: bool = Field(default=False)
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FORMAT: str = Field(default="json")
    LOG_BACKTRACE: bool = Field(default=True)
    LOG_DIAGNOSE: bool = Field(default=True)

    # --- Rate Limiting ---
    RATE_LIMIT_ENABLED: bool = Field(default=True)
    RATE_LIMIT_REQUESTS: int = Field(default=100)
    RATE_LIMIT_PERIOD: int = Field(default=60)

    # --- FastAPI Guard ---
    FASTAPI_GUARD_PASSIVE_MODE: bool | None = Field(default=None)
    FASTAPI_GUARD_ENFORCE_HTTPS: bool | None = Field(default=None)
    FASTAPI_GUARD_ENABLE_REDIS: bool = Field(default=True)
    FASTAPI_GUARD_TRUSTED_PROXIES: list[str] = Field(default_factory=list)
    FASTAPI_GUARD_TRUSTED_PROXY_DEPTH: int = Field(default=1)
    FASTAPI_GUARD_WHITELIST: list[str] | None = Field(default=None)
    FASTAPI_GUARD_BLACKLIST: list[str] = Field(default_factory=list)
    FASTAPI_GUARD_BLOCKED_USER_AGENTS: list[str] = Field(default_factory=list)
    FASTAPI_GUARD_AUTO_BAN_THRESHOLD: int = Field(default=10)
    FASTAPI_GUARD_AUTO_BAN_DURATION: int = Field(default=3600)
    FASTAPI_GUARD_BLOCKED_COUNTRIES: list[str] = Field(default_factory=list)
    FASTAPI_GUARD_WHITELIST_COUNTRIES: list[str] = Field(default_factory=list)
    FASTAPI_GUARD_BLOCK_CLOUD_PROVIDERS: list[str] = Field(default_factory=list)
    FASTAPI_GUARD_IPINFO_TOKEN: SecretStr | None = Field(default=None)
    FASTAPI_GUARD_LOG_FORMAT: str = Field(default="text")

    # --- JWT Authentication ---
    JWT_SECRET_KEY: SecretStr = Field(default=SecretStr("super-secret-change-this-in-production"))
    JWT_ISSUER: str = Field(default="your-app")
    # Issuer-rotation overlap: tokens carrying this previous issuer still
    # verify (never issued) until it is retired after the longest lifetime.
    JWT_PREVIOUS_ISSUER: str = Field(default="", max_length=512)
    JWT_AUDIENCE: str = Field(default="auth", min_length=1, max_length=128)
    JWT_ALGORITHM: Literal["HS256", "RS256", "PS256"] = Field(default="HS256")
    JWT_KEY_ID: str = Field(default="primary", min_length=1, max_length=128)
    JWT_PRIVATE_KEY: SecretStr | None = Field(default=None)
    JWT_PUBLIC_KEY: SecretStr | None = Field(default=None)
    # Key-rotation overlap: the previous key verifies (never signs) until it
    # is retired after the longest outstanding token lifetime has elapsed.
    JWT_PREVIOUS_KEY_ID: str | None = Field(default=None, max_length=128)
    JWT_PREVIOUS_SECRET_KEY: SecretStr | None = Field(default=None)
    JWT_PREVIOUS_PRIVATE_KEY: SecretStr | None = Field(default=None)
    JWT_PREVIOUS_PUBLIC_KEY: SecretStr | None = Field(default=None)
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=15, ge=1, le=60)
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=30, ge=1, le=90)
    REFRESH_TOKEN_ROTATION_GRACE_SECONDS: int = Field(default=10, ge=0, le=60)
    PASSWORD_RESET_EXPIRE_MINUTES: int = Field(default=30)

    @property
    def jwt_private_rsa_key(self) -> RSAKey | None:
        return self._jwt_private_rsa_key

    @property
    def jwt_public_rsa_key(self) -> RSAKey | None:
        return self._jwt_public_rsa_key

    @property
    def jwt_previous_public_rsa_key(self) -> RSAKey | None:
        return self._jwt_previous_public_rsa_key

    # --- OAuth Configuration ---
    OAUTH_STATE_SECRET: SecretStr = Field(default=SecretStr("your-oauth-state-secret"))
    GOOGLE_CLIENT_ID: str = Field(default="")
    GOOGLE_CLIENT_SECRET: SecretStr = Field(default=SecretStr(""))
    GITHUB_CLIENT_ID: str = Field(default="")
    GITHUB_CLIENT_SECRET: SecretStr = Field(default=SecretStr(""))

    # --- URLs ---
    BACKEND_URL: str = Field(default="http://localhost:5000")
    FRONTEND_URL: str = Field(default="http://localhost:3000")
    RESEND_SEND_URL: str = Field(default="https://api.resend.com/emails")

    # --- WebSocket Security ---
    WEBSOCKET_ALLOWED_ORIGINS: list[str] = Field(default_factory=list)
    WEBSOCKET_REQUIRE_ORIGIN: bool = Field(default=True)
    WEBSOCKET_IDLE_TIMEOUT_SECONDS: int = Field(default=180)
    WEBSOCKET_USER_MESSAGE_RATE: int = Field(default=60)
    WEBSOCKET_USER_MESSAGE_PERIOD_SECONDS: int = Field(default=60)
    WEBSOCKET_CONNECTION_MESSAGE_RATE: int = Field(default=20)
    WEBSOCKET_CONNECTION_MESSAGE_PERIOD_SECONDS: int = Field(default=10)
    WEBSOCKET_MAX_CONNECTIONS_PER_USER: int = Field(default=3)
    WEBSOCKET_PRESENCE_TTL_SECONDS: int = Field(default=360)
    WEBSOCKET_OUTBOUND_SESSION_CHECK_INTERVAL_SECONDS: float = Field(default=5, gt=0)
    WEBSOCKET_REVOCATION_ENABLED: bool = Field(default=True)
    WEBSOCKET_REVOCATION_BATCH_SIZE: int = Field(default=100, ge=1, le=1000)
    WEBSOCKET_REVOCATION_RECONNECT_BASE_SECONDS: float = Field(default=0.25, gt=0)
    WEBSOCKET_REVOCATION_RECONNECT_MAX_SECONDS: float = Field(default=5.0, gt=0)

    # --- Agent Saul transcript boundaries (§5.2 — hard deadline, configurable) ---
    # Whole-boundary budget (read turn context + snapshot + view + apply).
    # 750ms assumes DB co-location; raise for dev against WAN Postgres
    # (each round trip was measured at 237-681ms, so several per boundary).
    SAUL_PROJECTION_TIMEOUT_MS: float = Field(default=750)
    SAUL_MAX_MODEL_CALLS: int = Field(default=32, ge=0)
    SAUL_MAX_RETRIEVAL_CALLS: int = Field(default=30, ge=0)
    SAUL_MAX_TOOL_CALLS: int = Field(default=50, ge=0)
    SAUL_MAX_DEEP_RESEARCH_FANOUT: int = Field(default=4, ge=0)
    SAUL_MAX_TOKEN_USAGE: int = Field(default=100_000, ge=0)
    SAUL_MAX_WALL_CLOCK_SECONDS: int = Field(default=1_800, ge=1)

    # --- Agent tool workspace jail (PLAN-agent-tools.md D0) ---
    # Every path taken by the shell/filesystem tools must resolve inside one of
    # these roots; symlinks are resolved before the check. Empty means the
    # tools refuse — deny-by-default. Env form is a JSON array, e.g.
    # TOOL_WORKSPACE_ROOTS='["/srv/tool-workspace"]'.
    TOOL_WORKSPACE_ROOTS: tuple[str, ...] = Field(default_factory=tuple)

    # --- Uvicorn WebSocket Transport ---
    # Forwarded headers are trusted only from loopback by default. Production
    # proxies must set their exact peer IP/CIDR; Cloud Run uses '*' only because
    # managed ingress is the sole network path to the container.
    UVICORN_FORWARDED_ALLOW_IPS: str = Field(default="127.0.0.1,::1")
    UVICORN_WS_MAX_SIZE: int = Field(default=1_048_576)
    UVICORN_WS_MAX_QUEUE: int = Field(default=32)
    UVICORN_WS_PING_INTERVAL: float = Field(default=20.0)
    UVICORN_WS_PING_TIMEOUT: float = Field(default=20.0)

    # --- Graceful shutdown ---
    # SIGTERM/SIGINT: uvicorn keeps serving already-accepted requests, then
    # force-closes any remaining connections after this many seconds. The
    # default of None waits forever — an unfinishing SSE stream or WebSocket
    # then turns every supervisor's SIGKILL timeout into the real shutdown
    # policy and discards all lifespan cleanup. APP_SHUTDOWN_TIMEOUT bounds
    # the lifespan cleanup itself and must stay a few seconds BELOW the
    # uvicorn cap so the outer OTEL flush is not cut off by the server.
    UVICORN_GRACEFUL_SHUTDOWN_TIMEOUT: int = Field(default=30, ge=1)
    APP_SHUTDOWN_TIMEOUT: int = Field(default=25, ge=1)

    # --- Resend Email Service ---
    RESEND_API_KEY: SecretStr = Field(default=SecretStr(""))
    RESEND_FROM_EMAIL: str = Field(default="noreply@yourdomain.com")
    RESEND_VERIFICATION_TEMPLATE_ID: str = Field(default="")
    RESEND_PASSWORD_RESET_TEMPLATE_ID: str = Field(default="")

    # --- S3 / R2 Storage ---
    S3_BUCKET_NAME: str = Field(default="")
    S3_ENDPOINT_URL: str | None = Field(default=None)
    S3_ACCESS_KEY_ID: SecretStr = Field(default=SecretStr(""))
    S3_SECRET_ACCESS_KEY: SecretStr = Field(default=SecretStr(""))
    S3_REGION: str = Field(default="auto")
    S3_FORCE_PATH_STYLE: bool = Field(default=True)
    S3_PUBLIC_URL: str = Field(default="")
    S3_PRESIGNED_GET_TTL_SECONDS: int = Field(default=18_000, ge=18_000, le=604_800)

    # --- File Upload ---
    # Benchmark decision (tools/evaluation/benchmark_upload_pipeline.py): retain a 10 MiB
    # cap. The request path reads at most cap+1 bytes, while Docling can expand
    # a compact PDF substantially during OCR/table inference. Operators may
    # lower or raise this within the hard 25 MiB safety ceiling after rerunning
    # the benchmark on the production worker image.
    # Ceiling raised 2026-11-09 from 25 MiB on measured corpus data: the golden
    # corpus's largest real contract (SRC-04) is 37 MB — the live corpus is the
    # measurement the harden-2.4 limit was required to be data-informed by.
    MAX_UPLOAD_SIZE: int = Field(default=10 * 1024 * 1024, gt=0, le=64 * 1024 * 1024)
    # Phase 3 ingestion is an explicit rollout boundary. When disabled, queued
    # ingestion deliveries remain queued and Saul refuses warning-bearing
    # documents; the legacy completed-document path remains available.
    DOCUMENTS_PHASE3_INGESTION_ENABLED: bool = Field(default=False)
    DOCUMENT_EXTRACTION_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=1800.0)
    DOCUMENT_EXTRACTION_MAX_PAGES: int = Field(default=250, ge=1, le=2_000)
    # Stuck-age safety net (harden 3.11): a document sitting in a non-terminal
    # ingestion status longer than this is logged at the worker boundary, so a
    # lost terminal transition is observable even when the status/event paths
    # disagree.
    DOCUMENTS_STUCK_STATUS_HOURS: int = Field(default=2, ge=1)
    DOCUMENT_EXTRACTION_MAX_OUTPUT_BYTES: int = Field(
        default=50 * 1024 * 1024,
        gt=0,
        le=250 * 1024 * 1024,
    )
    ALLOWED_EXTENSIONS: list[str] = Field(
        default_factory=lambda: ["pdf", "txt", "docx", "xlsx", "pptx", "md", "html"],
        min_length=1,
    )

    # --- Document deletion policy (D1, harden 7.1/7.2) ---
    # Named constants from `openspec/changes/harden-agent-saul-evidence-pipeline/
    # notes/deletion-policy-draft.md`. Both windows are REQUIRES-LEGAL-CONFIRMATION
    # (L1, task 7.3): amending them is a config change plus a policy edit.
    # Both independent approvals are required before a delete can remove artifacts.
    DELETION_POLICY_APPROVED: bool = Field(default=False)
    DELETION_LEGAL_SECURITY_APPROVED: bool = Field(default=False)
    DELETION_SOFT_WINDOW_DAYS: int = Field(default=30, ge=1)
    AUDIT_TOMBSTONE_RETENTION_DAYS: int = Field(default=90, ge=1)

    # --- Razorpay Billing ---
    RAZORPAY_KEY_ID: str = Field(default="")
    RAZORPAY_KEY_SECRET: SecretStr = Field(default=SecretStr(""))
    RAZORPAY_WEBHOOK_SECRET: SecretStr = Field(default=SecretStr(""))
    RAZORPAY_API_BASE_URL: str = Field(default="https://api.razorpay.com")
    RAZORPAY_REQUEST_TIMEOUT_SECONDS: float = Field(default=15.0)
    # GST configuration
    BILLING_SELLER_GSTIN: str = Field(default="")
    BILLING_SELLER_STATE_CODE: str = Field(default="27")
    BILLING_SELLER_NAME: str = Field(default="")
    BILLING_SELLER_ADDRESS_LINE1: str = Field(default="")
    BILLING_SELLER_ADDRESS_LINE2: str = Field(default="")
    BILLING_SELLER_CITY: str = Field(default="")
    BILLING_SELLER_STATE: str = Field(default="")
    BILLING_SELLER_PINCODE: str = Field(default="")
    BILLING_SELLER_EMAIL: str = Field(default="")
    BILLING_SELLER_PHONE: str = Field(default="")
    BILLING_PLACE_OF_SUPPLY: str = Field(default="27")
    BILLING_DEFAULT_TAX_RATE: Decimal = Field(default=Decimal("0.18"))
    BILLING_INVOICE_PREFIX: str = Field(default="INV")
    BILLING_RECEIPT_PREFIX: str = Field(default="REC")
    BILLING_DUNNING_RETRY_DAYS: list[int] = Field(default_factory=lambda: [1, 3, 7, 14])
    BILLING_MAX_RETRIES: int = Field(default=4)
    BILLING_RECONCILIATION_LOOKBACK_DAYS: int = Field(default=7)

    # --- OpenTelemetry ---
    OTEL_EXPORTER_OTLP_ENDPOINT: str = Field(default="http://localhost:4317")
    OTEL_SERVICE_NAME: str = Field(default="langchain-fastapi")
    OTEL_TRACES_EXPORTER: str = Field(default="otlp")
    OTEL_METRICS_EXPORTER: str = Field(default="otlp")
    OTEL_LOGS_EXPORTER: str = Field(default="otlp")
    OTEL_ENABLED: bool = Field(default=False)
    OTEL_SAMPLE_RATE: float = Field(default=1.0, ge=0.0, le=1.0)

    def _validate_jwt_previous_keys(self) -> None:
        """Fail fast on a misconfigured key-rotation overlap (verify-only key).

        Blank env values (``JWT_PREVIOUS_*=`` in templates) count as unset.
        """

        def _present(value: SecretStr | None) -> bool:
            return value is not None and bool(value.get_secret_value().strip())

        previous_issuer = self.JWT_PREVIOUS_ISSUER.strip()
        if previous_issuer and previous_issuer == self.JWT_ISSUER.strip():
            message = "JWT_PREVIOUS_ISSUER must differ from JWT_ISSUER"
            raise RuntimeError(message)

        has_secret = _present(self.JWT_PREVIOUS_SECRET_KEY)
        has_private = _present(self.JWT_PREVIOUS_PRIVATE_KEY)
        has_public = _present(self.JWT_PREVIOUS_PUBLIC_KEY)
        if not (has_secret or has_private or has_public):
            return
        previous_kid = (self.JWT_PREVIOUS_KEY_ID or "").strip()
        if not previous_kid:
            message = "JWT_PREVIOUS_KEY_ID is required when previous key material is configured"
            raise RuntimeError(message)
        if previous_kid == self.JWT_KEY_ID:
            message = "JWT_PREVIOUS_KEY_ID must differ from JWT_KEY_ID"
            raise RuntimeError(message)
        if self.JWT_ALGORITHM == "HS256":
            if has_private or has_public:
                message = "Previous RSA keys require JWT_ALGORITHM=RS256 or PS256"
                raise RuntimeError(message)
            previous_secret = self.JWT_PREVIOUS_SECRET_KEY
            if previous_secret is None or (
                len(previous_secret.get_secret_value().encode("utf-8")) < _JWT_SECRET_MIN_BYTES
            ):
                message = "JWT_PREVIOUS_SECRET_KEY must be at least 32 bytes"
                raise RuntimeError(message)
            if (
                previous_secret.get_secret_value().strip()
                in PRODUCTION_SECRET_FIELDS["JWT_SECRET_KEY"]
            ):
                message = "JWT_PREVIOUS_SECRET_KEY must not be a known default secret"
                raise RuntimeError(message)
            if previous_secret.get_secret_value() == self.JWT_SECRET_KEY.get_secret_value():
                message = "JWT_PREVIOUS_SECRET_KEY must differ from JWT_SECRET_KEY"
                raise RuntimeError(message)
            return
        if has_secret:
            message = "JWT_PREVIOUS_SECRET_KEY requires JWT_ALGORITHM=HS256"
            raise RuntimeError(message)
        previous_private = self.JWT_PREVIOUS_PRIVATE_KEY
        previous_public = self.JWT_PREVIOUS_PUBLIC_KEY
        if previous_private is None or previous_public is None or not has_private or not has_public:
            message = (
                "Previous RSA key rotation requires both "
                "JWT_PREVIOUS_PRIVATE_KEY and JWT_PREVIOUS_PUBLIC_KEY"
            )
            raise RuntimeError(message)
        previous_private_key, previous_public_key = _load_jwt_rsa_key_pair(
            previous_private.get_secret_value(),
            previous_public.get_secret_value(),
        )
        current_public = self.jwt_public_rsa_key
        if (
            current_public is not None
            and previous_public_key.public_key is not None
            and previous_public_key.public_key.public_numbers()
            == current_public.public_key.public_numbers()
        ):
            message = "Previous RSA key must differ from the current RSA key"
            raise RuntimeError(message)
        self._jwt_previous_private_rsa_key = previous_private_key
        self._jwt_previous_public_rsa_key = previous_public_key

    @override
    def model_post_init(self, __context: object) -> None:
        bad_fields: list[str] = []
        active_provider = self.AI_MODEL_PROVIDER.lower()
        provider_for_secret = {
            "OPENAI_API_KEY": "openai",
            "ANTHROPIC_API_KEY": "anthropic",
        }
        for field_name, bad_defaults in PRODUCTION_SECRET_FIELDS.items():
            raw = getattr(self, field_name, None)
            if raw is None:
                continue
            value = raw.get_secret_value() if isinstance(raw, SecretStr) else str(raw)
            normalized_value = value.strip()
            if value in bad_defaults or (
                field_name == "JWT_SECRET_KEY"
                and (
                    normalized_value in bad_defaults
                    or len(normalized_value.encode("utf-8")) < _JWT_SECRET_MIN_BYTES
                )
            ):
                bad_fields.append(field_name)
        for field_name, provider in provider_for_secret.items():
            if active_provider != provider:
                continue
            value = getattr(self, field_name).get_secret_value()
            if not value.strip():
                bad_fields.append(field_name)

        if not self.JWT_ISSUER.strip() or self.JWT_ISSUER.strip().lower() == "your-app":
            bad_fields.append("JWT_ISSUER")
        if not self.JWT_AUDIENCE.strip():
            bad_fields.append("JWT_AUDIENCE")

        if self.JWT_ALGORITHM in {"RS256", "PS256"}:
            missing_key_fields = [
                field_name
                for field_name, value in (
                    ("JWT_PRIVATE_KEY", self.JWT_PRIVATE_KEY),
                    ("JWT_PUBLIC_KEY", self.JWT_PUBLIC_KEY),
                )
                if value is None or not value.get_secret_value().strip()
            ]
            if missing_key_fields:
                missing = ", ".join(missing_key_fields)
                message = f"{self.JWT_ALGORITHM} requires configured RSA key material: {missing}"
                raise RuntimeError(message)

            private_material = self.JWT_PRIVATE_KEY
            public_material = self.JWT_PUBLIC_KEY
            if private_material is None or public_material is None:
                message = f"{self.JWT_ALGORITHM} requires configured RSA key material"
                raise RuntimeError(message)
            private_key, public_key = _load_jwt_rsa_key_pair(
                private_material.get_secret_value(),
                public_material.get_secret_value(),
            )
            self._jwt_private_rsa_key = private_key
            self._jwt_public_rsa_key = public_key

        self._validate_jwt_previous_keys()

        if self.ENVIRONMENT == "production" and bad_fields:
            error_lines = "\n".join(f"  - {f}" for f in bad_fields)
            msg = (
                "Settings validation failed for production environment.\n"
                "The following secret fields have default/insecure values:\n"
                f"{error_lines}\n"
                "Set these environment variables before starting the application."
            )
            raise ValueError(msg)

        if (
            self.ENVIRONMENT == "production"
            and self.CORS_ALLOW_CREDENTIALS
            and "*" in self.CORS_ORIGINS
        ):
            msg = (
                "CORS_ORIGINS must list explicit trusted origins when "
                "CORS_ALLOW_CREDENTIALS is enabled in production."
            )
            raise ValueError(msg)

        if self.ENVIRONMENT != "production" and bad_fields:
            from app.platform.observability.logging import (  # noqa: PLC0415 — observability imports get_settings, which is defined after the Settings class
                logger,
            )

            logger.bind(environment=self.ENVIRONMENT, fields=", ".join(bad_fields)).warning(
                "Secret fields have default values"
            )


@cache
def get_settings() -> Settings:
    """Returns a cached instance of the application settings."""
    return Settings()
