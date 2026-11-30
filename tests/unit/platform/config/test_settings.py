import pytest
from dotenv import dotenv_values

from app.platform.config.settings import Settings


class TestSettingsProductionValidation:
    def test_every_settings_field_is_declared_in_development_env(self) -> None:
        env_keys = set(dotenv_values(".env.development"))
        missing = set(Settings.model_fields) - env_keys
        assert not missing, f"Missing .env.development entries: {sorted(missing)}"

    def test_raises_value_error_with_bad_secrets(self) -> None:
        with pytest.raises(ValueError, match="production environment"):
            Settings(ENVIRONMENT="production")

    def test_succeeds_with_proper_secrets(self) -> None:
        settings = Settings(
            ENVIRONMENT="production",
            JWT_SECRET_KEY="a-very-strong-random-secret-32chars!!",
            NEO4J_PASSWORD="real-password-123",
            GEMINI_API_KEY="valid-key",
            RESEND_API_KEY="valid-key",
            OAUTH_STATE_SECRET="valid-secret",
            S3_ACCESS_KEY_ID="valid-id",
            S3_SECRET_ACCESS_KEY="valid-key",
            TAVILY_API_KEY="valid-key",
            RERANKER_API_KEY="valid-key",
            PINECONE_API_KEY="valid-key",
            RABBITMQ_DEFAULT_USER="valid-rabbit-user",
            RABBITMQ_DEFAULT_PASS="valid-rabbit-password",
            POSTGRES_PASSWORD="valid-postgres-password",
        )
        assert settings.ENVIRONMENT == "production"

    def test_succeeds_in_development_with_bad_secrets(self) -> None:
        settings = Settings(ENVIRONMENT="development")
        assert settings.ENVIRONMENT == "development"

    def test_langextract_uses_the_validated_production_model(self) -> None:
        settings = Settings(ENVIRONMENT="development")
        assert settings.LANGEXTRACT_MODEL == "gemini-3.5-flash-lite"

    def test_langextract_rejects_unsupported_model_override(self) -> None:
        with pytest.raises(ValueError, match="LANGEXTRACT_MODEL"):
            Settings(
                ENVIRONMENT="development",
                LANGEXTRACT_MODEL="gemini-2.5-flash",
            )

    def test_cognee_settings_use_validated_values(self) -> None:
        settings = Settings(
            ENVIRONMENT="development",
            POSTGRES_PORT=5432,
            COGNEE_DB_SCHEMA="cognee_memory",
            COGNEE_VECTOR_PROVIDER="pgvector",
        )
        assert settings.POSTGRES_PORT == 5432
        assert settings.COGNEE_DB_SCHEMA == "cognee_memory"
        assert settings.COGNEE_VECTOR_PROVIDER == "pgvector"

    def test_cognee_settings_reject_invalid_values(self) -> None:
        with pytest.raises(ValueError):
            Settings(
                ENVIRONMENT="development",
                POSTGRES_PORT=70000,
            )
        with pytest.raises(ValueError):
            Settings(
                ENVIRONMENT="development",
                COGNEE_DB_SCHEMA="invalid-schema-name",
            )
        with pytest.raises(ValueError):
            Settings(
                ENVIRONMENT="development",
                COGNEE_VECTOR_PROVIDER="unsupported",
            )

    def test_error_lists_all_bad_field_names(self) -> None:
        with pytest.raises(
            ValueError, match="The following secret fields have default/insecure values"
        ):
            Settings(ENVIRONMENT="production")

    def test_error_does_not_expose_secret_values(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            Settings(ENVIRONMENT="production")
        message = str(exc_info.value)
        assert "super-secret-change-this-in-production" not in message
        assert "password" not in message.rsplit("\n", maxsplit=1)[-1]

    def test_rejects_wildcard_cors_with_credentials_in_production(self) -> None:
        with pytest.raises(ValueError, match="explicit trusted origins"):
            Settings(
                ENVIRONMENT="production",
                CORS_ORIGINS=["*"],
                JWT_SECRET_KEY="a-very-strong-random-secret-32chars!!",
                NEO4J_PASSWORD="real-password-123",
                GEMINI_API_KEY="valid-key",
                RESEND_API_KEY="valid-key",
                OAUTH_STATE_SECRET="valid-secret",
                S3_ACCESS_KEY_ID="valid-id",
                S3_SECRET_ACCESS_KEY="valid-key",
                TAVILY_API_KEY="valid-key",
                RERANKER_API_KEY="valid-key",
                PINECONE_API_KEY="valid-key",
                RABBITMQ_DEFAULT_USER="valid-rabbit-user",
                RABBITMQ_DEFAULT_PASS="valid-rabbit-password",
                POSTGRES_PASSWORD="valid-postgres-password",
            )
