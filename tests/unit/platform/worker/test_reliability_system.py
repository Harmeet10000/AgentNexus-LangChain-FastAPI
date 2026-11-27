import asyncio
import json
import time
from unittest.mock import MagicMock

import pytest
from fakeredis.aioredis import FakeRedis

from app.platform.worker.execution.reliability import (
    CircuitBreakerOpenError,
    IdempotencyLockError,
    RateLimiter,
    ReliabilitySystem,
    build_circuit_breaker_key,
    build_idempotency_key,
    idempotency_manager,
    run_redis_call,
)


def _make_settings(**overrides):
    defaults = {
        "CELERY_CIRCUIT_BREAKER_FAILURE_THRESHOLD": 5,
        "CELERY_CIRCUIT_BREAKER_RECOVERY_TIMEOUT": 60,
        "CELERY_IDEMPOTENCY_TTL_SECONDS": 86400,
        "FASTAPI_GUARD_TRUSTED_PROXIES": [],
        "FASTAPI_GUARD_TRUSTED_PROXY_DEPTH": 1,
    }
    defaults.update(overrides)
    settings = MagicMock()
    for k, v in defaults.items():
        setattr(settings, k, v)
    return settings


def _seed_breaker_state(fake: FakeRedis, name: str, state: dict) -> None:
    run_redis_call(fake.set(build_circuit_breaker_key(name), json.dumps(state)))


def _breaker_state(fake: FakeRedis, name: str) -> dict | None:
    raw = run_redis_call(fake.get(build_circuit_breaker_key(name)))
    return json.loads(raw) if raw else None


class TestReliabilitySystemConfig:
    def test_config_loads_defaults_from_settings(self):
        fake = FakeRedis()
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            settings=_make_settings(),
        )
        # Default threshold (5) observed through outcomes: four failures keep
        # the circuit closed, the fifth opens it.
        for _ in range(4):
            system.record_failure()
        system.check_circuit_breaker()
        system.record_failure()
        with pytest.raises(CircuitBreakerOpenError):
            system.check_circuit_breaker()
        state = _breaker_state(fake, "test")
        assert state["state"] == "open"
        assert state["failures"] == 5
        # Default recovery timeout (60s) observed through re-check outcomes:
        # inside the window the circuit rejects, past it half-open allows.
        _seed_breaker_state(
            fake,
            "test",
            {"state": "open", "failures": 5, "opened_at": time.time() - 59},
        )
        with pytest.raises(CircuitBreakerOpenError):
            system.check_circuit_breaker()
        _seed_breaker_state(
            fake,
            "test",
            {"state": "open", "failures": 5, "opened_at": time.time() - 61},
        )
        system.check_circuit_breaker()
        assert _breaker_state(fake, "test")["state"] == "half_open"
        # Default idempotency TTL observed through the public property.
        assert system.default_idempotency_ttl == 86400

    def test_config_override_per_instance(self):
        fake = FakeRedis()
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            failure_threshold=3,
            recovery_timeout_seconds=30,
            idempotency_ttl_seconds=100,
            settings=_make_settings(),
        )
        # Override threshold (3): two failures keep the circuit closed, the
        # third opens it.
        for _ in range(2):
            system.record_failure()
        system.check_circuit_breaker()
        system.record_failure()
        with pytest.raises(CircuitBreakerOpenError):
            system.check_circuit_breaker()
        state = _breaker_state(fake, "test")
        assert state["state"] == "open"
        assert state["failures"] == 3
        # Override recovery timeout (30s): aged-past opened_at half-opens.
        _seed_breaker_state(
            fake,
            "test",
            {"state": "open", "failures": 3, "opened_at": time.time() - 31},
        )
        system.check_circuit_breaker()
        assert _breaker_state(fake, "test")["state"] == "half_open"
        assert system.default_idempotency_ttl == 100

    def test_config_validation_rejects_failure_threshold_lt_1(self):
        fake = FakeRedis()
        with pytest.raises(ValueError, match="failure_threshold must be >= 1"):
            ReliabilitySystem(
                fake,
                circuit_breaker_name="test",
                failure_threshold=0,
                settings=_make_settings(),
            )

    def test_config_validation_rejects_recovery_timeout_lt_1(self):
        fake = FakeRedis()
        with pytest.raises(ValueError, match="recovery_timeout_seconds must be >= 1"):
            ReliabilitySystem(
                fake,
                circuit_breaker_name="test",
                recovery_timeout_seconds=0,
                settings=_make_settings(),
            )

    def test_config_validation_rejects_idempotency_ttl_lt_1(self):
        fake = FakeRedis()
        with pytest.raises(ValueError, match="idempotency_ttl_seconds must be >= 1"):
            ReliabilitySystem(
                fake,
                circuit_breaker_name="test",
                idempotency_ttl_seconds=0,
                settings=_make_settings(),
            )


class TestReliabilitySystemCircuitBreaker:
    def test_check_circuit_breaker_allows_when_closed(self):
        fake = FakeRedis()
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            settings=_make_settings(),
        )
        system.check_circuit_breaker()

    def test_check_circuit_breaker_raises_when_open(self):
        fake = FakeRedis()
        _seed_breaker_state(
            fake,
            "my-service",
            {"state": "open", "failures": 5, "opened_at": time.time()},
        )
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="my-service",
            settings=_make_settings(),
        )
        with pytest.raises(CircuitBreakerOpenError, match="my-service"):
            system.check_circuit_breaker()

    def test_record_success_deletes_redis_key(self):
        fake = FakeRedis()
        _seed_breaker_state(
            fake,
            "test",
            {"state": "open", "failures": 2, "opened_at": time.time()},
        )
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            settings=_make_settings(),
        )
        system.record_success()
        assert run_redis_call(fake.exists(build_circuit_breaker_key("test"))) == 0

    def test_record_failure_writes_to_redis(self):
        fake = FakeRedis()
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            settings=_make_settings(),
        )
        system.record_failure()
        state = _breaker_state(fake, "test")
        assert state["state"] == "closed"
        assert state["failures"] == 1
        assert state["opened_at"] is None


class TestReliabilitySystemIdempotency:
    def test_get_idempotency_status_returns_none_when_no_record(self):
        fake = FakeRedis()
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            settings=_make_settings(),
        )
        result = system.get_idempotency_status("key-1")
        assert result is None

    def test_get_idempotency_status_returns_status_when_record_exists(self):
        fake = FakeRedis()
        record = {
            "status": "completed",
            "task_id": "t-1",
            "updated_at": "2026-01-01T00:00:00",
            "metadata": {},
        }
        run_redis_call(fake.set(build_idempotency_key("key-1"), json.dumps(record)))
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            settings=_make_settings(),
        )
        result = system.get_idempotency_status("key-1")
        assert result == "completed"

    def test_default_idempotency_ttl_property(self):
        fake = FakeRedis()
        system = ReliabilitySystem(
            fake,
            circuit_breaker_name="test",
            idempotency_ttl_seconds=123,
            settings=_make_settings(),
        )
        assert system.default_idempotency_ttl == 123


class TestIdempotencyManager:
    def test_normal_flow_marks_completed(self):
        async def _scenario():
            fake = FakeRedis()
            async with idempotency_manager(fake, "op-1"):
                pass
            record = json.loads(await fake.get(build_idempotency_key("op-1")))
            assert record["status"] == "completed"
            await fake.aclose()

        asyncio.run(_scenario())

    def test_lock_already_held_raises(self):
        async def _scenario():
            fake = FakeRedis()
            # Another worker holds the processing lock.
            acquired = await fake.set(build_idempotency_key("op-1"), "held", nx=True)
            assert acquired
            with pytest.raises(IdempotencyLockError, match="op-1"):
                async with idempotency_manager(fake, "op-1"):
                    pass
            await fake.aclose()

        asyncio.run(_scenario())

    def test_retryable_exception_releases_lock(self):
        msg = "transient"

        async def _scenario():
            fake = FakeRedis()
            with pytest.raises(ValueError, match=msg):
                async with idempotency_manager(fake, "op-1", retryable_exceptions=(ValueError,)):
                    raise ValueError(msg)
            # The processing lock was released so a retry can acquire it.
            assert await fake.get(build_idempotency_key("op-1")) is None
            await fake.aclose()

        asyncio.run(_scenario())

    def test_non_retryable_exception_marks_failed(self):
        msg = "permanent"

        async def _scenario():
            fake = FakeRedis()
            with pytest.raises(TypeError, match=msg):
                async with idempotency_manager(fake, "op-1", retryable_exceptions=(ValueError,)):
                    raise TypeError(msg)
            record = json.loads(await fake.get(build_idempotency_key("op-1")))
            assert record["status"] == "failed_permanent"
            await fake.aclose()

        asyncio.run(_scenario())


class TestRateLimiterConfig:
    def test_constructor_requires_explicit_settings_dependency(self):
        fake = FakeRedis()
        with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'settings'"):
            RateLimiter(fake, scope="x", rate=1, period_seconds=60)

    def test_build_key_format(self):
        fake = FakeRedis()
        limiter = RateLimiter(
            fake,
            scope="upload",
            rate=10,
            period_seconds=60,
            burst=15,
            settings=_make_settings(),
        )
        key = limiter._build_key()
        assert key == "celery:ratelimit:upload:rate=10:period=60:burst=15"

    def test_parse_key_round_trip(self):
        fake = FakeRedis()
        limiter = RateLimiter(
            fake,
            scope="upload",
            rate=10,
            period_seconds=60,
            burst=15,
            settings=_make_settings(),
        )
        key = limiter._build_key()
        parsed = RateLimiter._parse_key(key)
        assert parsed == {"scope": "upload", "rate": 10, "period": 60, "burst": 15}

    def test_config_validation_rejects_rate_lt_1(self):
        fake = FakeRedis()
        with pytest.raises(ValueError, match="rate must be >= 1"):
            RateLimiter(fake, scope="x", rate=0, period_seconds=60, settings=_make_settings())

    def test_config_validation_rejects_period_lt_1(self):
        fake = FakeRedis()
        with pytest.raises(ValueError, match="period_seconds must be >= 1"):
            RateLimiter(fake, scope="x", rate=1, period_seconds=0, settings=_make_settings())

    def test_config_validation_rejects_burst_lt_rate(self):
        fake = FakeRedis()
        with pytest.raises(ValueError, match="burst must be >= rate"):
            RateLimiter(
                fake,
                scope="x",
                rate=10,
                period_seconds=60,
                burst=5,
                settings=_make_settings(),
            )


class TestRateLimiterExtractClientIp:
    def test_no_proxy_returns_direct_ip(self):
        fake = FakeRedis()
        limiter = RateLimiter(
            fake,
            scope="x",
            rate=1,
            period_seconds=60,
            settings=_make_settings(),
        )
        assert limiter.extract_client_ip(None, "1.2.3.4") == "1.2.3.4"

    def test_chain_long_enough_uses_depth(self):
        fake = FakeRedis()
        limiter = RateLimiter(
            fake,
            scope="x",
            rate=1,
            period_seconds=60,
            settings=_make_settings(
                FASTAPI_GUARD_TRUSTED_PROXIES=["10.0.0.1"],
                FASTAPI_GUARD_TRUSTED_PROXY_DEPTH=2,
            ),
        )
        forwarded = "10.0.0.1, 172.16.0.1, 1.2.3.4"
        result = limiter.extract_client_ip(forwarded, "127.0.0.1")
        assert result == "172.16.0.1"

    def test_chain_short_returns_first_ip(self):
        fake = FakeRedis()
        limiter = RateLimiter(
            fake,
            scope="x",
            rate=1,
            period_seconds=60,
            settings=_make_settings(
                FASTAPI_GUARD_TRUSTED_PROXIES=["10.0.0.1"],
                FASTAPI_GUARD_TRUSTED_PROXY_DEPTH=3,
            ),
        )
        forwarded = "10.0.0.1, 172.16.0.1"
        result = limiter.extract_client_ip(forwarded, "127.0.0.1")
        assert result == "10.0.0.1"


class TestRateLimiterCheckAndIncrement:
    def test_allowed_when_under_limit(self):
        async def _scenario():
            fake = FakeRedis()
            limiter = RateLimiter(
                fake,
                scope="test",
                rate=5,
                period_seconds=60,
                settings=_make_settings(),
            )
            result = await limiter.check_and_increment(direct_ip="1.2.3.4")
            assert result.allowed is True
            assert result.remaining == 4
            assert result.scope == "test:ip=1.2.3.4"
            await fake.aclose()

        asyncio.run(_scenario())

    def test_rejected_when_at_burst_limit(self):
        async def _scenario():
            fake = FakeRedis()
            limiter = RateLimiter(
                fake,
                scope="test",
                rate=2,
                period_seconds=60,
                burst=2,
                settings=_make_settings(),
            )
            await limiter.check_and_increment(direct_ip="1.2.3.4")
            await limiter.check_and_increment(direct_ip="1.2.3.4")
            result = await limiter.check_and_increment(direct_ip="1.2.3.4")
            assert result.allowed is False
            assert result.remaining == 0
            await fake.aclose()

        asyncio.run(_scenario())
