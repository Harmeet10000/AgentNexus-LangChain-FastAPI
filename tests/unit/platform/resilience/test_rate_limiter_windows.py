"""Rate-limit windows expire instead of extending forever."""

from __future__ import annotations

from fakeredis.aioredis import FakeRedis

from app.platform.resilience.rate_limit import RateLimiter, RateLimitScope


async def test_window_expiry_is_set_once_not_extended_per_request() -> None:
    redis = FakeRedis(decode_responses=True)
    limiter = RateLimiter(redis_client=redis)
    allowed, _ = await limiter.acquire("steady-client", RateLimitScope.CRAWL)
    assert allowed is True
    await redis.expire("rate:crawl:steady-client:min", 5)
    await redis.expire("rate:crawl:steady-client:hour", 10)
    for _ in range(5):
        await limiter.acquire("steady-client", RateLimitScope.CRAWL)
    assert 0 < await redis.ttl("rate:crawl:steady-client:min") <= 5
    assert 0 < await redis.ttl("rate:crawl:steady-client:hour") <= 10


async def test_exceeded_limit_names_the_right_window_and_delay() -> None:
    redis = FakeRedis(decode_responses=True)
    limiter = RateLimiter(redis_client=redis)

    info: dict[str, object] = {}
    for _ in range(200):
        allowed, info = await limiter.acquire("bursty-client", RateLimitScope.CRAWL)
        if not allowed:
            break
    assert allowed is False
    assert info["window"] == "minute"
    assert 0 <= int(info["retry_after"]) <= 60


async def test_acquire_repairs_existing_counters_without_expiry() -> None:
    redis = FakeRedis(decode_responses=True)
    limiter = RateLimiter(redis_client=redis)
    await redis.set("rate:crawl:orphan:min", 1)
    await redis.set("rate:crawl:orphan:hour", 1)
    await limiter.acquire("orphan", RateLimitScope.CRAWL)
    assert 0 < await redis.ttl("rate:crawl:orphan:min") <= 60
    assert 0 < await redis.ttl("rate:crawl:orphan:hour") <= 3600
