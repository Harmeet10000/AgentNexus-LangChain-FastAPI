"""Redis-backed outbound adapters for search."""

from app.features.search.adapters.outbound.redis.cache import RedisSearchCache

__all__ = ["RedisSearchCache"]
