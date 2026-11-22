"""Identity seam for authenticated rate-limit keys."""

from typing import Protocol


class RateLimitIdentityResolver(Protocol):
    """Resolve a presented raw token to a namespaced limiter identifier."""

    def __call__(self, raw_token: str) -> str | None: ...


__all__ = ["RateLimitIdentityResolver"]
