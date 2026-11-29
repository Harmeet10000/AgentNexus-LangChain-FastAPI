"""Canonical clock port and process adapters."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

__all__ = [
    "Clock",
    "FixedClock",
    "SystemClock",
    "utc_now",
    "utc_timestamp",
]


class Clock(Protocol):
    """Minimum time capability required by deterministic domain logic."""

    def now(self) -> datetime: ...


class SystemClock:
    """Production clock backed by the process wall clock."""

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)


class FixedClock:
    """Clock implementation that always returns the same datetime."""

    def __init__(self, value: datetime) -> None:
        self._value = value

    def now(self) -> datetime:
        return self._value


_SYSTEM_CLOCK = SystemClock()


def utc_now() -> datetime:
    """Return the current UTC time through the production clock adapter."""
    return _SYSTEM_CLOCK.now()


def utc_timestamp() -> float:
    """Return the current Unix timestamp in UTC."""
    return utc_now().timestamp()
