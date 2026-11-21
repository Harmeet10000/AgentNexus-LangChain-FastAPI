from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

from app.kernel.clock import FixedClock, SystemClock, utc_now
from app.kernel.ids import SystemIdGenerator, new_uuid

if TYPE_CHECKING:
    from app.kernel.clock import Clock
    from app.kernel.ids import IdGenerator


def test_clock_adapters_satisfy_the_domain_port() -> None:
    fixed_value = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
    fixed: Clock = FixedClock(fixed_value)
    system: Clock = SystemClock()

    assert fixed.now() == fixed_value
    assert system.now().tzinfo is UTC
    assert utc_now().tzinfo is UTC


def test_id_adapter_satisfies_the_domain_port() -> None:
    generator: IdGenerator = SystemIdGenerator()

    assert isinstance(generator.new(), UUID)
    assert isinstance(new_uuid(), UUID)
