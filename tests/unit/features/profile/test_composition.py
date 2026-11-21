"""Profile composition fail-closed behavior."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from app.features.profile.module import build_profile_application
from app.utils import ServiceUnavailableException

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.unit


async def test_change_password_composition_fails_closed_when_redis_is_absent() -> None:
    request: Any = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(db=object(), redis=None, auth=None, object_store=None)
        )
    )

    with pytest.raises(ServiceUnavailableException) as exc_info:
        await build_profile_application(request)

    assert exc_info.value.status_code == 503
    assert exc_info.value.error_code == "SERVICE_UNAVAILABLE"
    assert exc_info.value.detail["message"] == "Session store is unavailable"
