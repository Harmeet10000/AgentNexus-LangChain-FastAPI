from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from tools.operations.live_measurement import testing_user

if TYPE_CHECKING:
    from pathlib import Path


def _write_registry(path: Path) -> None:
    expiry = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    path.write_text(
        json.dumps(
            {
                "password": "synthetic-only",
                "session_expires_at": expiry,
                "cookies": {"session": "default-session"},
                "personas": {
                    "viewer": {
                        "session_expires_at": expiry,
                        "cookies": {"session": "viewer-session"},
                    },
                    "cross_tenant": {
                        "session_expires_at": expiry,
                        "cookies": {"session": "cross-tenant-session"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_ensure_test_session_selects_named_persona_without_relogin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials_path = tmp_path / "credentials.json"
    _write_registry(credentials_path)
    monkeypatch.setattr(testing_user, "CREDENTIALS_PATH", credentials_path)

    assert await testing_user.ensure_test_session("viewer") == {"session": "viewer-session"}
    assert await testing_user.ensure_test_session("cross_tenant") == {
        "session": "cross-tenant-session"
    }
    assert testing_user.PERSONA_ROLE["viewer"].value == "user"
    assert testing_user.PERSONA_ROLE["cross_tenant"].value == "user"


@pytest.mark.asyncio
async def test_ensure_test_session_rejects_unprovisioned_persona(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials_path = tmp_path / "credentials.json"
    _write_registry(credentials_path)
    monkeypatch.setattr(testing_user, "CREDENTIALS_PATH", credentials_path)

    with pytest.raises(TypeError, match="unknown or unprovisioned"):
        await testing_user.ensure_test_session("billing_customer")
