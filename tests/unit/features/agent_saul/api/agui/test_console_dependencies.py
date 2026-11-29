from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace

import pytest
from fastapi import Request

from app.features.agent_saul.adapters.inbound.agui import dependencies
from app.utils import ForbiddenException

type ConsoleReadGuard = Callable[[Request], Awaitable[None]]


def _request(*headers: tuple[str, str], method: str = "GET") -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "https",
            "path": "/api/v2/agent-saul/agui/sessions",
            "raw_path": b"/api/v2/agent-saul/agui/sessions",
            "query_string": b"",
            "headers": [(key.lower().encode(), value.encode()) for key, value in headers]
            + [(b"host", b"console.example")],
            "client": ("127.0.0.1", 1234),
            "server": ("console.example", 443),
        }
    )


@pytest.fixture(autouse=True)
def _console_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dependencies, "get_settings", lambda: SimpleNamespace(AGENT_CONSOLE_ENABLED=True)
    )


@pytest.mark.parametrize(
    "guard",
    [dependencies.admit_console_read, dependencies.admit_console_bootstrap],
)
async def test_missing_origin_read_requires_console_header_and_same_origin_metadata(
    guard: ConsoleReadGuard,
) -> None:
    await guard(_request(("X-Agent-Console", "1"), ("Sec-Fetch-Site", "same-origin")))

    with pytest.raises(ForbiddenException):
        await guard(_request(("X-Agent-Console", "1")))
    with pytest.raises(ForbiddenException):
        await guard(_request(("Sec-Fetch-Site", "same-origin")))


@pytest.mark.parametrize(
    "guard",
    [dependencies.admit_console_read, dependencies.admit_console_bootstrap],
)
async def test_read_rejects_mismatched_origin_and_cross_site_metadata(
    guard: ConsoleReadGuard,
) -> None:
    with pytest.raises(ForbiddenException):
        await guard(
            _request(
                ("X-Agent-Console", "1"),
                ("Sec-Fetch-Site", "same-origin"),
                ("Origin", "https://attacker.example"),
            )
        )
    with pytest.raises(ForbiddenException):
        await guard(
            _request(
                ("X-Agent-Console", "1"),
                ("Sec-Fetch-Site", "cross-site"),
                ("Origin", "https://console.example"),
            )
        )


async def test_run_post_keeps_strict_origin_requirement() -> None:
    with pytest.raises(ForbiddenException):
        await dependencies.admit_console_origin(_request(("X-Agent-Console", "1"), method="POST"))

    with pytest.raises(ForbiddenException):
        await dependencies.admit_console_origin(
            _request(
                ("X-Agent-Console", "1"),
                ("Origin", "https://attacker.example"),
                method="POST",
            )
        )

    await dependencies.admit_console_origin(
        _request(
            ("X-Agent-Console", "1"),
            ("Origin", "https://console.example"),
            method="POST",
        )
    )
