from __future__ import annotations

import json
from uuid import NAMESPACE_URL, uuid5

import pytest
from tools.operations.live_measurement import testing_user
from tools.operations.live_measurement.agui_browser_fixtures import (
    _build_manifest,
    _new_namespace,
    _write_manifest,
)
from tools.operations.live_measurement.agui_browser_server import (
    _BrowserAcceptanceBridge,
    _build_acceptance_graph,
    _guard,
)


def test_browser_server_guard_requires_development_or_test_and_acknowledgment() -> None:
    with pytest.raises(SystemExit, match="ENVIRONMENT"):
        _guard("production", True)
    with pytest.raises(SystemExit, match="explicitly"):
        _guard("development", False)
    _guard("test", True)


def test_acceptance_graph_compiles_without_external_provider_or_database() -> None:
    graph = _build_acceptance_graph(checkpointer=None, redis=None)

    assert {"gateway", "risk_analysis", "human_review", "finalization"}.issubset(
        graph.get_graph().nodes
    )


async def test_session_bridge_sets_only_a_secure_http_only_cookie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def test_session() -> dict[str, str]:
        return {"access_token": "test-only-sentinel"}

    monkeypatch.setattr(testing_user, "ensure_test_session", test_session)
    messages: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        messages.append(message)

    await _BrowserAcceptanceBridge._set_browser_session(send)

    headers = dict(messages[0]["headers"])
    cookie = headers[b"set-cookie"]
    assert b"HttpOnly" in cookie
    assert b"Secure" in cookie
    assert b"SameSite=Lax" in cookie
    assert messages[1]["body"] == b""
    assert all(
        b"test-only-sentinel" not in value
        for value in messages[1].values()
        if isinstance(value, bytes)
    )


async def test_run_bridge_tracks_exact_thread_and_message_before_forwarding(tmp_path) -> None:
    principals = {
        name: {"user_id": f"registered-{name}", "tenant_id": f"personal:{name}"}
        for name in ("root", "viewer", "cross_tenant")
    }
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        _build_manifest(_new_namespace(day="20261129", entropy="aabbccddeeff0011"), principals),
    )
    thread_id = str(uuid5(NAMESPACE_URL, "agui-acceptance/http-thread"))
    run_id = str(uuid5(NAMESPACE_URL, "agui-acceptance/http-run"))
    body = json.dumps({"threadId": thread_id, "runId": run_id}).encode()
    request_messages = iter([{"type": "http.request", "body": body, "more_body": False}])
    forwarded: list[bytes] = []
    responses: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return next(request_messages)

    async def send(message: dict[str, object]) -> None:
        responses.append(message)

    async def application(_scope: dict[str, object], next_receive, next_send) -> None:
        forwarded.append((await next_receive())["body"])
        await next_send({"type": "http.response.start", "status": 200, "headers": []})
        await next_send({"type": "http.response.body", "body": b""})

    bridge = _BrowserAcceptanceBridge(application, manifest_path)
    await bridge(
        {"type": "http", "method": "POST", "path": "/api/v2/agent-saul/agui/runs"},
        receive,
        send,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert thread_id in manifest["run_threads"].values()
    assert run_id in manifest["run_message_ids"].values()
    assert forwarded == [body]
    assert responses[0]["status"] == 200
