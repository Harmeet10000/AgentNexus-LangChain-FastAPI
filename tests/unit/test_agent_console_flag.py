"""The shared console flag gates each Agent console HTTP surface."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.agent_saul.adapters.inbound.agui import dependencies as agui_dependencies
from app.features.agent_saul.adapters.inbound.agui import router as agui_router
from app.features.agent_saul.adapters.inbound.http import router as agent_router
from app.platform.http.middleware.global_exception_handler import register_exception_handlers


def test_flag_off_hides_run_session_list_and_json_transcript(monkeypatch) -> None:
    monkeypatch.setattr(
        agui_dependencies,
        "get_settings",
        lambda: SimpleNamespace(AGENT_CONSOLE_ENABLED=False),
    )
    app = FastAPI()
    app.include_router(agent_router.router, prefix="/api/v2")
    app.include_router(agui_router.router, prefix="/api/v2")
    register_exception_handlers(app)

    with TestClient(app) as client:
        run = client.post(
            "/api/v2/agent-saul/agui/runs",
            json={
                "threadId": "3145b524-742b-466b-a27e-1d1906198339",
                "state": {"allowedDocIds": ["doc-1"]},
                "messages": [{"id": "message-1", "role": "user", "content": "Review"}],
            },
            headers={"origin": "http://testserver", "x-agent-console": "1"},
        )
        sessions = client.get("/api/v2/agent-saul/sessions")
        transcript = client.get("/api/v2/agent-saul/sessions/session-1/transcript")

    assert run.status_code == sessions.status_code == transcript.status_code == 404
    assert all(response.json()["success"] is False for response in (run, sessions, transcript))
