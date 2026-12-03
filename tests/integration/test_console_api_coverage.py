"""Coverage ledger for composed routes, including schema-hidden operations."""

import json
from pathlib import Path as FilePath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from returns.result import Success

import app.main as main_module
from app.features.documents.adapters.inbound.http import dependencies as doc_dependencies
from app.features.documents.adapters.inbound.http.router import limit_document_qa
from app.features.documents.application.dto import UnifiedRagRequest, UnifiedRagResponse
from app.features.search.adapters.inbound.http import dependencies as search_dependencies
from app.features.search.adapters.inbound.http.router import limit_search
from app.features.search.application.dto import RagSearchRequest, RagSearchResponse
from app.main import create_app
from app.platform.config.settings import Settings

_MANIFEST = FilePath(__file__).resolve().parents[2] / "apps/console/api-coverage.json"


def _routes(routes: list[Any], prefix: str = "") -> dict[tuple[str, str], list[str]]:
    registered: dict[tuple[str, str], list[str]] = {}
    for route in routes:
        if hasattr(route, "original_router"):
            nested = _routes(route.original_router.routes, prefix + route.include_context.prefix)
            for key, handlers in nested.items():
                registered.setdefault(key, []).extend(handlers)
        elif hasattr(route, "path"):
            methods = getattr(route, "methods", None) or {"WS"}
            for method in methods:
                registered.setdefault((method, prefix + route.path), []).append(route.name)
    return registered


@pytest.mark.parametrize("agent", [False, True])
@pytest.mark.parametrize("feedback", [False, True])
def test_console_api_coverage_registered_routes(
    agent: bool,
    feedback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: FilePath,
) -> None:
    monkeypatch.setattr(main_module, "_local_console_dist_dir", lambda: tmp_path)
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            AGENT_CONSOLE_ENABLED=agent,
            RETRIEVAL_FEEDBACK_CONSOLE_ENABLED=feedback,
        ),
    )
    (tmp_path / "index.html").write_text("<title>Workspace</title>")
    app = create_app()
    rows = json.loads(_MANIFEST.read_text())
    expected: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        assert row["protocol"] == ("websocket" if row["method"] == "WS" else "http")
        if not agent and not feedback and row["path"].startswith("/console"):
            continue
        key = row["method"], row["path"]
        assert key not in expected, f"Duplicate manifest registration: {key}"
        expected[key] = [row["handler"]]
    registered = _routes(app.routes)
    assert expected == registered
    for row in rows:
        assert row["disposition"]
        if "canonical" in row:
            assert registered[row["method"], row["canonical"]] == [row["handler"]]

    client = TestClient(app)
    feedback_response = client.get("/console/retrieval-feedback")
    assert feedback_response.status_code == (200 if feedback else 404)
    documents_response = client.get("/console/documents")
    assert documents_response.status_code == (200 if agent else 404)
    if agent:
        assert "style-src 'self'" in documents_response.headers["Content-Security-Policy"]
        assert client.get("/console/assets/missing.js").status_code == 404


@pytest.mark.parametrize(
    ("path", "handler", "schema"),
    [
        ("/api/v2/search/rag", "unified_rag", "UnifiedRagRequest"),
        ("/api/v2/search/index/rag", "rag_search", "RagSearchRequest"),
    ],
)
def test_console_api_coverage_rag_canonical_route(path: str, handler: str, schema: str) -> None:
    app = create_app()
    registered = _routes(app.routes)
    assert registered["POST", path] == [handler]
    assert (
        registered["POST", "/api/v2/search/rag"] != registered["POST", "/api/v2/search/index/rag"]
    )
    endpoint = app.openapi()["paths"][path]["post"]
    assert endpoint["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        f"/{schema}"
    )

    # Distinct service methods expose first-match dispatch even when DTO fields overlap.
    documents = AsyncMock()
    documents.rag.return_value = Success(UnifiedRagResponse(items=[], context=[], cache_hit=True))
    search = AsyncMock()
    search.rag_search.return_value = Success(
        RagSearchResponse(items=[], context=[], cache_hit=False)
    )
    authority = SimpleNamespace(
        user_id="in-memory", tenant_id="in-memory", narrow_document_ids=tuple
    )
    app.dependency_overrides.update(
        {
            doc_dependencies.get_document_authorization: lambda: authority,
            search_dependencies.get_search_authorization: lambda: authority,
            doc_dependencies.get_document_query_service: lambda: documents,
            search_dependencies.get_search_service: lambda: search,
            limit_document_qa: lambda: None,
            limit_search: lambda: None,
        }
    )
    response = TestClient(app).post(path, json={"query": "contract", "max_tokens": 100})
    assert response.status_code == 200
    is_documents = handler == "unified_rag"
    assert response.json()["data"] == {"items": [], "context": [], "cache_hit": is_documents}
    service_call = documents.rag if is_documents else search.rag_search
    service_call.assert_awaited_once()
    assert type(service_call.await_args.kwargs["payload"]) is (
        UnifiedRagRequest if is_documents else RagSearchRequest
    )
