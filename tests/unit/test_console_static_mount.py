"""Deterministic contract tests for optional console static serving."""

from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

from app.platform.http.console_static import mount_agent_console


def _app(dist_dir: Path, *, enabled: bool = True) -> FastAPI:
    app = FastAPI()

    @app.get("/api")
    @app.get("/swagger.json")
    @app.get("/metrics")
    @app.get("/health")
    @app.get("/api-docs")
    async def reserved() -> Response:
        return Response("reserved")

    mount_agent_console(app, enabled=enabled, dist_dir=dist_dir)

    @app.get("/{path_name:path}")
    async def not_found(path_name: str) -> Response:
        return Response(f"fallback:{path_name}", status_code=404)

    return app


def test_static_mount_uses_spa_fallback_and_precise_cache_security_headers(
    tmp_path: Path,
) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "assets" / "index-12345678.js").write_text(
        'document.querySelector("#root");', encoding="utf-8"
    )
    (dist / "index.html").write_text(
        '<div id="root"></div><script type="module" src="/console/assets/index-12345678.js"></script>',
        encoding="utf-8",
    )

    with TestClient(_app(dist)) as client:
        page = client.get("/console/")
        spa = client.get("/console/sessions/active")
        asset = client.get("/console/assets/index-12345678.js")

    assert page.status_code == 200
    assert spa.text == page.text
    assert page.headers["cache-control"] == "no-cache, no-store, must-revalidate"
    assert page.headers["referrer-policy"] == "no-referrer"
    assert page.headers["content-security-policy"] == (
        "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; font-src 'self'; object-src 'none'; "
        "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
    )
    assert "unsafe-inline" not in page.headers["content-security-policy"]
    assert "unsafe-eval" not in page.headers["content-security-policy"]
    assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert asset.headers["x-content-type-options"] == "nosniff"
    assert asset.headers["cross-origin-resource-policy"] == "same-origin"
    assert "<script" in page.text
    assert "src=" in page.text
    assert "unsafe-inline" not in page.headers["content-security-policy"]


def test_static_mount_fails_closed_without_enabled_valid_dist(tmp_path: Path) -> None:
    dist = tmp_path / "missing"
    with TestClient(_app(dist)) as client:
        assert client.get("/console/").status_code == 404

    invalid = tmp_path / "invalid"
    invalid.mkdir()
    with TestClient(_app(invalid)) as client:
        assert client.get("/console/").status_code == 404

    valid = tmp_path / "valid"
    valid.mkdir()
    (valid / "index.html").write_text("console", encoding="utf-8")
    with TestClient(_app(valid, enabled=False)) as client:
        assert client.get("/console/").status_code == 404


def test_reserved_application_paths_keep_route_precedence(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("spa", encoding="utf-8")

    with TestClient(_app(dist)) as client:
        for path in ("/api", "/swagger.json", "/metrics", "/health", "/api-docs"):
            response = client.get(path)
            assert response.status_code == 200
            assert response.text == "reserved"


def test_traversal_and_missing_assets_do_not_fall_back_to_spa(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("spa", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (dist / "linked-secret.txt").symlink_to(outside)

    with TestClient(_app(dist)) as client:
        traversal = client.get("/console/%2e%2e/secret.txt")
        symlink = client.get("/console/linked-secret.txt")
        missing_asset = client.get("/console/assets/missing.js")
        client_route = client.get("/console/sessions/active")

    assert traversal.status_code == 404
    assert symlink.status_code == 404
    assert missing_asset.status_code == 404
    assert client_route.status_code == 200
    assert client_route.text == "spa"
