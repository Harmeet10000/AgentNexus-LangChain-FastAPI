"""Fail-closed static serving for the optional same-origin Agent console."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from app.utils import NotFoundException

if TYPE_CHECKING:
    from fastapi import FastAPI


_HASHED_ASSET = re.compile(r"-[A-Za-z0-9_-]{8,}\.")
_CONSOLE_ASSET_RESOURCE = "Console asset"
_CAPABILITY_PLACEHOLDER = "__CONSOLE_CAPABILITIES__"
_ACCOUNT_HANDOFFS = frozenset(
    {
        "account",
        "auth/callback",
        "auth/error",
        "auth/link/confirm",
        "reset-password",
        "verify-email",
    }
)
_CONSOLE_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self'; font-src 'self'; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)


def mount_agent_console(
    app: FastAPI,
    *,
    enabled: bool,
    retrieval_feedback_enabled: bool = False,
    dist_dir: Path,
) -> bool:
    """Register the enabled console surface(s) when a built index is present.

    Returns whether a valid bundle was mounted. Missing or invalid build output
    leaves startup healthy and the existing API catch-all owns `/console`.
    """
    try:
        root = dist_dir.resolve(strict=True)
        index = (root / "index.html").resolve(strict=True)
        if (
            not (enabled or retrieval_feedback_enabled)
            or not root.is_dir()
            or not index.is_relative_to(root)
            or not index.is_file()
        ):
            return False
        enabled_surfaces: list[str] = []
        if enabled:
            enabled_surfaces.append("workspace")
        if retrieval_feedback_enabled:
            enabled_surfaces.append("feedback")
        index_content = index.read_text(encoding="utf-8").replace(
            _CAPABILITY_PLACEHOLDER, ",".join(enabled_surfaces)
        )
    except (OSError, UnicodeError):
        return False

    async def console_root() -> RedirectResponse:
        if not enabled:
            raise NotFoundException(_CONSOLE_ASSET_RESOURCE)
        return RedirectResponse(url="/console/", status_code=307)

    async def console_file(asset_path: str) -> Response:
        if (
            asset_path == "retrieval-feedback" or asset_path.startswith("retrieval-feedback/")
        ) and not retrieval_feedback_enabled:
            raise NotFoundException(_CONSOLE_ASSET_RESOURCE)
        if (
            not enabled
            and not asset_path.startswith("assets/")
            and asset_path.rstrip("/") not in _ACCOUNT_HANDOFFS
            and not (
                asset_path == "retrieval-feedback" or asset_path.startswith("retrieval-feedback/")
            )
        ):
            raise NotFoundException(_CONSOLE_ASSET_RESOURCE)

        candidate = (root / asset_path).resolve()
        if not candidate.is_relative_to(root):
            raise NotFoundException(_CONSOLE_ASSET_RESOURCE)

        if candidate.is_file():
            file_path = candidate
        elif not asset_path or "." not in Path(asset_path).name:
            # Client-side routes are extensionless. Missing file-like paths
            # remain 404 so broken JS/CSS URLs cannot receive index.html.
            file_path = index
        else:
            raise NotFoundException(_CONSOLE_ASSET_RESOURCE)

        cache_control = (
            "public, max-age=31536000, immutable"
            if file_path != index and _HASHED_ASSET.search(file_path.name)
            else "no-cache, no-store, must-revalidate"
        )
        response = HTMLResponse(index_content) if file_path == index else FileResponse(file_path)
        response.headers["Cache-Control"] = cache_control
        response.headers["Content-Security-Policy"] = _CONSOLE_CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.add_api_route("/console", console_root, methods=["GET"], include_in_schema=False)
    app.add_api_route(
        "/console/{asset_path:path}",
        console_file,
        methods=["GET", "HEAD"],
        include_in_schema=False,
    )
    return True
