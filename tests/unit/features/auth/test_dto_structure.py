"""Auth application DTOs have a single canonical application-owned definition."""

import ast
from pathlib import Path

AUTH_ROOT = Path(__file__).parents[4] / "src/app/features/auth"
MOVED_MODELS = {
    "LoginRequest",
    "RegisterRequest",
    "OAuthLinkConfirmationResponse",
    "SessionResponse",
    "TokenResponse",
    "UserResponse",
}


def test_auth_application_does_not_import_http_dto() -> None:
    for source in (AUTH_ROOT / "application").rglob("*.py"):
        tree = ast.parse(source.read_text())
        assert all(
            not (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.endswith("auth.api.http.dto")
            )
            for node in ast.walk(tree)
        ), source


def test_moved_models_are_defined_once_in_application_dto() -> None:
    definitions: dict[str, list[Path]] = {name: [] for name in MOVED_MODELS}
    for source in AUTH_ROOT.rglob("*.py"):
        tree = ast.parse(source.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in definitions:
                definitions[node.name].append(source)
    assert all(
        paths == [AUTH_ROOT / "application/dto/authentication.py"] for paths in definitions.values()
    )
