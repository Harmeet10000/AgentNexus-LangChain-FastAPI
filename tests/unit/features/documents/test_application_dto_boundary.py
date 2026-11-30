"""One-definition boundary for legacy documents DTOs."""

from __future__ import annotations

import ast
from pathlib import Path

import app.features.documents.adapters.inbound.http.dto as api_dto
import app.features.documents.application.dto as application_dto
import app.features.documents.application.ingestion.dto as application_ingestion_dto

_APP_ROOT = Path(__file__).parents[4] / "apps/api/src/app/features/documents/application"
_API_DTO = (
    Path(__file__).parents[4] / "apps/api/src/app/features/documents/adapters/inbound/http/dto.py"
)
_ROUTER = (
    Path(__file__).parents[4]
    / "apps/api/src/app/features/documents/adapters/inbound/http/router.py"
)
_LEGACY_DTO_NAMES = {
    "SearchMetadataFilter",
    "UnifiedSearchRequest",
    "UnifiedSearchResponse",
    "DocumentSearchResultItem",
    "RagContextSectionResponse",
    "UnifiedRagRequest",
    "UnifiedRagResponse",
    "UnifiedAskRequest",
    "LegalCitationResponse",
    "UnifiedAskResponse",
    "DocumentUploadResponse",
    "DocumentStatusResponse",
    "IngestionJob",
    "IngestionRuntime",
}
_ROUTER_MOVED_NAMES = {
    "DocumentStatusResponse",
    "DocumentUploadResponse",
    "UnifiedAskRequest",
    "UnifiedAskResponse",
    "UnifiedRagRequest",
    "UnifiedRagResponse",
    "UnifiedSearchRequest",
    "UnifiedSearchResponse",
}


def _ast_import_names(path: Path, module: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == module
        for alias in node.names
    }


def test_legacy_documents_dtos_have_one_definition() -> None:
    for name in _LEGACY_DTO_NAMES:
        canonical = getattr(application_dto, name, None) or getattr(application_ingestion_dto, name)
        assert canonical is not None
        assert not hasattr(api_dto, name) or getattr(api_dto, name) is canonical


def test_documents_application_does_not_import_api_dto_for_legacy_family() -> None:
    for path in _APP_ROOT.rglob("*.py"):
        assert (
            not _ast_import_names(path, "app.features.documents.adapters.inbound.http.dto")
            & _LEGACY_DTO_NAMES
        )


def test_documents_application_has_no_api_dto_alias_access() -> None:
    for path in _APP_ROOT.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "documents.api.http.dto" not in source
        assert "documents_dto" not in source


def test_api_router_imports_canonical_application_dtos() -> None:
    assert (
        _ast_import_names(_ROUTER, "app.features.documents.application.dto") & _ROUTER_MOVED_NAMES
    )
