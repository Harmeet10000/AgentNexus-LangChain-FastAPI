"""AST boundary tests for the documents public seam."""

from __future__ import annotations

import ast
from pathlib import Path

from app.features.documents import public
from app.features.documents.application.tools.authorization import (
    ToolRuntimeContext as AuthToolRuntimeContext,
)
from app.features.documents.application.tools.authorization import (
    trusted_tool_context,
)

_ROOT = Path(__file__).parents[4] / "apps/api/src/app/features"
_GRAPH_IMPORT_NAMES: dict[str, set[str]] = {
    "agent_saul/graph/nodes.py": {"ToolRuntimeContext"},
    "agent_saul/graph/factory.py": {"ToolRuntimeContext"},
    "agent_saul/graph/deep_research.py": {
        "EvidenceSearchRequest",
        "EvidenceSearchResponse",
        "trusted_tool_context",
    },
}


def _public_import_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "app.features.documents.public"
        for alias in node.names
    }


def test_agent_saul_graph_consumers_import_documents_public() -> None:
    for relative_path, expected in _GRAPH_IMPORT_NAMES.items():
        assert expected <= _public_import_names(_ROOT / relative_path)


def test_documents_public_exports_canonical_authorization_objects() -> None:
    assert public.ToolRuntimeContext is AuthToolRuntimeContext
    assert public.trusted_tool_context is trusted_tool_context
    assert set(public.__all__) == {
        "EvidenceSearchRequest",
        "EvidenceSearchResponse",
        "ToolRuntimeContext",
        "trusted_tool_context",
    }
