"""Top-level feature packages never compose or re-export runtime surfaces."""

from __future__ import annotations

import ast
from pathlib import Path


def test_top_level_feature_initializers_contain_no_imports() -> None:
    root = Path(__file__).resolve().parents[2]
    feature_root = root / "apps/api/src/app/features"
    for initializer in feature_root.glob("*/__init__.py"):
        tree = ast.parse(initializer.read_text(encoding="utf-8"))
        imports = [
            node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        relative = initializer.relative_to(root)
        assert not imports, f"{relative} re-exports runtime modules"
