"""Shared bootstrap for repository command files executed by path or module."""

from __future__ import annotations

import sys
from pathlib import Path


def bootstrap_repository(script_file: str | Path) -> Path:
    """Add the checkout and its ``src`` tree to imports, then return the root."""
    repository_root = Path(script_file).resolve().parents[1]
    for path in (repository_root, repository_root / "src"):
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)
    return repository_root
