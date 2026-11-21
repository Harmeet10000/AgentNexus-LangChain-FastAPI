from __future__ import annotations

import subprocess  # noqa: S404 — isolated interpreter verifies import side effects
import sys

_MODULES = (
    "app.features.agent_saul.module",
    "app.features.audit.module",
    "app.features.auth.module",
    "app.features.crawler.module",
    "app.features.documents.module",
    "app.features.health.module",
    "app.features.profile.module",
    "app.features.search.module",
)


def test_feature_descriptors_do_not_load_process_frameworks() -> None:
    script = f"""
import importlib
import sys

for name in {_MODULES!r}:
    importlib.import_module(name)

forbidden = {{"celery", "fastapi", "httpx", "motor", "neo4j", "pymongo", "redis", "sqlalchemy"}}
loaded = sorted({{name.split(".")[0] for name in sys.modules}} & forbidden)
assert loaded == [], loaded
"""
    result = subprocess.run(  # noqa: S603 — fixed interpreter and literal script
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
