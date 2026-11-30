"""Read-only situational snapshot for agents working in this repo.

Prints the state no static code index can see: repo position, active OpenSpec
ledgers, declared vs overridden feature flags, authority gates, session
freshness and API health. Credential values are never printed — only status.
"""

# ruff: noqa: T201
from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import httpx

if TYPE_CHECKING:
    from typing import Any

REPO = Path(__file__).resolve().parents[3]
CREDENTIALS = REPO / ".testing-credentials.json"
SETTINGS = REPO / "apps/api/src/app/platform/config/settings.py"
CHANGES = REPO / "openspec/changes"
FLAG_RE = re.compile(
    r"^    ([A-Z][A-Z0-9_]*_ENABLED): bool = Field\(default=(True|False)\)", re.MULTILINE
)


async def _git_state() -> dict[str, Any]:
    process = await asyncio.create_subprocess_exec(
        "git",
        "status",
        "--porcelain=v1",
        "-b",
        cwd=str(REPO),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        return {"available": False, "error": stderr.decode(errors="replace").strip()[:200]}
    lines = stdout.decode(errors="replace").splitlines()
    branch = lines[0][3:].split("...")[0] if lines else "unknown"
    return {
        "available": True,
        "branch": branch,
        "dirty_files": sum(1 for line in lines[1:] if line.strip()),
    }


async def _flags() -> dict[str, Any]:
    text = await anyio.Path(str(SETTINGS)).read_text(encoding="utf-8")
    declared = dict(FLAG_RE.findall(text))
    overrides: dict[str, str] = {}
    for env_file in (".env.development", ".env.example"):
        path = REPO / env_file
        if not path.exists():
            continue
        env_text = await anyio.Path(str(path)).read_text(encoding="utf-8")
        for name in declared:
            if name in overrides:
                continue
            match = re.search(rf"^{re.escape(name)}=(True|False)", env_text, re.MULTILINE)
            if match:
                overrides[name] = match.group(1)
    drift = {
        name: value
        for name, value in overrides.items()
        if value != declared.get(name)
    }
    return {
        "declared_count": len(declared),
        "default_true": sorted(name for name, value in declared.items() if value == "True"),
        "env_overridden": sorted(overrides),
        "drift_vs_declared": drift,
    }


async def _openspec() -> dict[str, Any]:
    changes: list[dict[str, Any]] = []
    async for child in anyio.Path(str(CHANGES)).iterdir():
        if child.name == "archive" or not await child.is_dir():
            continue
        try:
            text = await (child / "tasks.md").read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        done = len(re.findall(r"^- \[x\]", text, re.MULTILINE))
        todo = len(re.findall(r"^- \[ \]", text, re.MULTILINE))
        next_ids = re.findall(r"^- \[ \] (\d+(?:\.\d+)*)", text, re.MULTILINE)
        changes.append(
            {"change": child.name, "done": done, "remaining": todo, "next": next_ids[:5]}
        )
    return {"active": sorted(changes, key=lambda entry: str(entry["change"]))}


def _session_state(creds: dict[str, Any]) -> str:
    expires_at = creds.get("session_expires_at")
    if not isinstance(expires_at, str) or not expires_at:
        return "unknown"
    try:
        deadline = datetime.fromisoformat(expires_at)
    except ValueError:
        return "unknown"
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    return "live" if datetime.now(UTC) < deadline else "expired"


def _gates(creds: dict[str, Any]) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    for gate in creds.get("gates", []):
        if isinstance(gate, dict):
            gates.append(
                {
                    "id": gate.get("id"),
                    "status": gate.get("status", "closed"),
                    "unblock_signal": gate.get("unblock_signal"),
                }
            )
        elif isinstance(gate, str):
            gates.append({"id": gate, "status": "closed", "unblock_signal": None})
    return gates


async def _health(base_url: str) -> str:
    if not base_url:
        return "no base_url"
    try:
        async with httpx.AsyncClient(timeout=3.0) as transport:
            response = await transport.get(f"{base_url.rstrip('/')}/health")
    except (httpx.HTTPError, OSError):
        return "unreachable"
    return str(response.status_code)


async def main() -> None:
    creds: dict[str, Any] = json.loads(
        await anyio.Path(str(CREDENTIALS)).read_text(encoding="utf-8")
    )
    personas = creds.get("personas", {})
    snapshot = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo": await _git_state(),
        "openspec": await _openspec(),
        "flags": await _flags(),
        "api_health": await _health(str(creds.get("base_url", ""))),
        "session": _session_state(creds),
        "gates": _gates(creds),
        "limits": creds.get("limits", {}),
        "personas": {
            "provisioned": sorted(
                name
                for name, entry in personas.items()
                if isinstance(entry, dict) and entry.get("status") == "provisioned"
            ),
            "placeholders": sorted(
                name
                for name, entry in personas.items()
                if isinstance(entry, dict) and entry.get("status") == "placeholder"
            ),
        },
        "note": "CodeGraph owns code structure; this snapshot owns runtime state.",
    }
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
