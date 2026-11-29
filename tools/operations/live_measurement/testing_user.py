"""Create/refresh the LIVE-measurement testing user against the running API.

Prerequisite: the API app is running locally (uvicorn) — its lifespan wires
Beanie/Postgres/Redis against the configured cloud infra.

Idempotent flow, all through the production paths:
1. POST /auth/register (duplicate registration is tolerated).
2. Seed the verification-token hash directly in Mongo (dev has no Resend key,
   so the email loop cannot deliver) — then POST /auth/verify-email with the
   raw token, which flips ``is_verified`` through the production store.
3. POST /auth/login and capture the session cookie.
4. Store everything in ``.testing-credentials.json`` (gitignored) for reuse.

Run: ``uv run python tools/operations/live_measurement/testing_user.py``
Requires: the API app already listening on ``BASE_URL``.
"""

# ruff: noqa: T201
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
from pathlib import Path

import anyio
import httpx
from pymongo import AsyncMongoClient

from app.platform.config import get_settings

BASE_URL = os.environ.get("LIVE_BASE_URL", "http://127.0.0.1:5000")
API = f"{BASE_URL}/api/v1"
TESTING_EMAIL = os.environ.get("LIVE_TESTING_EMAIL", "testing@live-measurement.dev")
CREDENTIALS_PATH = Path(".testing-credentials.json")


def _testing_password() -> str:
    """Resolve the testing principal's password WITHOUT a source literal.

    The password is a credential for a real, verified account (Greptile
    security finding, 2026-11-15): anyone with the committed value and API
    reach could act as this principal. Sources, first match wins:
    ``LIVE_TESTING_PASSWORD`` env, then an existing ``.testing-credentials.json``
    (gitignored). With neither, generation is the only path — which requires
    the operator to set the env var, because a minted password that exists
    nowhere would defeat the idempotent re-run this script exists for.
    """
    env_password = os.environ.get("LIVE_TESTING_PASSWORD")
    if env_password:
        return env_password
    if CREDENTIALS_PATH.exists():
        stored = json.loads(CREDENTIALS_PATH.read_text(encoding="utf-8"))
        stored_password = stored.get("password")
        if isinstance(stored_password, str) and stored_password:
            return stored_password
    msg = (
        "no testing password available: set LIVE_TESTING_PASSWORD, or keep the "
        "existing .testing-credentials.json (never hardcode it here)"
    )
    raise RuntimeError(msg)


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def _mongo_flip_and_identity() -> tuple[str, str]:
    """Seed the verification hash; return (user_id, mongo_collection)."""
    settings = get_settings()
    client = AsyncMongoClient(settings.MONGODB_URI)
    db = client.get_database(settings.MONGODB_DB_NAME)

    collection, doc = None, None
    for name in await db.list_collection_names():
        candidate = await db[name].find_one({"email": TESTING_EMAIL})
        if candidate is not None:
            collection, doc = name, candidate
            break
    if collection is None or doc is None:
        msg = f"testing user {TESTING_EMAIL} not found in any Mongo collection"
        raise RuntimeError(msg)

    raw_token = secrets.token_urlsafe(32)
    await db[collection].update_one(
        {"_id": doc["_id"]}, {"$set": {"verification_token_hash": _sha(raw_token)}}
    )
    user_id = str(doc.get("user_id") or doc.get("_id"))
    await client.close()
    return user_id, raw_token


async def main() -> None:
    password = _testing_password()
    transport = httpx.AsyncClient(base_url=API, timeout=60.0)

    register = await transport.post(
        "/auth/register",
        json={
            "email": TESTING_EMAIL,
            "password": password,
            "full_name": "Live Measurement Testing",
        },
    )
    if register.status_code not in {200, 201, 409, 429}:
        message = f"register failed [{register.status_code}]: {register.text[:300]}"
        raise RuntimeError(message)

    user_id, raw_token = await _mongo_flip_and_identity()
    verify = await transport.post("/auth/verify-email", json={"token": raw_token})
    if verify.status_code != 200:
        message = f"verify-email failed [{verify.status_code}]: {verify.text[:300]}"
        raise RuntimeError(message)

    login = await transport.post("/auth/login", json={"email": TESTING_EMAIL, "password": password})
    if login.status_code != 200:
        message = f"login failed [{login.status_code}]: {login.text[:300]}"
        raise RuntimeError(message)

    cookie_header = dict(transport.cookies)
    creds = {
        "email": TESTING_EMAIL,
        "password": password,
        "user_id": user_id,
        "base_url": BASE_URL,
        "api_prefix": "/api/v1",
        "cookies": cookie_header,
        "note": "LIVE-measurement testing principal; reuse; never commit",
    }
    credentials_path = anyio.Path(CREDENTIALS_PATH)
    await credentials_path.write_text(json.dumps(creds, indent=2), encoding="utf-8")
    await credentials_path.chmod(0o600)
    await transport.aclose()
    print(f"credentials stored: {CREDENTIALS_PATH} (user_id={user_id})")


if __name__ == "__main__":
    asyncio.run(main())
