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

import argparse
import asyncio
import hashlib
import json
import os
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import httpx
from pymongo import AsyncMongoClient

from app.features.auth.adapters.outbound.postgres.tenancy_repository import (
    TenantMembershipRepository,
)
from app.features.auth.domain.enums import UserRole
from app.features.auth.domain.tenancy import LegalRole
from app.platform.config import get_settings
from app.platform.db.postgres.client import init_db

if TYPE_CHECKING:
    from typing import Any

BASE_URL = os.environ.get("LIVE_BASE_URL", "http://127.0.0.1:5000")
API = f"{BASE_URL}/api/v1"
TESTING_EMAIL = os.environ.get("LIVE_TESTING_EMAIL", "testing@live-measurement.dev")
CREDENTIALS_PATH = Path(".testing-credentials.json")
PERSONA_ROLE = {
    "viewer": UserRole.USER,
    "cross_tenant": UserRole.USER,
    "reviewer": UserRole.USER,
}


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


SESSION_TTL = timedelta(hours=1)


def _guard_named_persona(*, acknowledged: bool) -> None:
    """Keep account and authorization writes inside explicit local test envs."""
    environment = os.environ.get("ENVIRONMENT", "").strip().lower()
    if environment not in {"development", "test"}:
        message = "refused: ENVIRONMENT must be development or test"
        raise RuntimeError(message)
    if not acknowledged:
        message = "refused: pass --i-understand-dev-only explicitly"
        raise RuntimeError(message)
    settings = get_settings()
    if settings.ENVIRONMENT.lower() not in {"development", "test"}:
        message = "refused: loaded application environment is not development or test"
        raise RuntimeError(message)


def _session_expired(creds: dict[str, Any]) -> bool:
    """A missing or unparseable expiry always means re-login."""
    expires_at = creds.get("session_expires_at")
    if not isinstance(expires_at, str) or not expires_at:
        return True
    try:
        deadline = datetime.fromisoformat(expires_at)
    except ValueError:
        return True
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    return datetime.now(UTC) >= deadline


def _cookie_header(transport: httpx.AsyncClient) -> dict[str, str]:
    return {str(name): str(value) for name, value in dict(transport.cookies).items()}


async def ensure_test_session(persona: str | None = None) -> dict[str, str]:
    """Return live cookies, re-logging in only when the stored session expired.

    Call this before any authenticated live driver instead of reading
    ``cookies`` out of the file by hand: a stale cookie fails at the request
    boundary and looks like a product bug rather than a session bug.
    """
    credentials_file = anyio.Path(CREDENTIALS_PATH)
    root: dict[str, Any] = json.loads(await credentials_file.read_text(encoding="utf-8"))
    creds = root if persona is None else root.get("personas", {}).get(persona)
    if not isinstance(creds, dict):
        message = "unknown or unprovisioned testing persona"
        raise TypeError(message)
    stored = creds.get("cookies")
    if not _session_expired(creds) and isinstance(stored, dict) and stored:
        return {str(name): str(value) for name, value in stored.items()}

    password = _testing_password() if persona is None else creds.get("password")
    email = TESTING_EMAIL if persona is None else creds.get("email")
    if not isinstance(password, str) or not password or not isinstance(email, str):
        message = "testing persona is missing its email or password"
        raise ValueError(message)
    transport = httpx.AsyncClient(base_url=API, timeout=60.0)
    try:
        login = await transport.post("/auth/login", json={"email": email, "password": password})
        if login.status_code != 200:
            msg = f"login failed [{login.status_code}]: {login.text[:300]}"
            raise RuntimeError(msg)
        cookies = _cookie_header(transport)
        creds["cookies"] = cookies
        creds["session_expires_at"] = (datetime.now(UTC) + SESSION_TTL).isoformat()
        if persona is None:
            root.update(creds)
        else:
            root["personas"][persona] = creds
        await credentials_file.write_text(json.dumps(root, indent=2), encoding="utf-8")
        await credentials_file.chmod(0o600)
        return cookies
    finally:
        await transport.aclose()


async def _mongo_flip_and_identity(email: str = TESTING_EMAIL) -> tuple[str, str]:
    """Seed the verification hash; return (user_id, mongo_collection)."""
    settings = get_settings()
    client = AsyncMongoClient(settings.MONGODB_URI)
    db = client.get_database(settings.MONGODB_DB_NAME)

    collection, doc = None, None
    for name in await db.list_collection_names():
        candidate = await db[name].find_one({"email": email})
        if candidate is not None:
            collection, doc = name, candidate
            break
    if collection is None or doc is None:
        msg = f"testing user {email} not found in any Mongo collection"
        raise RuntimeError(msg)

    raw_token = secrets.token_urlsafe(32)
    await db[collection].update_one(
        {"_id": doc["_id"]}, {"$set": {"verification_token_hash": _sha(raw_token)}}
    )
    user_id = str(doc.get("user_id") or doc.get("_id"))
    await client.close()
    return user_id, raw_token


async def _provision_persona(persona: str) -> None:
    """Create a verified ordinary-user persona and persist credentials privately."""
    credentials_path = anyio.Path(CREDENTIALS_PATH)
    creds: dict[str, Any] = json.loads(await credentials_path.read_text(encoding="utf-8"))
    personas = creds.setdefault("personas", {})
    entry = personas.get(persona, {})
    if not isinstance(entry, dict):
        message = "invalid persona registry entry"
        raise TypeError(message)
    email = entry.get("email")
    if not isinstance(email, str) or email.startswith("<"):
        email = f"{persona}@live-measurement.dev"
    password = entry.get("password")
    if not isinstance(password, str) or not password or password.startswith("<"):
        password = f"{secrets.token_urlsafe(32)}A7"

    entry.update(
        {
            "email": email,
            "password": password,
            "role": PERSONA_ROLE[persona].value,
            "status": "provisioning",
        }
    )
    personas[persona] = entry
    await credentials_path.chmod(0o600)
    await credentials_path.write_text(json.dumps(creds, indent=2), encoding="utf-8")

    transport = httpx.AsyncClient(base_url=API, timeout=60.0)
    try:
        register = await transport.post(
            "/auth/register",
            json={"email": email, "password": password, "full_name": f"AG-UI {persona}"},
        )
        if register.status_code not in {200, 201, 409, 429}:
            message = f"register failed [{register.status_code}]"
            raise RuntimeError(message)

        user_id, raw_token = await _mongo_flip_and_identity(email)
        verify = await transport.post("/auth/verify-email", json={"token": raw_token})
        if verify.status_code != 200:
            message = f"verify-email failed [{verify.status_code}]"
            raise RuntimeError(message)

        login = await transport.post("/auth/login", json={"email": email, "password": password})
        if login.status_code != 200:
            message = f"login failed [{login.status_code}]"
            raise RuntimeError(message)

        entry.update(
            {
                "email": email,
                "password": password,
                "user_id": user_id,
                "tenant_id": f"personal:{user_id}",
                "role": PERSONA_ROLE[persona].value,
                "state": "verified",
                "status": "provisioned",
                "cookies": _cookie_header(transport),
                "session_expires_at": (datetime.now(UTC) + SESSION_TTL).isoformat(),
            }
        )
        personas[persona] = entry
        await credentials_path.write_text(json.dumps(creds, indent=2), encoding="utf-8")
        await credentials_path.chmod(0o600)
    finally:
        await transport.aclose()
    print(f"persona provisioned: {persona} (role=user, state=verified)")


async def _grant_reviewer_role(*, tenant_id: str, user_id: str) -> tuple[tuple[str, ...], int]:
    """Grant the single reviewer capability using the SQL authority of record."""
    engine, session_factory = await init_db()
    try:
        async with session_factory.begin() as session:
            repository = TenantMembershipRepository(session)
            membership = await repository.get_membership(tenant_id, user_id)
            if membership is None:
                message = "reviewer membership missing after account provisioning"
                raise RuntimeError(message)
            previous_roles = tuple(str(role) for role in membership.legal_roles)
            updated = await repository.set_membership_roles(
                tenant_id, user_id, legal_roles=(LegalRole.REVIEWER,)
            )
            return previous_roles, updated.role_revision
    finally:
        await engine.dispose()


async def _restore_membership_roles(
    *, tenant_id: str, user_id: str, roles: tuple[str, ...], expected_revision: int
) -> None:
    """Undo only our grant; a later concurrent membership update wins."""
    engine, session_factory = await init_db()
    try:
        async with session_factory.begin() as session:
            repository = TenantMembershipRepository(session)
            membership = await repository.get_membership(tenant_id, user_id)
            if membership is None:
                return
            await repository.set_membership_roles(
                tenant_id,
                user_id,
                legal_roles=roles,
                expected_revision=expected_revision,
            )
    finally:
        await engine.dispose()


async def main(persona: str | None = None, *, acknowledged: bool = False) -> None:  # noqa: PLR0914 — legacy default-principal provisioning remains explicit
    if persona is not None:
        _guard_named_persona(acknowledged=acknowledged)
        if persona not in PERSONA_ROLE:
            supported_personas = ", ".join(PERSONA_ROLE)
            raise ValueError(supported_personas)
        await _provision_persona(persona)
        if persona == "reviewer":
            credentials_file = anyio.Path(CREDENTIALS_PATH)
            root: dict[str, Any] = json.loads(await credentials_file.read_text(encoding="utf-8"))
            entry = root["personas"][persona]
            tenant_id = str(entry["tenant_id"])
            user_id = str(entry["user_id"])
            previous_roles, revision = await _grant_reviewer_role(
                tenant_id=tenant_id, user_id=user_id
            )
            try:
                entry["legal_roles"] = [LegalRole.REVIEWER.value]
                entry["role_revision"] = revision
                entry["authorization_status"] = "reviewer-granted"
                await credentials_file.write_text(json.dumps(root, indent=2), encoding="utf-8")
                await credentials_file.chmod(0o600)
            except OSError:
                await _restore_membership_roles(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    roles=previous_roles,
                    expected_revision=revision,
                )
                raise
            print("reviewer authorization granted for the persona's personal tenant")
        return

    password = _testing_password()
    transport = httpx.AsyncClient(base_url=API, timeout=60.0)
    try:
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

        login = await transport.post(
            "/auth/login", json={"email": TESTING_EMAIL, "password": password}
        )
        if login.status_code != 200:
            message = f"login failed [{login.status_code}]: {login.text[:300]}"
            raise RuntimeError(message)

        creds: dict[str, Any] = (
            json.loads(await anyio.Path(CREDENTIALS_PATH).read_text(encoding="utf-8"))
            if await anyio.Path(CREDENTIALS_PATH).exists()
            else {}
        )
        creds.update(
            {
                "email": TESTING_EMAIL,
                "password": password,
                "user_id": user_id,
                "tenant_id": f"personal:{user_id}",
                "base_url": BASE_URL,
                "api_prefix": "/api/v1",
                "cookies": _cookie_header(transport),
                "session_expires_at": (datetime.now(UTC) + SESSION_TTL).isoformat(),
                "note": "LIVE-measurement testing principal; reuse; never commit",
            }
        )
        credentials_path = anyio.Path(CREDENTIALS_PATH)
        await credentials_path.write_text(json.dumps(creds, indent=2), encoding="utf-8")
        await credentials_path.chmod(0o600)
    finally:
        await transport.aclose()
    print(f"credentials stored: {CREDENTIALS_PATH} (user_id={user_id})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=tuple(PERSONA_ROLE))
    parser.add_argument("--i-understand-dev-only", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(main(arguments.persona, acknowledged=arguments.i_understand_dev_only))
