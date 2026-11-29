"""Seed and remove exact synthetic rows for the AG-UI browser acceptance.

This is a deliberately narrow development/test seam. It reads only principal
IDs from ``.testing-credentials.json``, writes only rows it names in a private
manifest, and emits aggregate status without principal IDs or fixture content.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import NAMESPACE_URL, UUID, uuid5

if TYPE_CHECKING:
    from typing import Any

_NAMESPACE_RE = re.compile(r"agui_accept_[0-9]{8}_[0-9a-f]{16}")
_MANIFEST_VERSION = 1
_DEFAULT_MANIFEST = Path(tempfile.gettempdir()) / "agui_browser_fixture_manifest.json"
_FIXTURE_SOURCE_ID = "SYN-01"
_FIXTURE_TEXT = (
    "Synthetic acceptance corpus SYN-01. This fixture contains no real client data. "
    "The sample notice period is thirty days for retrieval display only."
)
_ID_NAMESPACE = uuid5(NAMESPACE_URL, "langchain-fastapi-production/agui-acceptance/v1")


def _guard(environment: str, acknowledged: bool) -> None:
    """Refuse before importing app settings or opening any client."""
    if environment not in {"development", "test"}:
        _refuse("refused: ENVIRONMENT must be development or test")
    if not acknowledged:
        _refuse("refused: pass --i-understand-dev-only explicitly")


def _refuse(message: str) -> None:
    msg = message
    raise SystemExit(msg)


def _invalid_fixture(message: str) -> None:
    msg = message
    raise ValueError(msg)


def _emit_status(value: Mapping[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, sort_keys=True) + "\n")


def _new_namespace(*, day: str | None = None, entropy: str | None = None) -> str:
    date = day or datetime.now(UTC).strftime("%Y%m%d")
    unique = entropy or secrets.token_hex(8)
    namespace = f"agui_accept_{date}_{unique}"
    if _NAMESPACE_RE.fullmatch(namespace) is None:
        _invalid_fixture("acceptance namespace is malformed")
    return namespace


def _fixture_uuid(namespace: str, label: str) -> UUID:
    if _NAMESPACE_RE.fullmatch(namespace) is None:
        _invalid_fixture("acceptance namespace is malformed")
    if not label or len(label) > 128:
        _invalid_fixture("fixture label is malformed")
    return uuid5(_ID_NAMESPACE, f"{namespace}:{label}")


def _fixture_thread_id(namespace: str, label: str) -> str:
    if _NAMESPACE_RE.fullmatch(namespace) is None:
        _invalid_fixture("acceptance namespace is malformed")
    return f"{namespace}-{label}"


def _synthetic_embedding(namespace: str, label: str, dimension: int) -> list[float]:
    """Build a nonzero, deterministic vector without invoking an embedding provider."""
    if dimension < 1:
        _invalid_fixture("retrieval embedding dimension is invalid")
    vector = [0.0] * dimension
    index = int.from_bytes(hashlib.sha256(f"{namespace}:{label}".encode()).digest()[:4])
    vector[index % dimension] = 1.0
    return vector


def _read_principals(path: Path) -> dict[str, dict[str, str]]:
    """Read registry IDs only; never return or copy credential/session fields."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    sources: dict[str, object] = {
        "root": raw,
        "viewer": raw.get("personas", {}).get("viewer"),
        "cross_tenant": raw.get("personas", {}).get("cross_tenant"),
    }
    principals: dict[str, dict[str, str]] = {}
    for name, source in sources.items():
        if not isinstance(source, Mapping):
            msg = f"testing principal is unavailable: {name}"
            raise TypeError(msg)
        user_id, tenant_id = source.get("user_id"), source.get("tenant_id")
        if (
            not isinstance(user_id, str)
            or not user_id
            or not isinstance(tenant_id, str)
            or not tenant_id
        ):
            msg = f"testing principal IDs are unavailable: {name}"
            _invalid_fixture(msg)
        principals[name] = {
            "user_id": cast("str", user_id),
            "tenant_id": cast("str", tenant_id),
        }
    return principals


def _build_manifest(namespace: str, principals: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """Build only exact, deterministic identities derived from one run namespace."""
    team_tenant_id = f"{namespace}:team"
    documents = {
        label: str(_fixture_uuid(namespace, f"document:{label}"))
        for label in ("root_team", "root_personal", "cross_tenant")
    }
    chunks = {label: str(_fixture_uuid(namespace, f"chunk:{label}")) for label in documents}
    history_sessions = [
        _fixture_thread_id(namespace, f"history-{index:02d}") for index in range(1, 41)
    ]
    run_threads = {
        label: str(_fixture_uuid(namespace, f"run-thread:{label}"))
        for label in ("cancel", "plan", "review", "retry", "terminal")
    }
    run_message_ids = {
        label: str(_fixture_uuid(namespace, f"run-message:{label}")) for label in run_threads
    }
    return {
        "version": _MANIFEST_VERSION,
        "namespace": namespace,
        "principals": {name: dict(value) for name, value in principals.items()},
        "team_tenant_id": team_tenant_id,
        "created_tenant_ids": [],
        "created_memberships": [],
        "documents": documents,
        "chunks": chunks,
        "history_sessions": history_sessions,
        "run_threads": run_threads,
        "run_message_ids": run_message_ids,
        "object_keys": [],
        "graph_identities": [],
        "source_fixture_id": _FIXTURE_SOURCE_ID,
    }


def _append_history_sessions(manifest: dict[str, Any], total: int) -> list[str]:
    if not 1 <= total <= 100:
        _invalid_fixture("history session target must be between 1 and 100")
    sessions = manifest["history_sessions"]
    if total < len(sessions):
        _invalid_fixture("history session target cannot remove existing fixture identities")
    namespace = str(manifest["namespace"])
    added = [
        _fixture_thread_id(namespace, f"history-{index:02d}")
        for index in range(len(sessions) + 1, total + 1)
    ]
    sessions.extend(added)
    return added


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    path.chmod(0o600)


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != _MANIFEST_VERSION:
        _invalid_fixture("fixture manifest version is unsupported")
    namespace = manifest.get("namespace")
    if not isinstance(namespace, str) or _NAMESPACE_RE.fullmatch(namespace) is None:
        _invalid_fixture("fixture manifest namespace is invalid")
    mapping_fields = ("documents", "run_threads", "run_message_ids")
    if any(not isinstance(manifest.get(name), dict) for name in mapping_fields):
        _invalid_fixture("fixture manifest identities are invalid")
    if not isinstance(manifest.get("history_sessions"), list):
        _invalid_fixture("fixture manifest identities are invalid")
    if manifest.get("object_keys") != [] or manifest.get("graph_identities") != []:
        _invalid_fixture("fixture manifest contains unsupported external identities")
    return manifest


async def _assert_public_revision(engine: Any) -> None:
    from sqlalchemy import text  # noqa: PLC0415 — import only after the environment guard

    async with engine.connect() as connection:
        schema = (await connection.execute(text("SELECT current_schema()"))).scalar_one()
        revisions = (
            (await connection.execute(text("SELECT version_num FROM public.alembic_version")))
            .scalars()
            .all()
        )
    if schema != "public" or revisions != ["0039"]:
        msg = "acceptance fixtures require public at revision 0039"
        raise RuntimeError(msg)


async def _seed(manifest: dict[str, Any], manifest_path: Path) -> dict[str, int]:
    from sqlalchemy.ext.asyncio import async_sessionmaker  # noqa: PLC0415 — import only after guard

    from app.capabilities.retrieval.embeddings import (  # noqa: PLC0415 — deferred behind guard
        CHUNK_EMBEDDING_DIM,
    )
    from app.features.agent_saul.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        ChatMessage,
        ChatSession,
    )
    from app.features.auth.adapters.outbound.postgres.tenancy_repository import (  # noqa: PLC0415 — deferred behind guard
        TenantMembershipRepository,
    )
    from app.features.auth.domain.tenancy import LegalRole  # noqa: PLC0415 — deferred behind guard
    from app.features.documents.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        UnifiedChunk,
        UnifiedDocument,
    )
    from app.platform.db.postgres import init_db  # noqa: PLC0415 — deferred behind guard

    engine, _ = await init_db()
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    namespace = str(manifest["namespace"])
    principals = manifest["principals"]
    team_tenant_id = str(manifest["team_tenant_id"])
    now = datetime.now(UTC)
    try:
        await _assert_public_revision(engine)
        async with session_factory.begin() as session:
            tenant_repo = TenantMembershipRepository(session)
            if await tenant_repo.get_tenant(team_tenant_id) is None:
                manifest["created_tenant_ids"].append(team_tenant_id)
            await tenant_repo.ensure_tenant(team_tenant_id, display_name="AG-UI acceptance tenant")
            team_members = (
                ("root", LegalRole.REVIEWER),
                ("viewer", LegalRole.ANALYST),
            )
            for principal_name, role in team_members:
                user_id = str(principals[principal_name]["user_id"])
                if await tenant_repo.get_membership(team_tenant_id, user_id) is None:
                    manifest["created_memberships"].append([team_tenant_id, user_id])
                await tenant_repo.ensure_membership(
                    team_tenant_id,
                    user_id,
                    legal_roles=(role,),
                    role_revision=1,
                )

            for principal_name in ("root", "viewer", "cross_tenant"):
                principal = principals[principal_name]
                tenant_id = str(principal["tenant_id"])
                user_id = str(principal["user_id"])
                if await tenant_repo.get_tenant(tenant_id) is None:
                    manifest["created_tenant_ids"].append(tenant_id)
                await tenant_repo.ensure_tenant(
                    tenant_id, display_name=f"Registered {principal_name} test tenant"
                )
                # Existing SQL authority is retained. A missing registry-backed row is
                # created with the least role needed for the selected browser journey.
                role = LegalRole.REVIEWER if principal_name == "root" else LegalRole.ANALYST
                if await tenant_repo.get_membership(tenant_id, user_id) is None:
                    manifest["created_memberships"].append([tenant_id, user_id])
                await tenant_repo.ensure_membership(
                    tenant_id,
                    user_id,
                    legal_roles=(role,),
                    role_revision=1,
                )

            docs = manifest["documents"]
            chunks = manifest["chunks"]
            document_specs = (
                ("root_team", principals["root"], team_tenant_id),
                ("root_personal", principals["root"], str(principals["root"]["tenant_id"])),
                (
                    "cross_tenant",
                    principals["cross_tenant"],
                    str(principals["cross_tenant"]["tenant_id"]),
                ),
            )
            for label, principal, tenant_id in document_specs:
                document_id = UUID(str(docs[label]))
                content_hash = hashlib.sha256(
                    f"{namespace}:{label}:{_FIXTURE_TEXT}".encode()
                ).hexdigest()
                session.add(
                    UnifiedDocument(
                        id=document_id,
                        tenant_id=tenant_id,
                        user_id=str(principal["user_id"]),
                        title=f"Synthetic acceptance {label.replace('_', ' ')} document",
                        source_uri=f"corpus://{_FIXTURE_SOURCE_ID}",
                        object_uri=f"synthetic://{namespace}/{document_id}",
                        content_hash=content_hash,
                        document_kind="generic",
                        status="completed",
                        jurisdiction="synthetic",
                        contract_type="acceptance_fixture",
                        parties=[],
                        metadata_={
                            "document_version": 1,
                            "acceptance_namespace": namespace,
                            "source_fixture_id": _FIXTURE_SOURCE_ID,
                            "retrieval_ready": True,
                        },
                        structural_tree={"source_fixture_id": _FIXTURE_SOURCE_ID},
                        extraction_incomplete=False,
                        created_at=now,
                        updated_at=now,
                    )
                )
                session.add(
                    UnifiedChunk(
                        id=UUID(str(chunks[label])),
                        tenant_id=tenant_id,
                        document_id=document_id,
                        user_id=str(principal["user_id"]),
                        document_version=1,
                        contract_index=0,
                        pipeline_version="agui-acceptance-v1",
                        chunk_index=0,
                        chunk_kind="generic",
                        content=_FIXTURE_TEXT,
                        preamble=f"Synthetic corpus fixture {_FIXTURE_SOURCE_ID}.",
                        locus="1",
                        clause_type="acceptance_evidence",
                        page_no=1,
                        embedding=_synthetic_embedding(namespace, label, CHUNK_EMBEDDING_DIM),
                        metadata_={
                            "acceptance_namespace": namespace,
                            "source_fixture_id": _FIXTURE_SOURCE_ID,
                            "evidence_id": str(chunks[label]),
                        },
                        custom_metadata={"acceptance_only": True},
                        quality_warnings=[],
                        graphiti_verified=False,
                        created_at=now,
                        updated_at=now,
                    )
                )

            for index, session_id in enumerate(manifest["history_sessions"], start=1):
                session.add(
                    ChatSession(
                        session_id=str(session_id),
                        user_id=str(principals["root"]["user_id"]),
                        tenant_id=team_tenant_id,
                        document_scope=[str(docs["root_team"])],
                        attention_required=False,
                        interrupt_reason=None,
                        title=f"Acceptance history {index:02d}",
                        extra_metadata={"acceptance_namespace": namespace},
                        schema_version=1,
                        status="completed",
                        turn_count=1,
                        created_at=now - timedelta(minutes=index),
                        updated_at=now - timedelta(minutes=index),
                    )
                )
                for ordinal, (role, kind, content) in enumerate(
                    (
                        ("user", "query", f"Synthetic acceptance history query {index:02d}"),
                        (
                            "assistant",
                            "final_summary",
                            f"Synthetic acceptance history reply {index:02d}",
                        ),
                    )
                ):
                    session.add(
                        ChatMessage(
                            session_id=str(session_id),
                            user_id=str(principals["root"]["user_id"]),
                            role=role,
                            content=content,
                            model="acceptance-fixture",
                            tokens_used=0,
                            extra_metadata={"acceptance_namespace": namespace},
                            turn_seq=1,
                            ordinal=ordinal,
                            kind=kind,
                            source_key=f"{session_id}:{ordinal}",
                            source_checkpoint_id=f"{namespace}:history-checkpoint:{index}",
                            created_at=now - timedelta(minutes=index),
                        )
                    )

            # Fail before commit if any deterministic identity already belonged to
            # another fixture run. The transaction then rolls back without a partial set.
            await session.flush()
            # Persist the exact rows the transaction is about to commit so an abrupt
            # runner exit can still clean this run by explicit identity only.
            _write_manifest(manifest_path, manifest)
        return {
            "documents": len(docs),
            "chunks": len(chunks),
            "history_sessions": len(manifest["history_sessions"]),
            "history_messages": len(manifest["history_sessions"]) * 2,
            "tenant_contexts": 4,
        }
    finally:
        await engine.dispose()


async def _extend_history(manifest_path: Path, total: int) -> dict[str, int]:  # noqa: PLR0914 — explicit fixture transaction state
    from sqlalchemy import select  # noqa: PLC0415 — deferred behind environment guard
    from sqlalchemy.ext.asyncio import async_sessionmaker  # noqa: PLC0415 — import only after guard

    from app.features.agent_saul.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        ChatMessage,
        ChatSession,
    )
    from app.platform.db.postgres import init_db  # noqa: PLC0415 — deferred behind guard

    manifest = _load_manifest(manifest_path)
    added = _append_history_sessions(manifest, total)
    if not added:
        return {"history_sessions": 0, "history_messages": 0}
    _write_manifest(manifest_path, manifest)
    namespace = str(manifest["namespace"])
    root_user_id = str(manifest["principals"]["root"]["user_id"])
    team_tenant_id = str(manifest["team_tenant_id"])
    document_id = str(manifest["documents"]["root_team"])
    now = datetime.now(UTC)
    engine, _ = await init_db()
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    inserted_sessions = 0
    inserted_messages = 0
    try:
        await _assert_public_revision(engine)
        async with session_factory.begin() as session:
            existing = await session.execute(
                select(ChatSession.session_id, ChatSession.extra_metadata).where(
                    ChatSession.session_id.in_(added)
                )
            )
            existing_ids: set[str] = set()
            for session_id, extra_metadata in existing.all():
                metadata = extra_metadata if isinstance(extra_metadata, Mapping) else {}
                if metadata.get("acceptance_namespace") != namespace:
                    _invalid_fixture("history identity is owned by an unrelated fixture")
                existing_ids.add(str(session_id))

            missing = [session_id for session_id in added if session_id not in existing_ids]
            start_index = len(manifest["history_sessions"]) - len(added) + 1
            for session_id in missing:
                index = start_index + added.index(session_id)
                created_at = now - timedelta(minutes=index)
                session.add(
                    ChatSession(
                        session_id=session_id,
                        user_id=root_user_id,
                        tenant_id=team_tenant_id,
                        document_scope=[document_id],
                        attention_required=False,
                        interrupt_reason=None,
                        title=f"Acceptance history {index:02d}",
                        extra_metadata={"acceptance_namespace": namespace},
                        schema_version=1,
                        status="completed",
                        turn_count=1,
                        created_at=created_at,
                        updated_at=created_at,
                    )
                )
                for ordinal, (role, kind, content) in enumerate(
                    (
                        ("user", "query", f"Synthetic acceptance history query {index:02d}"),
                        (
                            "assistant",
                            "final_summary",
                            f"Synthetic acceptance history reply {index:02d}",
                        ),
                    )
                ):
                    session.add(
                        ChatMessage(
                            session_id=session_id,
                            user_id=root_user_id,
                            role=role,
                            content=content,
                            model="acceptance-fixture",
                            tokens_used=0,
                            extra_metadata={"acceptance_namespace": namespace},
                            turn_seq=1,
                            ordinal=ordinal,
                            kind=kind,
                            source_key=f"{session_id}:{ordinal}",
                            source_checkpoint_id=f"{namespace}:history-checkpoint:{index}",
                            created_at=created_at,
                        )
                    )
                    inserted_messages += 1
                inserted_sessions += 1
            await session.flush()
        return {
            "history_sessions": inserted_sessions,
            "history_messages": inserted_messages,
        }
    finally:
        await engine.dispose()


def _redis_lock_keys(manifest: Mapping[str, Any]) -> list[str]:
    from app.features.agent_saul.application.thread_lock import (  # noqa: PLC0415 — deferred behind guard
        lock_key,
    )

    run_threads = manifest["run_threads"]
    message_ids = manifest["run_message_ids"]
    team_tenant_id = str(manifest["team_tenant_id"])
    keys = [lock_key(str(thread_id)) for thread_id in run_threads.values()]
    for label, thread_id in run_threads.items():
        digest = hashlib.sha256(
            f"{team_tenant_id}/{thread_id}/{message_ids[label]}".encode()
        ).hexdigest()
        keys.append(lock_key(f"agui:{digest}"))
    return list(dict.fromkeys(keys))


def _record_browser_run(path: Path, thread_id: str, message_id: str) -> int:
    manifest = _load_manifest(path)
    try:
        thread_uuid = str(UUID(thread_id))
        message_uuid = str(UUID(message_id))
    except ValueError as exc:
        msg = "browser run identity must be a UUID"
        raise ValueError(msg) from exc
    for label, existing_thread_id in manifest["run_threads"].items():
        existing_message_id = manifest["run_message_ids"].get(label)
        if existing_thread_id == thread_uuid and existing_message_id == message_uuid:
            return len(manifest["run_threads"])
        if existing_message_id == message_uuid:
            _invalid_fixture("browser message identity conflicts with the recorded manifest")
    if len(manifest["run_threads"]) >= 32:
        _invalid_fixture("acceptance run limit reached")
    label = f"browser_{len(manifest['run_threads']) - 4:02d}"
    manifest["run_threads"][label] = thread_uuid
    manifest["run_message_ids"][label] = message_uuid
    _write_manifest(path, manifest)
    return len(manifest["run_threads"])


async def _cleanup(manifest: Mapping[str, Any]) -> dict[str, int]:  # noqa: PLR0914 — explicit teardown resources
    from sqlalchemy import delete  # noqa: PLC0415 — import only after the environment guard
    from sqlalchemy.ext.asyncio import async_sessionmaker  # noqa: PLC0415 — import only after guard

    from app.features.agent_saul.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        ChatMessage,
        ChatSession,
    )
    from app.features.auth.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        Tenant,
        TenantMembership,
    )
    from app.features.documents.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        DocumentDeletionGraphIdentity,
        UnifiedChunk,
        UnifiedDocument,
    )
    from app.platform.config import get_settings  # noqa: PLC0415 — deferred behind guard
    from app.platform.db.checkpointer import (  # noqa: PLC0415 — deferred behind guard
        setup_langgraph_checkpointer,
        teardown_langgraph_checkpointer,
    )
    from app.platform.db.postgres import init_db  # noqa: PLC0415 — deferred behind guard
    from app.platform.db.redis import create_redis_client  # noqa: PLC0415 — deferred behind guard

    engine, _ = await init_db()
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    docs = [UUID(str(value)) for value in manifest["documents"].values()]
    run_threads = [str(value) for value in manifest["run_threads"].values()]
    sessions = list(dict.fromkeys([*manifest["history_sessions"], *run_threads]))
    redis_keys = _redis_lock_keys(manifest)
    created_memberships = [tuple(pair) for pair in manifest["created_memberships"]]
    created_tenants = [str(value) for value in manifest["created_tenant_ids"]]
    redis = None
    checkpointer = None
    try:
        await _assert_public_revision(engine)
        redis = create_redis_client(get_settings().REDIS_URL, max_connections=2)
        checkpointer = await setup_langgraph_checkpointer()
        async with session_factory.begin() as session:
            message_result = await session.execute(
                delete(ChatMessage).where(ChatMessage.session_id.in_(sessions))
            )
            history_result = await session.execute(
                delete(ChatSession).where(ChatSession.session_id.in_(sessions))
            )
            chunk_result = await session.execute(
                delete(UnifiedChunk).where(
                    UnifiedChunk.id.in_([UUID(str(x)) for x in manifest["chunks"].values()])
                )
            )
            graph_identity_result = await session.execute(
                delete(DocumentDeletionGraphIdentity).where(
                    DocumentDeletionGraphIdentity.document_id.in_(docs)
                )
            )
            document_result = await session.execute(
                delete(UnifiedDocument).where(UnifiedDocument.id.in_(docs))
            )
            membership_result = 0
            for tenant_id, user_id in created_memberships:
                result = await session.execute(
                    delete(TenantMembership).where(
                        TenantMembership.tenant_id == tenant_id,
                        TenantMembership.user_id == user_id,
                    )
                )
                membership_result += int(result.rowcount or 0)
            tenant_result = await session.execute(
                delete(Tenant).where(Tenant.id.in_(created_tenants))
            )
        for thread_id in run_threads:
            await checkpointer.adelete_thread(thread_id)
        redis_removed = int(await redis.delete(*redis_keys))
        redis_presence = [int(await redis.exists(key)) for key in redis_keys]
        redis_remaining = sum(redis_presence)
        return {
            "documents": int(document_result.rowcount or 0),
            "chunks": int(chunk_result.rowcount or 0),
            "history_sessions": int(history_result.rowcount or 0),
            "history_messages": int(message_result.rowcount or 0),
            "memberships": membership_result,
            "tenants": int(tenant_result.rowcount or 0),
            "graph_identities": int(graph_identity_result.rowcount or 0),
            "checkpoint_threads": len(run_threads),
            "redis_keys_removed": redis_removed,
            "redis_keys_remaining": redis_remaining,
            "object_keys_removed": len(manifest["object_keys"]),
        }
    finally:
        if redis is not None:
            await redis.aclose()
        if checkpointer is not None:
            await teardown_langgraph_checkpointer(checkpointer)
        await engine.dispose()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seed", "cleanup", "extend-history", "track"))
    parser.add_argument("--i-understand-dev-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument("--history-total", type=int, default=40)
    parser.add_argument("--thread-id")
    parser.add_argument("--message-id")
    return parser.parse_args()


async def _run() -> int:
    args = _parse_args()
    # This must stay ahead of dotenv, app settings, and database/Redis imports.
    _guard(os.environ.get("ENVIRONMENT", ""), args.i_understand_dev_only)
    from dotenv import load_dotenv  # noqa: PLC0415 — environment guard precedes app imports

    load_dotenv(".env.development", override=False)
    from loguru import logger  # noqa: PLC0415 — environment guard precedes app imports

    logger.remove()
    logger.disable("app")

    if args.action == "seed":
        if args.manifest.exists():
            _refuse("refused: fixture manifest already exists; clean it first")
        principals = _read_principals(Path(".testing-credentials.json"))
        manifest = _build_manifest(_new_namespace(), principals)
        _write_manifest(args.manifest, manifest)
        try:
            counts = await _seed(manifest, args.manifest)
            _write_manifest(args.manifest, manifest)
        except BaseException:
            # The manifest is private and exact, so failure recovery can remove
            # only this run's rows. Preserve it if cleanup itself fails.
            await _cleanup(manifest)
            args.manifest.unlink(missing_ok=True)
            raise
        _emit_status({"status": "seeded", "namespace": manifest["namespace"], "counts": counts})
        return 0

    if args.action == "extend-history":
        if not args.manifest.exists():
            _refuse("refused: fixture manifest is missing")
        manifest = _load_manifest(args.manifest)
        try:
            counts = await _extend_history(args.manifest, args.history_total)
        except BaseException:
            # _extend_history persists the expanded exact identity list before
            # inserting rows so abrupt failures remain recoverable. Reload it
            # here; the original in-memory manifest would leave those rows behind.
            cleanup_manifest = _load_manifest(args.manifest) if args.manifest.exists() else manifest
            await _cleanup(cleanup_manifest)
            args.manifest.unlink(missing_ok=True)
            raise
        _emit_status(
            {
                "status": "history_extended",
                "namespace": manifest["namespace"],
                "counts": counts,
            }
        )
        return 0

    if args.action == "track":
        if args.thread_id is None or args.message_id is None:
            _refuse("refused: track requires exact thread and message IDs")
        count = _record_browser_run(args.manifest, args.thread_id, args.message_id)
        _emit_status({"status": "tracked", "run_count": count})
        return 0

    manifest = _load_manifest(args.manifest)
    counts = await _cleanup(manifest)
    args.manifest.unlink(missing_ok=True)
    _emit_status({"status": "cleaned", "namespace": manifest["namespace"], "counts": counts})
    return 0


def main() -> None:
    try:
        exit_code = asyncio.run(_run())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — sanitized CLI boundary prevents rows and credentials in output
        _emit_status({"status": "failed", "error_type": type(exc).__name__})
        exit_code = 1
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
