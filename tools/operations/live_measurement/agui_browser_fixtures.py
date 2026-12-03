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

import anyio

if TYPE_CHECKING:
    from typing import Any

_NAMESPACE_RE = re.compile(r"agui_accept_[a-z0-9][a-z0-9_-]{0,63}")
_MANIFEST_VERSION = 1
_DEFAULT_MANIFEST = Path(tempfile.gettempdir()) / "agui_browser_fixture_manifest.json"
_CORPUS_METADATA = Path(__file__).resolve().parents[3] / "evals/corpus/acquisition/SYN-01.json"
_CORPUS_ARTIFACT = (
    Path(__file__).resolve().parents[3] / "evals/corpus/artifacts/SYN-01/original.txt"
)
_FIXTURE_SOURCE_ID = "SYN-01"
_FIXTURE_NAMESPACE = "agui_accept_syn_01_v1"
_FIXTURE_TEXT = (
    "Provided that if the Court is satisfied that the applicant was prevented by sufficient cause "
    "from making the application within the said period of three months, it may "
    "entertain the application within a further period of thirty days, but not thereafter."
)
_ID_NAMESPACE = uuid5(NAMESPACE_URL, "langchain-fastapi-production/agui-acceptance/v1")
_GRAPH_EDGE_DELETE_CYPHER = """
MATCH (e:Episodic {
    uuid: $episode_uuid,
    group_id: $group_id,
    source_description: $source_description
})
WITH collect(e) AS episodes
UNWIND episodes AS episode
DETACH DELETE episode
RETURN count(episode) AS deleted
"""
_GRAPH_EPISODE_BY_UUID_CYPHER = """
MATCH (e:Episodic {uuid: $episode_uuid})
RETURN e.group_id AS group_id, e.source_description AS source_description
"""
_GRAPH_IDENTITY_KEYS = frozenset(
    {
        "episode_uuid",
        "group_id",
        "source_description",
    }
)


def _guard(environment: str, acknowledged: bool) -> None:
    """Refuse before importing app settings or opening any client."""
    if environment not in {"development", "test"}:
        _refuse("refused: ENVIRONMENT must be development or test")
    if not acknowledged:
        _refuse("refused: pass --i-understand-dev-only explicitly")


def _refuse(message: str) -> None:
    msg = message
    raise SystemExit(msg)


class _FixtureCollisionError(RuntimeError):
    """A deterministic fixture identity already belongs to an unknown record."""


def _collision(message: str) -> None:
    msg = message
    raise _FixtureCollisionError(msg)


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


def _fixture_namespace(source_id: str = _FIXTURE_SOURCE_ID) -> str:
    """Return the fixed identity namespace registered for the synthetic corpus fixture."""
    if source_id != _FIXTURE_SOURCE_ID:
        _invalid_fixture("acceptance corpus identity is not registered")
    if _NAMESPACE_RE.fullmatch(_FIXTURE_NAMESPACE) is None:
        _invalid_fixture("acceptance namespace is malformed")
    return _FIXTURE_NAMESPACE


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
    registered_source_ids = raw.get("fixtures", {}).get("deterministic_source_ids")
    corpus_metadata = json.loads(_CORPUS_METADATA.read_text(encoding="utf-8"))
    artifact_digest = hashlib.sha256(_CORPUS_ARTIFACT.read_bytes()).hexdigest()
    if (
        not isinstance(registered_source_ids, list)
        or _FIXTURE_SOURCE_ID not in registered_source_ids
        or not all(
            (
                corpus_metadata.get("source_id") == _FIXTURE_SOURCE_ID,
                corpus_metadata.get("source_type") == "synthetic",
                corpus_metadata.get("permission_status") == "synthetic_owned",
                corpus_metadata.get("sha256") == artifact_digest,
            )
        )
    ):
        _invalid_fixture("registered synthetic corpus identity is unavailable or changed")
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
        "application_sessions": [],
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


def _create_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Create the run manifest exclusively; never replace unknown material."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, sort_keys=True, indent=2))
            handle.write("\n")
        path.chmod(0o600)
    except FileExistsError:
        _refuse("refused: fixture manifest already exists; clean it first")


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
    application_sessions = manifest.setdefault("application_sessions", [])
    if not isinstance(application_sessions, list):
        _invalid_fixture("fixture manifest application sessions are invalid")
    try:
        normalized_sessions = [str(UUID(str(value))) for value in application_sessions]
    except ValueError as exc:
        msg = "fixture manifest application session identity is invalid"
        raise ValueError(msg) from exc
    if len(set(normalized_sessions)) != len(normalized_sessions):
        _invalid_fixture("fixture manifest application sessions are duplicated")
    manifest["application_sessions"] = normalized_sessions
    if manifest.get("object_keys") != []:
        _invalid_fixture("fixture manifest contains unsupported external identities")
    graph_identities = manifest.get("graph_identities")
    if not isinstance(graph_identities, list) or len(graph_identities) > 1:
        _invalid_fixture("fixture manifest Graphiti identities are invalid")
    target_fingerprint = manifest.get("graph_target_fingerprint")
    if graph_identities:
        identity = graph_identities[0]
        if (
            not isinstance(identity, dict)
            or frozenset(identity) != _GRAPH_IDENTITY_KEYS
            or any(not isinstance(value, str) or not value for value in identity.values())
            or not isinstance(target_fingerprint, str)
            or re.fullmatch(r"[0-9a-f]{64}", target_fingerprint) is None
        ):
            _invalid_fixture("fixture manifest Graphiti identities are invalid")
    elif target_fingerprint is not None:
        _invalid_fixture("fixture manifest Graphiti target is invalid")
    return manifest


def _graph_target_fingerprint(settings: Any) -> str:
    """Bind a fixture manifest to the configured Neo4j URI and database, without storing them."""
    if settings.ENVIRONMENT != "development" or os.environ.get("ENVIRONMENT") != "development":
        _refuse("refused: Graphiti fixtures require the configured development environment")
    if not settings.NEO4J_URI or not settings.NEO4J_DATABASE:
        _refuse("refused: configured development Graphiti target is incomplete")
    target = f"{settings.NEO4J_URI}\0{settings.NEO4J_DATABASE}"
    return hashlib.sha256(target.encode("utf-8")).hexdigest()


def _graph_edge_spec(manifest: Mapping[str, Any]) -> tuple[Any, dict[str, str]]:  # noqa: PLR0914 — edge payload and storage identity must stay coupled
    """Build the production-shaped typed edge identity for the root team document."""
    from app.capabilities.retrieval.graphiti.grouping import (  # noqa: PLC0415 — guarded CLI path
        build_graphiti_group_id,
    )
    from app.capabilities.retrieval.graphiti.schemas import (  # noqa: PLC0415 — guarded CLI path
        LegalEdgeInput,
        RelationshipType,
    )

    namespace = str(manifest["namespace"])
    tenant_id = str(manifest["team_tenant_id"])
    document_id = str(manifest["documents"]["root_team"])
    user_id = str(manifest["principals"]["root"]["user_id"])
    edge_id = f"{namespace}:root-team:synthetic-edge"
    clause_id = f"{namespace}:root-team:synthetic-clause"
    from_entity = "extension limit"
    to_entity = "a further period of thirty days"
    relationship = RelationshipType.DEFINES.value
    span_start = _FIXTURE_TEXT.index("a further period of thirty days")
    span_end = span_start + len("a further period of thirty days")
    edge = LegalEdgeInput(
        edge_id=edge_id,
        from_entity=from_entity,
        relationship=relationship,
        to_entity=to_entity,
        clause_id=clause_id,
        doc_id=document_id,
        tenant_id=tenant_id,
        document_version=1,
        contract_index=0,
        user_id=user_id,
        thread_id=_fixture_thread_id(namespace, "graph-edge"),
        citation_source=_FIXTURE_SOURCE_ID,
        confidence=1.0,
        char_start=span_start,
        char_end=span_end,
    )
    episode_name = (
        f"edge:{edge.tenant_id}:{edge.doc_id}:v{edge.document_version}:c{edge.contract_index}:"
        f"{edge.clause_id}:{edge.from_entity}:{edge.relationship}:{edge.to_entity}"
        f":{edge.edge_id or ''}"
    )
    episode_uuid = str(uuid5(NAMESPACE_URL, f"agentnexus:{episode_name}"))
    source_description = json.dumps(
        {
            "type": "relationship_edge",
            "doc_id": edge.doc_id,
            "clause_id": edge.clause_id,
            "user_id": edge.user_id,
            "thread_id": edge.thread_id,
            "confidence": edge.confidence,
            "edge_id": edge.edge_id,
            "from_entity": edge.from_entity,
            "relationship": edge.relationship,
            "to_entity": edge.to_entity,
            "contract_index": edge.contract_index,
            "document_version": edge.document_version,
        }
    )
    group_id = build_graphiti_group_id(
        tenant_id=edge.tenant_id,
        document_id=edge.doc_id,
        document_version=edge.document_version,
        contract_index=edge.contract_index,
    )
    return edge, {
        "episode_uuid": episode_uuid,
        "group_id": group_id,
        "source_description": source_description,
    }


async def _write_graph_identity(
    manifest: dict[str, Any], manifest_path: Path, settings: Any
) -> None:
    """Persist only the typed episode record; Graphiti extraction and model clients are bypassed."""
    from graphiti_core.nodes import EpisodeType, EpisodicNode  # noqa: PLC0415 — guarded CLI path

    from app.platform.graph.graphiti import setup_graphiti  # noqa: PLC0415 — guarded CLI path

    target_fingerprint = _graph_target_fingerprint(settings)
    edge, identity = _graph_edge_spec(manifest)
    graphiti = await setup_graphiti(
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USERNAME,
        neo4j_password=settings.NEO4J_PASSWORD.get_secret_value(),
        neo4j_database=settings.NEO4J_DATABASE,
    )
    try:
        existing, _, _ = await graphiti.driver.execute_query(
            _GRAPH_EPISODE_BY_UUID_CYPHER,
            episode_uuid=identity["episode_uuid"],
        )
        if existing:
            _collision("refused: deterministic Graphiti episode identity already exists")
        # Persist the exact identity and target binding before the first graph write so
        # interruption or an ambiguous driver error can be rolled back by exact scope.
        manifest["graph_target_fingerprint"] = target_fingerprint
        manifest["graph_identities"] = [identity]
        _write_manifest(manifest_path, manifest)
        episode_name = (
            f"edge:{edge.tenant_id}:{edge.doc_id}:v{edge.document_version}:c{edge.contract_index}:"
            f"{edge.clause_id}:{edge.from_entity}:{edge.relationship}:{edge.to_entity}"
            f":{edge.edge_id or ''}"
        )
        episode = EpisodicNode(
            uuid=identity["episode_uuid"],
            name=episode_name,
            group_id=identity["group_id"],
            source=EpisodeType.text,
            source_description=identity["source_description"],
            content=edge.to_episode_body(),
            valid_at=datetime.now(UTC),
        )
        # EpisodicNode.save is Graphiti's graph write primitive and performs no extraction,
        # embedding, summarization, or LLM/encoder call.
        await episode.save(graphiti.driver)
        records, _, _ = await graphiti.driver.execute_query(
            _GRAPH_EPISODE_BY_UUID_CYPHER,
            episode_uuid=identity["episode_uuid"],
        )
        if len(records) != 1 or any(
            records[0].get(field) != identity[field] for field in ("group_id", "source_description")
        ):
            _invalid_fixture("Graphiti episode write could not be verified in its exact scope")
    finally:
        await graphiti.close()


def _selected_graphiti_settings(args: argparse.Namespace) -> Any | None:
    if args.include_graphiti_edge and args.graphiti_target != "development":
        _refuse("refused: Graphiti edge seeding requires --graphiti-target development")
    if args.graphiti_target is not None and not args.include_graphiti_edge:
        _refuse("refused: --graphiti-target requires --include-graphiti-edge")
    if not args.include_graphiti_edge:
        return None

    from app.platform.config import get_settings  # noqa: PLC0415 — guarded CLI path

    settings = get_settings()
    # Validate the configured target before any database/fixture write.
    _graph_target_fingerprint(settings)
    return settings


async def _seed_fixture(
    manifest: dict[str, Any], manifest_path: Path, graphiti_settings: Any | None
) -> dict[str, int]:
    if graphiti_settings is not None:
        await _assert_graph_identity_available(manifest, graphiti_settings)
    counts = await _seed(manifest, manifest_path)
    if graphiti_settings is not None:
        await _write_graph_identity(manifest, manifest_path, graphiti_settings)
        counts["graph_edges"] = 1
    return counts


async def _assert_graph_identity_available(manifest: Mapping[str, Any], settings: Any) -> None:
    """Check the exact Graphiti identity before any SQL fixture writes."""
    from app.platform.graph.graphiti import setup_graphiti  # noqa: PLC0415 — guarded CLI path

    _graph_target_fingerprint(settings)
    _, identity = _graph_edge_spec(manifest)
    graphiti = await setup_graphiti(
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USERNAME,
        neo4j_password=settings.NEO4J_PASSWORD.get_secret_value(),
        neo4j_database=settings.NEO4J_DATABASE,
    )
    try:
        existing, _, _ = await graphiti.driver.execute_query(
            _GRAPH_EPISODE_BY_UUID_CYPHER,
            episode_uuid=identity["episode_uuid"],
        )
        if existing:
            _collision("refused: deterministic Graphiti episode identity already exists")
    finally:
        await graphiti.close()


async def _cleanup_graph_identities(manifest: Mapping[str, Any], settings: Any) -> int:
    graph_identities = manifest["graph_identities"]
    if not graph_identities:
        return 0
    if _graph_target_fingerprint(settings) != manifest.get("graph_target_fingerprint"):
        _refuse("refused: configured Graphiti target differs from the seeded development target")
    _, expected_identity = _graph_edge_spec(manifest)
    if graph_identities != [expected_identity]:
        _invalid_fixture(
            "fixture manifest Graphiti identity does not match its namespace and scope"
        )

    from app.platform.graph.graphiti import setup_graphiti  # noqa: PLC0415 — guarded CLI path

    graphiti = await setup_graphiti(
        neo4j_uri=settings.NEO4J_URI,
        neo4j_user=settings.NEO4J_USERNAME,
        neo4j_password=settings.NEO4J_PASSWORD.get_secret_value(),
        neo4j_database=settings.NEO4J_DATABASE,
    )
    identity = expected_identity
    try:
        deleted, _, _ = await graphiti.driver.execute_query(
            _GRAPH_EDGE_DELETE_CYPHER,
            episode_uuid=identity["episode_uuid"],
            group_id=identity["group_id"],
            source_description=identity["source_description"],
        )
        remaining, _, _ = await graphiti.driver.execute_query(
            _GRAPH_EPISODE_BY_UUID_CYPHER,
            episode_uuid=identity["episode_uuid"],
        )
        if remaining:
            _invalid_fixture("exact Graphiti episode cleanup left an episode identity behind")
        return int(deleted[0]["deleted"]) if deleted else 0
    finally:
        await graphiti.close()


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


async def _assert_sql_fixture_ids_absent(
    session: Any, manifest: Mapping[str, Any], tenant_repo: Any
) -> None:
    from sqlalchemy import select  # noqa: PLC0415 — deferred until after environment guard

    from app.features.agent_saul.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        ChatMessage,
        ChatSession,
    )
    from app.features.documents.adapters.outbound.postgres.models import (  # noqa: PLC0415 — deferred behind guard
        UnifiedChunk,
        UnifiedDocument,
    )

    team_tenant_id = str(manifest["team_tenant_id"])
    if await tenant_repo.get_tenant(team_tenant_id) is not None:
        _collision("refused: deterministic fixture tenant identity already exists")

    document_ids = [UUID(value) for value in manifest["documents"].values()]
    chunk_ids = [UUID(value) for value in manifest["chunks"].values()]
    history_sessions = manifest["history_sessions"]
    collisions = (
        await session.execute(
            select(UnifiedDocument.id).where(UnifiedDocument.id.in_(document_ids))
        )
    ).all()
    chunk_collisions = (
        await session.execute(select(UnifiedChunk.id).where(UnifiedChunk.id.in_(chunk_ids)))
    ).all()
    session_collisions = (
        await session.execute(
            select(ChatSession.session_id).where(ChatSession.session_id.in_(history_sessions))
        )
    ).all()
    message_collisions = (
        await session.execute(
            select(ChatMessage.session_id)
            .where(ChatMessage.session_id.in_(history_sessions))
            .limit(1)
        )
    ).all()
    if collisions or chunk_collisions or session_collisions or message_collisions:
        _collision("refused: deterministic fixture row identity already exists")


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
            await _assert_sql_fixture_ids_absent(session, manifest, tenant_repo)
            docs = manifest["documents"]
            chunks = manifest["chunks"]
            manifest["created_tenant_ids"].append(team_tenant_id)
            await tenant_repo.ensure_tenant(team_tenant_id, display_name="AG-UI acceptance tenant")
            team_members = (
                ("root", LegalRole.REVIEWER),
                ("viewer", LegalRole.ANALYST),
            )
            for principal_name, role in team_members:
                user_id = str(principals[principal_name]["user_id"])
                manifest["created_memberships"].append([team_tenant_id, user_id])
                await tenant_repo.ensure_membership(
                    team_tenant_id, user_id, legal_roles=(role,), role_revision=1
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


def _record_application_session(path: Path, session_id: str) -> int:
    """Record an exact session identity returned by the guarded local API."""
    manifest = _load_manifest(path)
    try:
        session_uuid = str(UUID(session_id))
    except ValueError as exc:
        msg = "application session identity must be a UUID"
        raise ValueError(msg) from exc
    sessions = manifest["application_sessions"]
    if session_uuid not in sessions:
        sessions.append(session_uuid)
        _write_manifest(path, manifest)
    return len(sessions)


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
    sessions = list(
        dict.fromkeys(
            [*manifest["history_sessions"], *manifest["application_sessions"], *run_threads]
        )
    )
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
        graph_edges_removed = await _cleanup_graph_identities(manifest, get_settings())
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
            "graph_edges_removed": graph_edges_removed,
            "graph_edges_remaining": 0,
        }
    finally:
        if redis is not None:
            await redis.aclose()
        if checkpointer is not None:
            await teardown_langgraph_checkpointer(checkpointer)
        await engine.dispose()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("seed", "cleanup", "extend-history", "track", "track-session")
    )
    parser.add_argument("--i-understand-dev-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument("--history-total", type=int, default=40)
    parser.add_argument("--thread-id")
    parser.add_argument("--message-id")
    parser.add_argument("--session-id")
    parser.add_argument(
        "--include-graphiti-edge",
        action="store_true",
        help="also seed one exact typed Graphiti edge in the configured development target",
    )
    parser.add_argument(
        "--graphiti-target",
        choices=("development",),
        help="explicitly select the user-approved development Graphiti target",
    )
    return parser.parse_args()


async def _seed_with_cleanup(
    manifest: dict[str, Any], manifest_path: Path, graphiti_settings: Any | None
) -> dict[str, int]:
    _create_manifest(manifest_path, manifest)
    try:
        counts = await _seed_fixture(manifest, manifest_path, graphiti_settings)
        _write_manifest(manifest_path, manifest)
    except _FixtureCollisionError:
        # A collision proves the deterministic ID is not ours. Remove only the
        # manifest created for this failed attempt; never run fixture cleanup.
        await anyio.Path(str(manifest_path)).unlink(missing_ok=True)
        raise
    except BaseException:
        # The manifest is private and exact, so failure recovery can remove
        # only this run's rows. Preserve it if cleanup itself fails.
        await _cleanup(manifest)
        await anyio.Path(str(manifest_path)).unlink(missing_ok=True)
        raise
    else:
        return counts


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
        manifest = _build_manifest(_fixture_namespace(), principals)
        graphiti_settings = _selected_graphiti_settings(args)
        counts = await _seed_with_cleanup(manifest, args.manifest, graphiti_settings)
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

    if args.action == "track-session":
        if args.session_id is None:
            _refuse("refused: track-session requires an exact API-generated session ID")
        count = _record_application_session(args.manifest, args.session_id)
        _emit_status({"status": "tracked", "application_session_count": count})
        return 0

    manifest = _load_manifest(args.manifest)
    if manifest["graph_identities"] and args.graphiti_target != "development":
        _refuse("refused: Graphiti cleanup requires --graphiti-target development")
    if args.graphiti_target is not None and not manifest["graph_identities"]:
        _refuse("refused: manifest has no Graphiti identity to clean")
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
