import sys
from datetime import UTC, datetime
from itertools import count
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fakeredis.aioredis import FakeRedis

# Break circular/broken imports before any app module loads.
# A MagicMock has no __path__ (dunders are not auto-created), so every
# `from <stubbed root>.<sub> import ...` in src/ needs its own entry — otherwise
# the import machinery reports "'<root>' is not a package". Regenerate with:
#   rg -o 'from (app.mcp|tasks|app\.capabilities\.ai\.langgraph)(\.[\w.]+)? import' src/
sys.modules["app.mcp"] = MagicMock()
sys.modules["app.mcp.client.auth"] = MagicMock()
sys.modules["app.mcp.client.manager"] = MagicMock()
sys.modules["app.mcp.client.settings"] = MagicMock()
sys.modules["app.mcp.common.errors"] = MagicMock()
sys.modules["app.mcp.common.models"] = MagicMock()
sys.modules["app.mcp.lifespan_mcp"] = MagicMock()
sys.modules["app.mcp.mcp"] = MagicMock()
sys.modules["app.mcp.server.factory"] = MagicMock()
sys.modules["app.mcp.server.http"] = MagicMock()
sys.modules["app.mcp.server.middleware"] = MagicMock()
sys.modules["app.mcp.server.tools"] = MagicMock()

# The twenty-one `app.features.search.*` imports that used to sit below this block were **dead**:
# nothing in this file referenced a single one of them, and no test imports symbols from a conftest.
# They are why step 3 of `documents-unified-schema` relocated chunking, fusion and RAG behind
# re-export shims rather than moving them outright — the stated reason being that a missing symbol
# here is a collection error for every test in the repository. That reason was sound in form and
# void in fact: the imports bound names no fixture used. Worth remembering next time a shim is
# justified by an import list — whether the imports are *used* is a different question from whether
# they exist, and only the first one constrains a move.

# `app.capabilities.ai.langgraph` and four of its submodules were stubbed here too. They are
# not any more, and the entries must not come back:
#
#   * The cycles they worked around are gone, severed by 319c698 and 6525c6f. Removing all
#     five leaves the suite at exactly its prior counts, and faster.
#   * The stub made every Band C proof in `ingestion-pipeline-unification` unwritable. A
#     MagicMock has no `__path__`, so `app.capabilities.ai.langgraph.<anything>` raised
#     "is not a package" — and C2, C4, C5, and C6 each require a unit test over
#     `checkpointer.py` or `kb_retry.py`.
#   * It was hiding a live defect. Nothing had ever constructed `IngestionState`, so nobody
#     saw that it could not be constructed at all: `Annotated` sat in a `TYPE_CHECKING`
#     block while a Pydantic field annotation needed it at runtime. Removing the stub
#     surfaced it on the first attempt.
#
# A stub that makes a package unimportable does not isolate a test from that package; it
# removes the package from the suite's reach entirely, and takes its defects out of view
# with it.

_tal_mock = MagicMock()
_tal_mock.TokenAuditLog = MagicMock()
_tal_mock.TokenAuditLog.find_one.return_value = MagicMock()
_tal_mock.TokenAuditLog.find_one.return_value.update = AsyncMock(return_value=None)
_tal_mock.TokenAuditLog.find.return_value = MagicMock()
_tal_mock.TokenAuditLog.find.return_value.update = AsyncMock(return_value=None)
_tal_instance = MagicMock()
_tal_instance.insert = AsyncMock(return_value=None)
_tal_mock.TokenAuditLog.return_value = _tal_instance
sys.modules["app.features.auth.application.token_audit_log"] = _tal_mock

from app.features.auth.adapters.outbound.mongodb.account_repository import (
    RedisRefreshTokenRepository,
    UserRepository,
)
from app.features.auth.application.dto.token_claims import TokenClaims
from app.features.auth.application.service import AuthService
from app.utils import UnauthorizedException


class _TestPasswordHasher:
    def hash(self, password: str) -> str:
        return f"test-password:{password}"

    def verify(self, hashed: str, plain: str) -> bool:
        return hashed == self.hash(plain)

    def needs_rehash(self, _hashed: str) -> bool:
        return False


class _TestOneTimeTokenIssuer:
    def __init__(self) -> None:
        self._sequence = count(1)

    def issue(self) -> str:
        return f"test-one-time-token-{next(self._sequence)}"


class _TestOneTimeTokenDigester:
    def digest(self, token: str) -> str:
        return f"test-digest:{token}"


class _TestTokenCodec:
    def __init__(self) -> None:
        self._sequence = count(1)
        self._claims: dict[str, TokenClaims] = {}

    def store(self, prefix: str, claims: TokenClaims) -> str:
        token = f"test-{prefix}-token-{next(self._sequence)}"
        self._claims[token] = claims
        return token

    def decode(self, token: str) -> TokenClaims:
        return self._claims[token]


class _TestAccessTokenIssuer:
    def __init__(self, codec: _TestTokenCodec) -> None:
        self._codec = codec

    def issue(
        self,
        user_id: str,
        session_id: str,
        role: str,
        permissions: frozenset[str],
        *,
        authz_revision: int = 0,
        expire_minutes: int | None = None,
    ) -> tuple[str, int]:
        token = self._codec.store(
            "access",
            TokenClaims(
                sub=user_id,
                jti=session_id,
                sid=session_id,
                role=role,
                permissions=sorted(permissions),
                token_type="access",
                authz_revision=authz_revision,
                audience="auth",
            ),
        )
        return token, (expire_minutes or 15) * 60


class _TestRefreshTokenIssuer:
    def __init__(self, codec: _TestTokenCodec) -> None:
        self._codec = codec

    def issue(
        self,
        *,
        user_id: str,
        session_id: str,
        device_id: str,
        family_id: str | None = None,
        token_id: str | None = None,
        token_secret: str | None = None,
        generation: int | None = None,
        parent_jti: str | None = None,
        expire_seconds: int | None = None,
        authz_revision: int | None = None,
    ) -> tuple[str, int]:
        token = self._codec.store(
            "refresh",
            TokenClaims(
                sub=user_id,
                jti=token_id or session_id,
                sid=session_id if family_id is not None else None,
                role="user",
                permissions=[],
                token_type="refresh",
                authz_revision=authz_revision,
                device_id=device_id,
                audience="auth",
                family_id=family_id,
                parent_jti=parent_jti,
                refresh_generation=generation,
                refresh_secret=token_secret,
            ),
        )
        return token, expire_seconds or 30 * 24 * 60 * 60


class _TestRefreshTokenDecoder:
    def __init__(self, codec: _TestTokenCodec) -> None:
        self._codec = codec

    def decode(self, token: str) -> TokenClaims:
        try:
            return self._codec.decode(token)
        except KeyError as exc:
            message = "Invalid token"
            raise UnauthorizedException(message) from exc


class _TestRefreshTokenMaterialDeriver:
    def derive(self, family_id: str, generation: int) -> tuple[str, str]:
        return (
            f"test-refresh-id:{family_id}:{generation}",
            f"test-refresh-secret:{family_id}:{generation}",
        )


class _TestOAuthState:
    def sign(self, state: str, provider: str) -> str:
        return f"test-oauth-state:{provider}:{state}"

    def verify(self, signed: str, state: str, provider: str) -> bool:
        return signed == self.sign(state, provider)


class AuthServiceFactory:
    def __call__(
        self,
        account_store: Any,
        token_repo: Any,
        session_factory: Any = None,
        *,
        provisioner: Any = None,
        **overrides: Any,
    ) -> AuthService:
        codec = _TestTokenCodec()
        dependencies: dict[str, Any] = {
            "password_hasher": _TestPasswordHasher(),
            "token_issuer": _TestOneTimeTokenIssuer(),
            "token_digester": _TestOneTimeTokenDigester(),
            "access_token_issuer": _TestAccessTokenIssuer(codec),
            "refresh_token_issuer": _TestRefreshTokenIssuer(codec),
            "refresh_token_material_deriver": _TestRefreshTokenMaterialDeriver(),
            "refresh_token_decoder": _TestRefreshTokenDecoder(codec),
            "oauth_state_signer": _TestOAuthState(),
            "oauth_state_verifier": _TestOAuthState(),
        }
        dependencies.update(overrides)
        return AuthService(
            account_store,
            token_repo,
            session_factory=session_factory,
            provisioner=provisioner,
            **dependencies,
        )


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis(decode_responses=True)


@pytest.fixture
def refresh_token_repo(redis) -> RedisRefreshTokenRepository:
    return RedisRefreshTokenRepository(redis)


@pytest.fixture
def auth_service_factory() -> AuthServiceFactory:
    return AuthServiceFactory()


@pytest.fixture
def auth_service(refresh_token_repo, auth_service_factory: AuthServiceFactory) -> AuthService:
    mock_user_repo = MagicMock(spec=UserRepository)
    return auth_service_factory(mock_user_repo, refresh_token_repo)


@pytest.fixture(autouse=True)
def _crawler_egress_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the crawler worker an inert, valid egress boundary.

    The worker fails closed when no boundary is declared, so every test that
    provisions a browser would otherwise have to declare one. The boundary
    here is inert: the proxy is never contacted and the process environment
    is left untouched, so no other test inherits a proxy.
    """
    from app.features.crawler.adapters.inbound.worker import capabilities as worker_crawler
    from app.features.crawler.adapters.inbound.worker import tasks as worker_crawler_jobs
    from app.features.crawler.adapters.outbound.proxy.preflight import EgressPreflightResult
    from app.features.crawler.application.egress import CrawlerEgressPolicy

    policy = CrawlerEgressPolicy(
        proxy_url="http://crawler-egress-proxy.test:4750",
        public_probe_url="https://example.com/",
        loopback_probe_url="http://127.0.0.1:9/",
        preflight_timeout_seconds=5.0,
        allowed_scheme_ports={"http": (80,), "https": (443,)},
        bypass_destinations=("rabbitmq", "crawler-redis-relay", "localhost", "127.0.0.1", "::1"),
    )

    async def _available(_policy: object) -> EgressPreflightResult:
        return EgressPreflightResult(
            available=True,
            reason="the egress boundary is stubbed for tests",
            public_probe_status=200,
            denial_status=407,
        )

    monkeypatch.setattr(worker_crawler, "_resolve_egress_policy", lambda: policy)
    monkeypatch.setattr(worker_crawler, "run_egress_preflight", _available)
    monkeypatch.setattr(worker_crawler, "_apply_egress_environment", lambda _policy: None)
    monkeypatch.setattr(worker_crawler_jobs, "_resolve_egress_policy", lambda: policy)


def make_mock_user(**kwargs) -> MagicMock:
    from app.features.auth.domain.entities.user import User

    user = MagicMock(spec=User)
    user.id = kwargs.get("id", "507f1f77bcf86cd799439011")
    user.email = kwargs.get("email", "test@example.com")
    user.hashed_password = kwargs.get("hashed_password", "$argon2id$v=19$m=65536,t=3,p=4$abc")
    user.is_active = kwargs.get("is_active", True)
    user.is_verified = kwargs.get("is_verified", True)
    user.role = kwargs.get("role", "user")
    user.full_name = kwargs.get("full_name")
    user.oauth_accounts = []
    user.verification_token_hash = None
    user.reset_token_hash = None
    user.reset_token_expires_at = None
    user.created_at = datetime.now(UTC)
    user.updated_at = datetime.now(UTC)
    return user


# ponytail: fail fast if marker contradicts directory (e.g. requires_db in tests/unit)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        fspath = str(getattr(item, "fspath", ""))
        markers = {m.name for m in item.iter_markers()}
        # requires_db and integration must live under tests/integration
        if "requires_db" in markers and "/tests/unit/" in fspath:
            msg = f"{item.nodeid}: @pytest.mark.requires_db must live under tests/integration, not tests/unit"
            raise pytest.UsageError(msg)
        if "integration" in markers and "/tests/unit/" in fspath:
            msg = f"{item.nodeid}: @pytest.mark.integration must live under tests/integration"
            raise pytest.UsageError(msg)
