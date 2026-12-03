"""Profile slice composition descriptor and request-scoped wiring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.platform.module import Module

if TYPE_CHECKING:
    from typing import Any

    from returns.result import Result

    from app.features.profile.application.ports.profile import AvatarStorage


@dataclass(frozen=True, slots=True)
class ProfileApplication:
    """The two use-case entry points composed for one request."""

    queries: Any
    commands: Any


async def build_profile_application(request: Any) -> ProfileApplication:
    """Compose profile adapters from the process state when HTTP needs them."""
    state = request.app.state  # type: ignore[attr-defined]
    db = getattr(state, "db", None)
    if db is None:
        from app.utils import (  # noqa: PLC0415 — descriptor discovery must avoid the HTTP exception stack
            ServiceUnavailableException,
        )

        message = "User database is unavailable"
        raise ServiceUnavailableException(message)

    redis = getattr(state, "redis", None)
    if redis is None:
        from app.utils import (  # noqa: PLC0415 — descriptor discovery must avoid the HTTP exception stack
            ServiceUnavailableException,
        )

        message = "Session store is unavailable"
        raise ServiceUnavailableException(message)

    from app.features.profile.adapters.outbound.auth.credentials import (  # noqa: PLC0415 — bind auth adapters only when composing the HTTP application
        AuthCredentialGateway,
    )
    from app.features.profile.adapters.outbound.mongodb.repository import (  # noqa: PLC0415 — descriptor discovery must avoid MongoDB adapters
        MongoProfileRepository,
    )
    from app.features.profile.application.commands.update_profile import (  # noqa: PLC0415 — compose the update handler only for profile HTTP requests
        UpdateProfileCommandHandler,
    )
    from app.features.profile.application.queries.get_profile import (  # noqa: PLC0415 — compose the query handler only for profile HTTP requests
        GetProfileQueryHandler,
    )
    from app.platform.observability.logging import (  # noqa: PLC0415 — descriptor discovery must avoid process logging initialization
        logger,
    )
    from app.utils.storage import (  # noqa: PLC0415 — descriptor discovery must avoid the storage service import graph
        uri_to_location,
    )

    auth = getattr(state, "profile_auth", None)
    if auth is None:
        from app.utils import (  # noqa: PLC0415 — descriptor discovery must avoid the HTTP exception stack
            ServiceUnavailableException,
        )

        message = "Auth collaborators are unavailable"
        raise ServiceUnavailableException(message)

    account_store = auth.account_store
    token_repo = auth.session_port
    password_hasher = auth.password_hasher
    storage = getattr(state, "object_store", None)

    class _AvatarStorage:
        bucket: str

        def __init__(self, service: Any) -> None:
            self._service = service
            self.bucket = service.bucket

        @staticmethod
        def uri_to_location(uri: str) -> Result[Any, Any]:
            return uri_to_location(uri)

        async def put_object(
            self,
            *,
            key: str,
            data: bytes,
            content_type: str,
            metadata: dict[str, str],
        ) -> Result[str, Any]:
            return await self._service.put_object(
                key=key, data=data, content_type=content_type, metadata=metadata
            )

        async def delete_object(self, *, key: str) -> Result[None, Any]:
            return await self._service.delete_object(key=key)

        async def get_signed_get_url(self, *, key: str) -> Result[str, Any]:
            return await self._service.get_signed_get_url(key=key)

    repository = MongoProfileRepository(account_store)
    storage_port: AvatarStorage | None = _AvatarStorage(storage) if storage is not None else None
    queries = GetProfileQueryHandler(repository, storage=storage_port)
    commands = UpdateProfileCommandHandler(
        repository,
        credentials=AuthCredentialGateway(account_store, token_repo, password_hasher),
        storage=storage_port,
        logger=logger,
    )
    return ProfileApplication(queries=queries, commands=commands)


def build_router() -> tuple[object, ...]:
    """Build only the HTTP surface when an API composition root asks for it."""
    from app.features.profile.adapters.inbound.http.router import (  # noqa: PLC0415 — only the API process loads the FastAPI profile routers
        router,
    )

    return (router,)


MODULE = Module(name="profile", routes=(build_router,))
