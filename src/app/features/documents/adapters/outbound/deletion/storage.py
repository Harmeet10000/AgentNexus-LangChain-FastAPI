"""Object-storage deletion adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from returns.result import Failure, Success

from app.features.documents.domain.errors import DocumentStorageError

if TYPE_CHECKING:
    from app.features.documents.domain.errors import DocumentResult
    from app.utils.storage import StorageService


class StorageOriginalObjectRemover:
    """Deletes the original artifact behind the document's object URI."""

    def __init__(self, storage: StorageService) -> None:
        self._storage = storage

    async def delete_original(self, *, object_uri: str) -> DocumentResult[int]:
        result = await self._storage.delete_by_uri(uri=object_uri)
        if isinstance(result, Failure):
            failure = result.failure()
            return Failure(
                DocumentStorageError(
                    message="Failed to delete the original object behind the document",
                    details={"object_uri": object_uri, "error": str(failure)},
                    source="storage_original_object_remover",
                )
            )
        return Success(1)


class UnavailableOriginalObjectRemover:
    """Typed refusal when no object store was provisioned."""

    async def delete_original(self, *, object_uri: str) -> DocumentResult[int]:  # noqa: PLR6301
        del object_uri
        return Failure(
            DocumentStorageError(
                message="Object store is unavailable; the original cannot be removed",
                details={"capability": "object_store"},
                source="unavailable_original_object_remover",
            )
        )
