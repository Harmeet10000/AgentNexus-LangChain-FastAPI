"""Re-drive mapped evaluation fixtures through the document worker in-process.

Uses the production worker capability and its event loop. The broker is not
required for the re-drive. Select one or more --source values for bounded runs.
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import text

from app.features.documents.adapters.inbound.worker.capability import (
    get_document_worker_resources,
    run_on_document_worker_loop,
    shutdown_document_worker,
)
from app.features.documents.adapters.outbound.postgres.ingestion_repository import (
    PostgresDocumentIngestionRepository,
)
from app.features.documents.application.commands.upload_document import (
    run_document_ingestion_task,
)
from app.kernel.tenancy import personal_tenant_id

if TYPE_CHECKING:
    from app.features.documents.adapters.inbound.worker.capability import DocumentWorkerResources

REPO = Path(__file__).resolve().parents[3]
_SUCCESSFUL_STATUSES = {"completed", "completed_with_warnings"}


async def reingest_source(
    resources: DocumentWorkerResources,
    *,
    source: str,
    document_id: str,
    user_id: str,
    tenant_id: str,
) -> str:
    async with resources.engine.connect() as conn:
        row = (
            (
                await conn.execute(
                    text(
                        """
                    SELECT status, object_uri,
                           coalesce(metadata_->>'filename', title) AS filename,
                           metadata_->>'content_type' AS content_type,
                           metadata_->>'document_version' AS document_version
                    FROM documents
                    WHERE id::text = :document_id AND tenant_id = :tenant_id AND user_id = :user_id
                    """
                    ),
                    {"document_id": document_id, "tenant_id": tenant_id, "user_id": user_id},
                )
            )
            .mappings()
            .one_or_none()
        )
    if row is None:
        print(f"{source}: missing in evaluation scope; use ingest_corpus.py to rebuild the mapping")
        return "missing"
    if row["status"] in _SUCCESSFUL_STATUSES:
        print(f"{source}: already {row['status']}")
        return str(row["status"])
    result = await run_document_ingestion_task(
        document_id=document_id,
        user_id=user_id,
        tenant_id=tenant_id,
        filename=row["filename"],
        content_type=row["content_type"] or "application/octet-stream",
        object_uri=row["object_uri"],
        document_version=int(row["document_version"] or 1),
        graph=resources.ingestion_graph,
        engine=resources.engine,
        session_local=resources.session_local,
        idempotency=resources.idempotency,
        repository_factory=PostgresDocumentIngestionRepository,
    )
    status = str(result.get("status", "unknown"))
    print(f"{source}: {status} ({result.get('error_code') or 'no error code'})", flush=True)
    return status


def main() -> None:
    mapping = json.loads((REPO / ".live-ingestion-mapping.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=sorted(mapping))
    args = parser.parse_args()
    credentials = json.loads((REPO / ".testing-credentials.json").read_text())
    user_id = credentials["user_id"]
    tenant_id = credentials.get("tenant_id") or personal_tenant_id(user_id)
    try:
        resources = get_document_worker_resources()
        for source in dict.fromkeys(args.source or mapping):
            status = run_on_document_worker_loop(
                lambda source=source: reingest_source(
                    resources,
                    source=source,
                    document_id=mapping[source]["doc_id"],
                    user_id=user_id,
                    tenant_id=tenant_id,
                )
            )
            if status == "quota_exhausted":
                break
    finally:
        shutdown_document_worker()


if __name__ == "__main__":
    main()
