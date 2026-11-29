"""Ingest the golden corpus artifacts through the production upload command.

Runs in-process (no HTTP rate limiter, no broker round-trip for the upload
itself — the command still enqueues the real Celery ingestion task on
CloudAMQP, which the local worker processes). Idempotent: content-hash
duplicates return the existing document id, so reruns resume cleanly.

Greptile wave-3 fixes (both findings on the original driver):
- ONE COMMITTED TRANSACTION PER ARTIFACT. ``upload_document()`` only flushes
  the document row and stages the outbox event — the normal HTTP dependency
  supplies the commit, which no script dependency does. The old driver saved
  the mapping while both rows were still uncommitted: workers could not see
  the upload and a later rollback left mapped ids with no document behind
  them. Each artifact now commits BEFORE its mapping entry is written.
- STATUS-AWARE RESUME. Every mapped source used to be skipped, including
  documents whose ingestion later failed, so a rerun after a quota reset
  could not retry them (and deleting the mapping entry would not help:
  ``upload_document()`` returns the existing document without queuing new
  work). Mapped sources now skip only on a SUCCESSFUL terminal status; a
  failed or still-parked document is reported for the explicit re-drive path
  (``reingest_failed_inprocess.py``) instead of being silently skipped.

Reads .testing-credentials.json for the principal.
Writes .live-ingestion-mapping.json: {source_id: {doc_id, status, filename}}.
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING

from returns.result import Failure
from sqlalchemy import text

from app.platform.db.postgres import init_db

if TYPE_CHECKING:
    from typing import Any

REPO = Path(__file__).resolve().parents[3]
CREDS = REPO / ".testing-credentials.json"
MAPPING = REPO / ".live-ingestion-mapping.json"
ARTIFACTS = REPO / "evals" / "corpus" / "artifacts"
# SRC-05/SRC-06 originals are intentionally not in-repo (manifest note) and
# referenced by zero golden rows.
SKIP_SOURCES = {"SRC-05", "SRC-06"}

# Only these statuses mean "the corpus artifact is searchable; skip it".
_SUCCESSFUL_TERMINAL_STATUSES = {"completed", "completed_with_warnings"}

_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown",
    ".html": "text/html",
}


async def _document_status(engine, doc_id: str, *, tenant_id: str, user_id: str) -> str | None:
    """Read the mapped document only inside the evaluation principal's scope."""
    async with engine.connect() as conn:
        row = await conn.execute(
            text(
                "select status from documents "
                "where id = :id and tenant_id = :tenant_id and user_id = :user_id"
            ),
            {"id": doc_id, "tenant_id": tenant_id, "user_id": user_id},
        )
        found = row.first()
        return str(found[0]) if found is not None else None


async def main(artifacts: list[Path]) -> None:
    from app.features.documents.adapters.outbound.postgres.document_repository import (  # noqa: PLC0415
        DocumentRepository,
    )
    from app.features.documents.application.commands.upload_document import (  # noqa: PLC0415
        DocumentCommandService,
    )
    from app.platform.config import get_settings  # noqa: PLC0415
    from app.utils.storage import StorageService  # noqa: PLC0415

    creds = json.loads(CREDS.read_text())
    user_id = creds["user_id"]
    tenant_id = creds.get("tenant_id") or f"personal:{user_id}"
    settings = get_settings()
    mapping: dict[str, dict[str, Any]] = json.loads(MAPPING.read_text()) if MAPPING.exists() else {}

    engine, session_factory = await init_db()
    object_store = StorageService.from_settings(settings=settings)
    try:
        async with session_factory() as session:
            # The command service owns this session for the whole run; the script
            # supplies the commit the HTTP dependency normally supplies.
            service = DocumentCommandService(DocumentRepository(session), object_store)

            print(f"ingesting {len(artifacts)} artifacts as {creds['email']}")
            for artifact in artifacts:
                source_id = artifact.parent.name
                if source_id in mapping and mapping[source_id].get("doc_id"):
                    status = await _document_status(
                        engine, mapping[source_id]["doc_id"], tenant_id=tenant_id, user_id=user_id
                    )
                    if status in _SUCCESSFUL_TERMINAL_STATUSES:
                        print(f"skip {source_id}: already ingested ({status})")
                        continue
                    if status is not None:
                        # Content-hash deduplication returns the existing row without queuing.
                        print(
                            f"retry-needed {source_id}: status={status!r}; "
                            "re-drive with tools/operations/live_measurement/reingest_failed_inprocess.py"
                        )
                        mapping[source_id]["status"] = status
                        continue
                    print(
                        f"{source_id}: old mapping is missing in this evaluation scope; uploading fixture"
                    )
                raw = artifact.read_bytes()
                result = await service.upload_document(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    filename=f"{source_id}{artifact.suffix}",
                    content_type=_CONTENT_TYPES.get(artifact.suffix, "application/octet-stream"),
                    raw_bytes=raw,
                )
                if isinstance(result, Failure):
                    failure = result.failure()
                    print(f"FAIL {source_id}: {getattr(failure, 'message', failure)}")
                    continue
                payload = result.unwrap()
                # Commit THIS artifact's transaction before recording it: an uncommitted
                # mapping entry points at a document no worker can see.
                await session.commit()
                mapping[source_id] = {
                    "doc_id": payload.doc_id,
                    "status": payload.status,
                    "filename": artifact.name,
                    "duplicate": getattr(payload, "duplicate", False),
                }
                MAPPING.write_text(json.dumps(mapping, indent=2))
                print(f"queued+committed {source_id} -> {payload.doc_id} ({payload.status})")
    finally:
        await engine.dispose()
    print(f"mapping written: {MAPPING}")


if __name__ == "__main__":
    available = {
        artifact.parent.name: artifact
        for artifact in sorted(ARTIFACTS.glob("*/original.*"))
        if artifact.parent.name not in SKIP_SOURCES
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=sorted(available))
    args = parser.parse_args()
    sources = dict.fromkeys(args.source or available)
    asyncio.run(main([available[source] for source in sources]))
