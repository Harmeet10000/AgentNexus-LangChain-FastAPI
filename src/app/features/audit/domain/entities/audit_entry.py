"""Framework-free audit entry entity."""

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from app.kernel.clock import utc_now
from app.kernel.ids import new_uuid


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """The append-only audit record exchanged between use cases and ports."""

    entity_type: str
    entity_id: str
    action: str
    user_id: str | None = None
    ip_address: str | None = None
    user_agent: str | None = None
    changes: dict[str, object] = field(default_factory=dict)
    metadata_: dict[str, object] = field(default_factory=dict)
    id: UUID = field(default_factory=new_uuid)
    created_at: datetime = field(default_factory=utc_now)
