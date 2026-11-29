"""Redis key names for pending role-change revocation state.

Kept in the outbound adapter layer so no application module can own or drift
from the storage keys.
"""

CURSOR_KEY = "auth:session_revocation:cursor"
LEASE_PREFIX = "auth:session_revocation:lease:"
RETRY_PREFIX = "auth:session_revocation:retry:"
RETRY_GC_CURSOR = "auth:session_revocation:retry_gc_cursor"

__all__ = ["CURSOR_KEY", "LEASE_PREFIX", "RETRY_GC_CURSOR", "RETRY_PREFIX"]
