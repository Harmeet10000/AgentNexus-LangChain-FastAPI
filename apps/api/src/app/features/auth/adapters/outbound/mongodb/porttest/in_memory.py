"""Hermetic account-store implementation backing the port contract suite.

The in-memory adapter lives beside the Mongo adapter it mirrors; the contract
suite imports it from here so both implementations share one sequence.
"""

from app.features.auth.adapters.outbound.mongodb.user_store import InMemoryAuthAccountStore

__all__ = ["InMemoryAuthAccountStore"]
