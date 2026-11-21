"""Legal vocabulary owned by the Agent Saul domain."""

from enum import StrEnum


class RelationshipType(StrEnum):
    """Closed vocabulary for legal relationships in Agent Saul state."""

    INDEMNIFIES = "indemnifies"
    TRIGGERED_BY = "triggered_by"
    OVERRIDDEN_BY = "overridden_by"
    DEADLINE = "deadline"
    RESTRICTS = "restricts"
    OBLIGES = "obliges"
    DEFINES = "defines"
    SUPERSEDES = "supersedes"
    REFERENCES = "references"
