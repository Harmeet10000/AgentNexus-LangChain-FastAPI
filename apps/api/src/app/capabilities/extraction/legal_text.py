"""Pure legal-text structure recovery shared by extraction consumers."""

from __future__ import annotations

import re

_CLAUSE_START_RE = re.compile(
    r"(?i)^\s*(?:section|article|clause|schedule|exhibit|appendix|annex|part|paragraph)\b\s*\S+"
    r"|^\s*\d+(?:\.\d+)*[.)]\s+\S"
    r"|^\s*\([a-z0-9]+\)\s+\S"
)


def is_clause_start(text: str) -> bool:
    """Return whether text opens a numbered or named legal clause."""
    first_line = text.splitlines()[0] if text else ""
    return _CLAUSE_START_RE.match(first_line) is not None


def recover_locus_from_text(text: str) -> str | None:
    """Extract a clause-number locus from text, or None if absent."""
    first_line = text.splitlines()[0] if text else ""
    if _CLAUSE_START_RE.match(first_line) is None:
        return None
    named = re.match(
        r"(?i)^\s*((?:section|article|clause|schedule|exhibit|appendix|annex|part|paragraph)\s+\S+)",
        first_line,
    )
    if named:
        return named.group(1).strip().rstrip(".)")
    numbered = re.match(r"^\s*(\d+(?:\.\d+)*[.)]|\([a-z0-9]+\))", first_line, re.IGNORECASE)
    if numbered:
        return numbered.group(1).strip()
    return None
