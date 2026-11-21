"""Document classification and segmentation helpers for the unified pipeline."""

from __future__ import annotations

import re
from typing import NamedTuple

import asyncer
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel
from pydantic import BaseModel, ConfigDict, Field

from app.capabilities.extraction.docling import IngestionConfig
from app.capabilities.extraction.docling.chunker import (
    DEFAULT_TOKENIZER_MODEL_ID,
    create_hybrid_chunker,
    get_tokenizer,
)
from app.capabilities.retrieval.chunk_policy import resolve_chunk_policy


class QualityWarning(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    code: str
    message: str
    severity: str


class ClassifiedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_kind: str
    jurisdiction: str | None = None
    contract_type: str | None = None
    parties: list[str] = Field(default_factory=list)
    metadata_: dict[str, object] = Field(default_factory=dict)
    graphiti_required: bool = False
    warnings: list[QualityWarning] = Field(default_factory=list)


class PreparedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_index: int
    chunk_kind: str
    content: str
    preamble: str = ""
    document_version: int = 1
    contract_index: int | None = None
    locus: str | None = None
    clause_type: str | None = None
    page_no: int = 0
    source_start_char: int | None = Field(default=None, ge=0)
    source_end_char: int | None = Field(default=None, ge=0)
    metadata_: dict[str, object] = Field(default_factory=dict)
    custom_metadata: dict[str, object] = Field(default_factory=dict)
    quality_warnings: list[QualityWarning] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    markdown: str
    page_count: int
    tables: list[str] = Field(default_factory=list)
    structural_tree: dict[str, object] = Field(default_factory=dict)
    # OCR fidelity signals from the docling conversion result.  ``None`` means
    # the parser could not measure the signal (non-PDF formats, test doubles,
    # or a converter that reported no confidence) — never a fabricated value.
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    # Fraction of pages that contributed at least one text item.  A scanned
    # page with no text layer contributes nothing, so this doubles as a
    # text-layer coverage measure.
    ocr_source_coverage_ratio: float | None = Field(default=None, ge=0.0, le=1.0)


class ContractBoundary(BaseModel):
    """A source-backed contract slice established before legal extraction.

    Character offsets are offsets into ``ParsedDocument.markdown``.  They are
    intentionally persisted as provenance metadata rather than inferred from
    chunk order; this keeps a later chunker change from changing contract
    identity or silently moving a citation across a boundary.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_index: int = Field(ge=0)
    markdown: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    start_page: int | None = Field(default=None, ge=1)
    end_page: int | None = Field(default=None, ge=1)


class ContractBoundaryResult(BaseModel):
    """Boundary discovery result; ambiguity is explicit and fail-closed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    boundaries: list[ContractBoundary] = Field(default_factory=list)
    warnings: list[QualityWarning] = Field(default_factory=list)
    ambiguous: bool = False


def classify_document(*, markdown: str, filename: str) -> ClassifiedDocument:
    lowered = f"{filename}\n{markdown[:12000]}".lower()
    parties = _extract_parties(markdown)
    jurisdiction = _extract_jurisdiction(markdown)
    contract_type = _extract_contract_type(lowered)
    if _looks_like_policy(lowered):
        return ClassifiedDocument(
            document_kind="legal_policy",
            jurisdiction=jurisdiction,
            contract_type=contract_type,
            parties=parties,
            metadata_={"jurisdiction": jurisdiction, "contract_type": contract_type},
            graphiti_required=True,
        )
    if _looks_like_contract(lowered):
        return ClassifiedDocument(
            document_kind="legal_contract",
            jurisdiction=jurisdiction,
            contract_type=contract_type,
            parties=parties,
            metadata_={"jurisdiction": jurisdiction, "contract_type": contract_type},
            graphiti_required=True,
        )
    return ClassifiedDocument(document_kind="generic", parties=parties)


_CONTRACT_HEADING_RE = re.compile(
    r"^\s*(?:\#+\s*)?(?=.*\b(?:agreement|contract)\b).*$",
    re.IGNORECASE,
)
# Parenthesized/bracketed qualifiers ("(Tenant A)", "(FIT-OUT OF UNIT 401)")
# are stripped before the ALL-CAPS heading test; a mixed-case parenthesis must
# not hide an otherwise uppercase contract part heading.
_PARENTHETICAL_STRIP_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_CONTRACT_OPENING_RE = re.compile(
    r"^\s*this\s+(?:master\s+services|professional\s+services|non[- ]disclosure|employment|lease|data\s+processing)?\s*(?:agreement|contract)\b",
    re.IGNORECASE,
)


def establish_contract_boundaries(*, markdown: str, page_count: int = 0) -> ContractBoundaryResult:
    """Find high-confidence source markers for independently signed contracts.

    This is deliberately conservative.  A phrase such as ``this agreement``
    inside a clause is not a boundary.  We only split on a legal title heading
    or a line-opening ``THIS ... AGREEMENT/CONTRACT`` marker separated from the
    prior material.  If markers are contradictory or produce an empty slice,
    the whole file is returned with a typed warning so callers cannot publish
    mixed metadata as authoritative.
    """
    del page_count
    if not markdown.strip():
        return ContractBoundaryResult(
            boundaries=[ContractBoundary(contract_index=0, markdown="", start_char=0, end_char=0)]
        )
    starts: list[int] = []
    lines = markdown.splitlines(keepends=True)
    offset = 0
    for line in lines:
        stripped = line.strip()
        # Real heading markers only (# or ALL-CAPS). The former length arm
        # (<=120 chars) treated ordinary clauses containing "contract" as
        # boundaries — severing Governing-Law clauses from their bodies
        # (red-team finding, notes/phase8-eval-ci-redteam.md). The uppercase
        # test ignores parenthesized qualifiers so a genuine part heading such
        # as "PART 1 — BASE WORKS CONTRACT (Tenant A)" is not defeated by the
        # mixed-case parenthesis (SYN-02 boundary-identity finding, same note).
        is_heading = bool(_CONTRACT_HEADING_RE.match(stripped)) and (
            line.lstrip().startswith("#")
            or line.isupper()
            or _PARENTHETICAL_STRIP_RE.sub(" ", line).isupper()
        )
        # The opening regex anchors a line-initial THIS...AGREEMENT/CONTRACT
        # marker (case-insensitive by design — real contracts open with mixed-
        # case "THIS ... is signed on ..." lines), so no case/heading qualifier
        # is applied here; only is_heading carries the heading-marker guard.
        is_opening = bool(_CONTRACT_OPENING_RE.match(stripped))
        if is_heading or is_opening:
            starts.append(offset)
        offset += len(line)
    starts = sorted(set(starts))
    # A single deep marker is indistinguishable from a stray mention, so the
    # file stays one contract (conservative). With MULTIPLE markers the first
    # one is a real contract start whose preceding title page belongs to it —
    # collapsing to one boundary here destroyed contract identity for genuine
    # multi-contract files whose front matter pushes the first marker past the
    # window (SYN-02 boundary-identity finding, notes/phase8-eval-ci-redteam.md).
    if not starts or (len(starts) == 1 and starts[0] > min(200, len(markdown))):
        starts = [0]
    elif starts[0] > 0:
        # A title page before the first contract belongs to that contract; do
        # not manufacture a metadata-bearing preamble contract.
        starts[0] = 0

    boundaries: list[ContractBoundary] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(markdown)
        fragment = markdown[start:end].strip()
        if not fragment:
            return ContractBoundaryResult(
                boundaries=[
                    ContractBoundary(
                        contract_index=0,
                        markdown=markdown,
                        start_char=0,
                        end_char=len(markdown),
                    )
                ],
                warnings=[
                    QualityWarning(
                        stage="contract_boundaries",
                        code="MULTI_CONTRACT_BOUNDARY_AMBIGUOUS",
                        message="Contract markers did not produce non-empty source slices.",
                        severity="warning",
                    )
                ],
                ambiguous=True,
            )
        boundaries.append(
            ContractBoundary(
                contract_index=index,
                markdown=fragment,
                start_char=start,
                end_char=end,
                start_page=None,
                end_page=None,
            )
        )
    if len(boundaries) <= 1:
        boundaries[0] = boundaries[0].model_copy(update={"contract_index": 0})
        return ContractBoundaryResult(boundaries=boundaries)
    return ContractBoundaryResult(boundaries=boundaries)


async def segment_chunks(
    *,
    parsed: ParsedDocument,
    classified: ClassifiedDocument,
) -> tuple[list[PreparedChunk], list[QualityWarning]]:
    # One structure-aware path for every document kind: the markdown is lifted
    # into a real document structure (headings + clause-bounded sections) and
    # the Docling HybridChunker decides chunk boundaries by token budget with
    # peer merging — never by blank-line pattern matching, and never truncated
    # to a fixed prefix. Legal documents additionally get clause typing; the
    # chunking itself is identical.
    return await _segment_hybrid_chunks(parsed=parsed, classified=classified)


class _StructuredItem(NamedTuple):
    kind: str  # "heading" or "text"
    text: str
    level: int = 1


class _HybridChunk(NamedTuple):
    text: str
    heading_path: tuple[str, ...]


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

# A paragraph that opens a new clause section. Numbered references (`12.`,
# `12.3)`, `(a)`) and named references (`Section 12`, `ARTICLE III`) start a
# section; anything else continues the current one. Deliberately textual rather
# than semantic: a missed marker merges two clauses into one section (still
# chunked, still typed), while an over-eager marker only splits a section the
# chunker's peer merging can rejoin.
_CLAUSE_START_RE = re.compile(
    r"(?i)^\s*(?:section|article|clause|schedule|exhibit|appendix|annex|part|paragraph)\b\s*\S+"
    r"|^\s*\d+(?:\.\d+)*[.)]\s+\S"
    r"|^\s*\([a-z0-9]+\)\s+\S"
)


def _structure_markdown(markdown: str) -> list[_StructuredItem]:
    """Lift markdown into heading + section items (cheap string ops, inline).

    Blank lines separate *paragraphs* — the atomic items below — but they never
    decide chunk boundaries; the chunker does that by token budget. Paragraphs
    group into one section until a heading or a clause start opens the next, so
    a multi-paragraph clause that fits the budget stays one atomic item and can
    never be split mid-clause by a merge.
    """
    items: list[_StructuredItem] = []
    paragraph_lines: list[str] = []

    def _flush_section() -> None:
        paragraph = "\n".join(paragraph_lines).strip()
        paragraph_lines.clear()
        if not paragraph:
            return
        if items and items[-1].kind == "text" and not _is_clause_start(paragraph):
            merged = f"{items[-1].text}\n\n{paragraph}"
            items[-1] = _StructuredItem(kind="text", text=merged)
        else:
            items.append(_StructuredItem(kind="text", text=paragraph))

    for line in markdown.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            _flush_section()
            items.append(
                _StructuredItem(
                    kind="heading", text=heading.group(2).strip(), level=len(heading.group(1))
                )
            )
            continue
        if not line.strip():
            _flush_section()
            continue
        paragraph_lines.append(line.rstrip())
    _flush_section()
    return [item for item in items if item.text]


def _is_clause_start(paragraph: str) -> bool:
    first_line = paragraph.splitlines()[0] if paragraph else ""
    return _CLAUSE_START_RE.match(first_line) is not None


def _recover_locus(text: str) -> str | None:
    """Extract a clause-number locus from the opening of ``text``, or None."""
    first_line = text.splitlines()[0] if text else ""
    # Gate on the shared clause-start pattern so recovery and structure
    # detection cannot drift apart.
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


def recover_locus_from_text(text: str) -> str | None:
    """Public: extract a clause-number locus from text, or None if absent."""
    return _recover_locus(text)


def recover_clause_numbering(chunks: list[PreparedChunk]) -> list[PreparedChunk]:
    """Fill ``locus`` from inline clause numbering when layout missed it.

    Pure: reuses ``_CLAUSE_START_RE``. Chunks with no recoverable number keep an
    absent locus rather than a synthesised value.
    """
    recovered: list[PreparedChunk] = []
    for chunk in chunks:
        if chunk.locus is not None:
            recovered.append(chunk)
            continue
        locus = recover_locus_from_text(chunk.content)
        recovered.append(chunk if locus is None else chunk.model_copy(update={"locus": locus}))
    return recovered


def _run_hybrid_chunker_sync(
    *, title: str, items: list[_StructuredItem], max_tokens: int
) -> list[_HybridChunk]:
    """Build the structured document and chunk it (sync; callers offload).

    The tokenizer is the cached process-wide counter, so repeated chunking pays
    no reload; the chunker merges undersized peer sections within the token
    bound and carries each chunk's heading path in its metadata.
    """
    document = DoclingDocument(name=(title or "document")[:255])
    for item in items:
        if item.kind == "heading":
            document.add_heading(text=item.text, level=min(max(item.level, 1), 6))
        else:
            document.add_text(label=DocItemLabel.TEXT, text=item.text)
    chunker = create_hybrid_chunker(get_tokenizer(), IngestionConfig(max_tokens=max_tokens))
    chunks: list[_HybridChunk] = []
    for chunk in chunker.chunk(dl_doc=document):
        text = chunk.text.strip()
        if not text:
            continue
        # `meta` is typed as the chunker base metadata, which declares no
        # headings — read structurally rather than suppressing the checker.
        headings: tuple[str, ...] = tuple(getattr(chunk.meta, "headings", None) or ())
        chunks.append(_HybridChunk(text=text, heading_path=headings))
    return chunks


async def _segment_hybrid_chunks(
    *,
    parsed: ParsedDocument,
    classified: ClassifiedDocument,
) -> tuple[list[PreparedChunk], list[QualityWarning]]:
    policy = resolve_chunk_policy(classified.document_kind)
    items = _structure_markdown(parsed.markdown)
    warnings: list[QualityWarning] = []
    if len([item for item in items if item.kind == "text"]) <= 1:
        warnings.append(
            QualityWarning(
                stage="segment_chunks",
                code="DEGENERATE_PARSE",
                message=(
                    f"Structure-aware segmentation saw one section or none in '{parsed.title}'."
                ),
                severity="warning",
            )
        )
    try:
        hybrid_chunks = await asyncer.asyncify(_run_hybrid_chunker_sync)(
            title=parsed.title, items=items, max_tokens=policy.max_tokens
        )
    except Exception as exc:  # noqa: BLE001 — chunking must degrade, not fail ingestion
        exc.add_note("operation=hybrid_chunk")
        warnings.append(
            QualityWarning(
                stage="segment_chunks",
                code="HYBRID_CHUNKER_FALLBACK",
                message=(
                    "Structure-aware chunking failed "
                    f"({type(exc).__name__}); emitted atomic sections instead."
                ),
                severity="warning",
            )
        )
        hybrid_chunks = [
            _HybridChunk(text=item.text, heading_path=()) for item in items if item.kind == "text"
        ]
    chunks: list[PreparedChunk] = []
    for index, hybrid_chunk in enumerate(hybrid_chunks):
        clause_type = _infer_clause_type(hybrid_chunk.text)
        preamble = _build_preamble(classified=classified, clause_type=clause_type)
        heading_path = " / ".join(hybrid_chunk.heading_path)
        if heading_path:
            preamble = f"{preamble} Section path: {heading_path}."
        chunks.append(
            PreparedChunk(
                chunk_index=index,
                chunk_kind=classified.document_kind,
                content=hybrid_chunk.text,
                preamble=preamble,
                clause_type=clause_type,
                metadata_={
                    "jurisdiction": classified.jurisdiction,
                    "contract_type": classified.contract_type,
                    "parties": classified.parties,
                    "heading_path": list(hybrid_chunk.heading_path),
                    "tokenizer": DEFAULT_TOKENIZER_MODEL_ID,
                    "chunk_policy": policy.name,
                },
                custom_metadata={"source": "hybrid"},
                quality_warnings=warnings.copy() if warnings else [],
            )
        )
    return recover_clause_numbering(chunks), warnings


def _looks_like_contract(text: str) -> bool:
    keywords = ("agreement", "party", "parties", "governing law", "termination", "indemn")
    return sum(keyword in text for keyword in keywords) >= 2


def _looks_like_policy(text: str) -> bool:
    keywords = ("privacy policy", "terms of service", "data retention", "cookie policy")
    return any(keyword in text for keyword in keywords)


def _extract_jurisdiction(markdown: str) -> str | None:
    match = re.search(r"govern(?:ed|ing) law[^\n:]*[:\-]?\s*([A-Za-z ,]+)", markdown, re.IGNORECASE)
    if match:
        return match.group(1).strip()[:255]
    return None


def _extract_contract_type(text: str) -> str | None:
    contract_types = {
        "nda": "nda",
        "non-disclosure": "nda",
        "msa": "msa",
        "master services": "msa",
        "employment": "employment",
        "lease": "lease",
        "privacy policy": "privacy_policy",
        "terms of service": "terms_of_service",
    }
    for needle, value in contract_types.items():
        if needle in text:
            return value
    return None


def _extract_parties(markdown: str) -> list[str]:
    matches = re.findall(r"between\s+([^\n]+?)\s+and\s+([^\n,.]+)", markdown, re.IGNORECASE)
    if not matches:
        return []
    first = matches[0]
    return [first[0].strip()[:255], first[1].strip()[:255]]


def _infer_clause_type(text: str) -> str:
    lowered = text.lower()
    mapping = {
        "termination": "termination",
        "indemn": "indemnity",
        "governing law": "governing_law",
        "confidential": "confidentiality",
        "payment": "payment",
        "liability": "limitation_of_liability",
        "arbitr": "arbitration",
    }
    for needle, clause_type in mapping.items():
        if needle in lowered:
            return clause_type
    return "other"


def _build_preamble(*, classified: ClassifiedDocument, clause_type: str) -> str:
    parties = " and ".join(classified.parties) if classified.parties else "unknown parties"
    contract_type = classified.contract_type or classified.document_kind
    return f"This is a {clause_type} section from a {contract_type} document involving {parties}."
