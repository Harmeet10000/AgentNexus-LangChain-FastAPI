"""Property-based tests for the ingestion chunk-size/overlap windower.

The pure overlap/size math for ingestion text is ``chunk_text`` in
``features/search/domain/chunking.py`` — the ``features/documents`` chunking
stage has no pure sizing function of its own (its segmentation is
tokenizer-backed and async); the per-kind size bounds it resolves come from
``capabilities/retrieval/chunk_policy.py`` (``resolve_chunk_policy``), which
is pinned here too.

Invariants that must hold for ALL valid inputs, not just examples:
every chunk holds between 1 and ``chunk_size`` tokens; chunk indices are
contiguous from 0; the union of the windows *is* the normalized source —
concatenating the window tokens after dropping the ``chunk_overlap``-token
prefix of each consecutive window reproduces the source token-for-token;
consecutive windows share exactly ``chunk_overlap`` tokens (a short tail
window lies wholly inside its predecessor); the last window always reaches
the source's final token; a source that fits one window yields exactly one
chunk holding the whole normalized text; empty input yields no chunks; and
the policy table keeps ``overlap < max_tokens`` with a default fallback for
unclassified kinds.

All assertions are on exact integers and exact string slices — no floats.
"""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.capabilities.retrieval.chunk_policy import resolve_chunk_policy
from app.features.search.domain.chunking import chunk_text

if TYPE_CHECKING:
    from app.features.search.domain.chunking import TextChunk

TOKEN_ALPHABET = "abcdefghijklmnop"
TOKENS = st.text(alphabet=TOKEN_ALPHABET, min_size=1, max_size=6)
TOKEN_TEXTS = st.lists(TOKENS, min_size=1, max_size=40).map(" ".join)
CHUNK_SIZES = st.integers(min_value=1, max_value=30)

POLICY_KINDS = ["contract", "statute", "judgment", "filing", "default"]
# Every string that resolves to a named policy rather than the default.
KNOWN_RESOLVERS = set(POLICY_KINDS) | {
    "contracts",
    "legal_contract",
    "statutes",
    "legal_statute",
    "judgments",
    "legal_judgment",
    "filings",
    "legal_filing",
    "legal_policy",
}


class WindowedCase(NamedTuple):
    text: str
    chunk_size: int
    chunk_overlap: int


@st.composite
def windowed_input_strategy(draw) -> WindowedCase:
    """Whitespace-token text plus a valid (chunk_size, chunk_overlap) pair."""
    text = draw(TOKEN_TEXTS)
    chunk_size = draw(CHUNK_SIZES)
    chunk_overlap = draw(st.integers(min_value=0, max_value=chunk_size - 1))
    return WindowedCase(text, chunk_size, chunk_overlap)


def _windows(chunks: list[TextChunk]) -> list[list[str]]:
    """Split each chunk back into its token window (contents are space-joined)."""
    return [chunk.content.split(" ") for chunk in chunks]


# ---------------------------------------------------------------------------
# Window size bounds
# ---------------------------------------------------------------------------


class TestWindowSizeBounds:
    """Every chunk holds at least one and at most chunk_size tokens."""

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_every_chunk_holds_between_one_and_size_tokens(self, case: WindowedCase) -> None:
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        for chunk in chunks:
            window = chunk.content.split(" ")
            assert chunk.token_count == len(window)
            assert 1 <= chunk.token_count <= case.chunk_size


# ---------------------------------------------------------------------------
# Sequence integrity
# ---------------------------------------------------------------------------


class TestSequenceIntegrity:
    """Chunk indices are contiguous from zero, in emission order."""

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_chunk_indices_are_contiguous_and_ordered(self, case: WindowedCase) -> None:
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# Coverage — windows reconstruct the source
# ---------------------------------------------------------------------------


class TestWindowCoverage:
    """The windows, deduplicated by their overlap prefixes, are exactly the
    normalized source; consecutive windows share exactly the overlap."""

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_overlap_dedup_concatenation_reproduces_the_source(self, case: WindowedCase) -> None:
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        source_tokens = case.text.split()
        reconstructed: list[str] = []
        for index, window in enumerate(_windows(chunks)):
            # The first window is the source head; every later window's first
            # chunk_overlap tokens duplicate its predecessor's tail and are
            # dropped (a short tail window drops entirely, same result).
            reconstructed.extend(window if index == 0 else window[case.chunk_overlap :])
        assert reconstructed == source_tokens

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_consecutive_windows_share_exactly_the_overlap(self, case: WindowedCase) -> None:
        if case.chunk_overlap == 0:
            return  # no shared prefix to assert
        windows = _windows(
            chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        )
        for previous, following in pairwise(windows):
            if len(following) >= case.chunk_overlap:
                assert following[: case.chunk_overlap] == previous[-case.chunk_overlap :]
            else:
                # A too-short tail window lies wholly inside its predecessor.
                assert following == previous[-len(following) :]

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_last_window_reaches_the_source_end(self, case: WindowedCase) -> None:
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        assert chunks[-1].content.split(" ")[-1] == case.text.split()[-1]

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_chunk_count_matches_the_step_recurrence(self, case: WindowedCase) -> None:
        """Windows advance by size - overlap until the tail is covered: the
        count is ceil((L - overlap) / step) once L exceeds one window, else 1."""
        token_count = len(case.text.split())
        step = case.chunk_size - case.chunk_overlap
        if token_count <= case.chunk_size:
            expected = 1
        else:
            expected = -(-(token_count - case.chunk_overlap) // step)  # exact integer ceil
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        assert len(chunks) == expected


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------


class TestDegenerateInputs:
    """A fitting source is one whole chunk; an empty source yields none."""

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_source_that_fits_one_window_yields_one_chunk(self, case: WindowedCase) -> None:
        source_tokens = case.text.split()
        if len(source_tokens) > case.chunk_size:
            return
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        assert len(chunks) == 1
        assert chunks[0].content == case.text
        assert chunks[0].token_count == len(source_tokens)

    @given(whitespace=st.text(alphabet=" \t\n\r", min_size=0, max_size=20))
    @settings(max_examples=200)
    def test_empty_source_yields_no_chunks(self, whitespace: str) -> None:
        assert chunk_text(whitespace, chunk_size=10, chunk_overlap=2) == []


# ---------------------------------------------------------------------------
# Overlap validation
# ---------------------------------------------------------------------------


class TestOverlapValidation:
    """Non-positive sizes, negative overlaps, and overlap >= size are
    rejected; every valid pair is accepted."""

    @given(
        chunk_size=st.integers(min_value=-5, max_value=0),
        chunk_overlap=st.integers(min_value=-3, max_value=5),
    )
    @settings(max_examples=200)
    def test_nonpositive_chunk_size_is_rejected(self, chunk_size: int, chunk_overlap: int) -> None:
        with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
            chunk_text("a b c", chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @given(
        chunk_size=CHUNK_SIZES,
        chunk_overlap=st.integers(min_value=-10, max_value=-1),
    )
    @settings(max_examples=200)
    def test_negative_overlap_is_rejected(self, chunk_size: int, chunk_overlap: int) -> None:
        with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
            chunk_text("a b c", chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @given(
        chunk_size=CHUNK_SIZES,
        excess=st.integers(min_value=0, max_value=10),
    )
    @settings(max_examples=200)
    def test_overlap_at_or_above_size_is_rejected(self, chunk_size: int, excess: int) -> None:
        with pytest.raises(ValueError, match="chunk_overlap must be smaller than chunk_size"):
            chunk_text("a b c", chunk_size=chunk_size, chunk_overlap=chunk_size + excess)

    @given(case=windowed_input_strategy())
    @settings(max_examples=200)
    def test_valid_pairs_are_accepted(self, case: WindowedCase) -> None:
        chunks = chunk_text(case.text, chunk_size=case.chunk_size, chunk_overlap=case.chunk_overlap)
        assert len(chunks) >= 1


# ---------------------------------------------------------------------------
# Chunk-policy bounds (documents ingestion resolves these per kind)
# ---------------------------------------------------------------------------


class TestChunkPolicyBounds:
    """Every resolved policy keeps overlap < max_tokens; unknown kinds fall
    back to the default policy; aliases resolve to their named policy."""

    @given(kind=st.sampled_from(POLICY_KINDS))
    @settings(max_examples=200)
    def test_every_policy_keeps_overlap_below_max_tokens(self, kind: str) -> None:
        policy = resolve_chunk_policy(kind)
        assert policy.name == kind
        assert policy.max_tokens >= 1
        # Structure-aware policies never overlap; only the flagged fallback
        # path may (task 5.3).
        assert policy.overlap == 0
        assert policy.overlap < policy.max_tokens

    @given(
        junk=st.text(min_size=0, max_size=16).filter(
            lambda value: value.strip().lower() not in KNOWN_RESOLVERS
        )
    )
    @settings(max_examples=200)
    def test_unclassified_kind_falls_back_to_default(self, junk: str) -> None:
        policy = resolve_chunk_policy(junk)
        default = resolve_chunk_policy("default")
        assert policy is default
        assert (policy.name, policy.max_tokens, policy.overlap) == ("default", 512, 0)

    @given(
        kind=st.sampled_from(
            [
                ("contracts", "contract"),
                ("legal_contract", "contract"),
                ("statutes", "statute"),
                ("legal_statute", "statute"),
                ("judgments", "judgment"),
                ("legal_judgment", "judgment"),
                ("filings", "filing"),
                ("legal_filing", "filing"),
                ("legal_policy", "filing"),
            ]
        )
    )
    @settings(max_examples=200)
    def test_aliases_resolve_to_their_named_policy(self, kind: tuple[str, str]) -> None:
        alias, target = kind
        assert resolve_chunk_policy(alias) == resolve_chunk_policy(target)
        assert resolve_chunk_policy(alias).name == target
