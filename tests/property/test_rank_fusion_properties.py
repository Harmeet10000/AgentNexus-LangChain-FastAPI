"""Property-based tests for reciprocal-rank fusion (capabilities/retrieval/fusion.py).

Invariants that must hold for ALL valid inputs, not just examples:
commutativity under leg permutation, rank monotonicity within a leg, score
bounds, limit/rank-sequence integrity, additivity under extra legs.

Float caveat: leg permutation changes left-to-right accumulation order, and
float addition is not associative. The commutativity property therefore uses
dyadic contributions only (k=1, ranks one less than a power of two), where
every 1/(k+rank) and every partial sum is exactly representable — the property
holds exactly, not approximately.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.capabilities.retrieval.fusion import RankedResultRow, reciprocal_rank_fusion

CHUNK_IDS = st.text(alphabet="abcdefghijklmnop", min_size=1, max_size=10)
# rank + 1 is a power of two -> 1/(1 + rank) is an exact dyadic rational
DYADIC_RANKS = st.sampled_from([1, 3, 7, 15, 31, 63, 127])
ANY_RANKS = st.integers(min_value=1, max_value=10_000)
K_POSITIVE = st.integers(min_value=1, max_value=64)
LIMIT = st.integers(min_value=0, max_value=50)


def _leg(chunk_ids: str, rank: int) -> list[RankedResultRow]:
    return [RankedResultRow(chunk_id=cid, score=0.0, rank=rank) for cid in chunk_ids]


@settings(max_examples=200)
@given(
    legs=st.lists(st.lists(st.tuples(CHUNK_IDS, DYADIC_RANKS), max_size=6), max_size=6),
)
def test_fusion_is_commutative_under_leg_permutation(legs: list[list[tuple[str, int]]]) -> None:
    result_sets = [
        [RankedResultRow(chunk_id=cid, score=0.0, rank=rank) for cid, rank in leg] for leg in legs
    ]
    forward = reciprocal_rank_fusion(*result_sets, k=1, limit=10_000)
    backward = reciprocal_rank_fusion(*reversed(result_sets), k=1, limit=10_000)
    assert [(c.chunk_id, c.score) for c in forward] == [(c.chunk_id, c.score) for c in backward]


@settings(max_examples=200)
@given(
    distinct=st.tuples(ANY_RANKS, ANY_RANKS).filter(lambda t: t[0] != t[1]),
    k=K_POSITIVE,
)
def test_higher_rank_outranks_lower_rank_in_one_leg(distinct: tuple[int, int], k: int) -> None:
    better, worse = sorted(distinct)
    doc_a, doc_b = "prop-alpha", "prop-beta"
    leg = [
        RankedResultRow(chunk_id=doc_a, score=0.0, rank=better),
        RankedResultRow(chunk_id=doc_b, score=0.0, rank=worse),
    ]
    fused = reciprocal_rank_fusion(leg, k=k, limit=10)
    assert fused[0].chunk_id == doc_a
    assert fused[0].score > fused[1].score


@settings(max_examples=200)
@given(
    legs=st.lists(st.lists(st.tuples(CHUNK_IDS, ANY_RANKS), max_size=5), max_size=5),
    k=K_POSITIVE,
    limit=LIMIT,
)
def test_scores_bounded_and_output_shape_valid(
    legs: list[list[tuple[str, int]]], k: int, limit: int
) -> None:
    result_sets = [
        [RankedResultRow(chunk_id=cid, score=0.0, rank=rank) for cid, rank in leg] for leg in legs
    ]
    fused = reciprocal_rank_fusion(*result_sets, k=k, limit=limit)
    assert len(fused) <= limit
    assert [c.rank for c in fused] == list(range(1, len(fused) + 1))
    # every row contributes weight/(k + rank) with rank >= 1, so a chunk's
    # score is bounded by the total row count (duplicates stack within a leg)
    total_rows = sum(len(leg) for leg in result_sets)
    upper = total_rows / (k + 1)
    for chunk in fused:
        assert 0.0 < chunk.score <= upper * (1 + 1e-9)


@settings(max_examples=50)
@given(
    legs=st.lists(st.lists(st.tuples(CHUNK_IDS, ANY_RANKS), max_size=3), max_size=3),
    extra_ids=st.lists(CHUNK_IDS, max_size=3),
    k=K_POSITIVE,
)
def test_extra_leg_can_only_increase_scores(
    legs: list[list[tuple[str, int]]], extra_ids: list[str], k: int
) -> None:
    result_sets = [
        [RankedResultRow(chunk_id=cid, score=0.0, rank=rank) for cid, rank in leg] for leg in legs
    ]
    extra_leg = [RankedResultRow(chunk_id=cid, score=0.0, rank=1) for cid in extra_ids]
    before = {c.chunk_id: c.score for c in reciprocal_rank_fusion(*result_sets, k=k, limit=10_000)}
    after = {
        c.chunk_id: c.score
        for c in reciprocal_rank_fusion(*result_sets, extra_leg, k=k, limit=10_000)
    }
    for chunk_id, score in before.items():
        if chunk_id in after:
            assert after[chunk_id] >= score - 1e-9


def test_no_legs_and_empty_legs_yield_empty() -> None:
    assert reciprocal_rank_fusion(k=1, limit=5) == []
    empty: list[RankedResultRow] = []
    assert reciprocal_rank_fusion(empty, k=1, limit=5) == []
    assert reciprocal_rank_fusion(empty, empty, k=1, limit=5) == []


def test_weight_count_mismatch_raises() -> None:
    leg: list[RankedResultRow] = [RankedResultRow(chunk_id="a", score=0.0, rank=1)]
    with pytest.raises(ValueError, match="one weight per leg"):
        reciprocal_rank_fusion(leg, leg, k=1, limit=5, weights=[1.0])
