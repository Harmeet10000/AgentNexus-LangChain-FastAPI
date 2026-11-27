"""Property-based tests for billing proration and paisa-splitting invariants.

Targets the pure functions in ``features/billing/subscriptions/proration.py``
and the sibling ``features/billing/money.py`` primitives it delegates to.

Invariants that must hold for ALL valid inputs, not just examples:
the remaining fraction lies in the exact unit interval and is monotone
non-increasing in the effective date; paisa rounding is idempotent, monotone,
nearest, and half-even at ties; prorated plan amounts stay inside the
``[0, plan amount]`` envelope; the signed proration is the exact difference of
the two prorated values and the chargeable total is its absolute value (never
negative); the direction matches the sign of the difference; later effective
dates (less remaining usage) never yield larger prorated amounts; and the
GST-inclusive splits sum exactly to the whole (``subtotal + tax == amount``,
``cgst + sgst == tax``).

Exactness caveat: every datetime is pinned to UTC so microsecond subtraction
is exact integer arithmetic, and drawn periods are bounded to 1e12
microseconds so the 28-significant-digit Decimal division inside
``calculate_proration_fraction`` can never round a strict quotient (elapsed
>= 1 microsecond) up to 1.0 or down to 0.0.  Every Decimal comparison below
is therefore exact, not approximate.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import NamedTuple

from hypothesis import given, settings
from hypothesis import strategies as st
from returns.result import Failure, Success

from app.features.billing.money import (
    GST_RATE,
    paisa_to_rupees,
    rupees_to_paisa,
    split_cgst_sgst,
    split_tax_for_gst,
    split_tax_inclusive,
)
from app.features.billing.subscriptions.dto import ProrationDirection
from app.features.billing.subscriptions.models import SubscriptionStatus
from app.features.billing.subscriptions.proration import (
    _round_paisa,
    calculate_plan_change_proration,
    calculate_proration_fraction,
)

# Bounded so 28-digit Decimal division stays exact: with total <= 1e12 us and
# elapsed >= 1 us, elapsed/total >= 1e-12 >> 5e-28, so a strict quotient can
# never round onto the interval endpoints.
MICROSECOND_LIMIT = 10**12
MAX_PAISA = 10**9  # 1 crore rupees

# Draw naive (hypothesis rejects tz-aware st.datetimes bounds) and pin every
# value to UTC, so all subtractions are exact integer microsecond arithmetic.
_AWARE_DATETIME = st.datetimes(
    min_value=datetime(2020, 1, 2),  # noqa: DTZ001 — hypothesis forbids tz-aware bounds; pinned to UTC below
    max_value=datetime(2099, 1, 1),  # noqa: DTZ001 — hypothesis forbids tz-aware bounds; pinned to UTC below
).map(lambda value: value.replace(tzinfo=UTC))
TAX_RATES = st.decimals(min_value=Decimal(0), max_value=Decimal(1), places=6)
PAISA_AMOUNTS = st.integers(min_value=0, max_value=MAX_PAISA)
TAX_PAISA = st.integers(min_value=0, max_value=MAX_PAISA)


def _unwrap(result: object) -> object:
    assert isinstance(result, Success), f"expected Success, got {result!r}"
    return result.unwrap()


def _expect_failure(result: object) -> None:
    assert isinstance(result, Failure), f"expected Failure, got {result!r}"


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


class PlanChangeCase(NamedTuple):
    subscription: SimpleNamespace
    current_plan: SimpleNamespace
    new_plan: SimpleNamespace
    effective: datetime


@st.composite
def proration_period_strategy(draw) -> tuple[datetime, datetime, datetime]:
    """A tz-aware billing period plus an effective date inside [start, end]."""
    start = draw(_AWARE_DATETIME)
    total_us = draw(st.integers(min_value=1, max_value=MICROSECOND_LIMIT))
    end = start + timedelta(microseconds=total_us)
    elapsed_us = draw(st.integers(min_value=0, max_value=total_us))
    effective = start + timedelta(microseconds=elapsed_us)
    return start, end, effective


@st.composite
def plan_change_strategy(draw) -> PlanChangeCase:
    """An active subscription, two monthly plans, and an in-period effective date."""
    start, end, effective = draw(proration_period_strategy())
    current_plan = SimpleNamespace(
        id="plan-current",
        amount=draw(PAISA_AMOUNTS),
        interval="monthly",
        tax_rate=draw(TAX_RATES),
    )
    new_plan = SimpleNamespace(
        id="plan-new",
        amount=draw(PAISA_AMOUNTS),
        interval="monthly",
        tax_rate=draw(TAX_RATES),
    )
    subscription = SimpleNamespace(
        id="subscription-1",
        status=SubscriptionStatus.ACTIVE,
        current_period_start=start,
        current_period_end=end,
    )
    return PlanChangeCase(subscription, current_plan, new_plan, effective)


# ---------------------------------------------------------------------------
# Remaining fraction — unit interval and edge exactness
# ---------------------------------------------------------------------------


class TestProrationFractionBounds:
    """A Success fraction lies in the exact unit interval; edges hit 1 and 0."""

    @given(period=proration_period_strategy())
    @settings(max_examples=200)
    def test_fraction_within_unit_interval(
        self, period: tuple[datetime, datetime, datetime]
    ) -> None:
        start, end, effective = period
        result = calculate_proration_fraction(
            effective_date=effective, period_start=start, period_end=end
        )
        fraction = _unwrap(result)
        assert isinstance(fraction, Decimal)
        assert Decimal(0) <= fraction <= Decimal(1)

    @given(period=proration_period_strategy())
    @settings(max_examples=200)
    def test_effective_at_period_start_is_exactly_one(
        self, period: tuple[datetime, datetime, datetime]
    ) -> None:
        start, end, _ = period
        fraction = _unwrap(
            calculate_proration_fraction(effective_date=start, period_start=start, period_end=end)
        )
        assert fraction == Decimal(1)

    @given(period=proration_period_strategy())
    @settings(max_examples=200)
    def test_effective_at_period_end_is_exactly_zero(
        self, period: tuple[datetime, datetime, datetime]
    ) -> None:
        start, end, _ = period
        fraction = _unwrap(
            calculate_proration_fraction(effective_date=end, period_start=start, period_end=end)
        )
        assert fraction == Decimal(0)


# ---------------------------------------------------------------------------
# Remaining fraction — monotonicity in the effective date
# ---------------------------------------------------------------------------


class TestProrationFractionMonotonicity:
    """A later effective date never yields a larger remaining fraction."""

    @given(
        start=_AWARE_DATETIME,
        total_us=st.integers(min_value=1, max_value=MICROSECOND_LIMIT),
        offsets=st.lists(
            st.integers(min_value=0, max_value=MICROSECOND_LIMIT), min_size=2, max_size=2
        ),
    )
    @settings(max_examples=200)
    def test_later_effective_date_never_yields_larger_fraction(
        self, start: datetime, total_us: int, offsets: list[int]
    ) -> None:
        end = start + timedelta(microseconds=total_us)
        earlier_us, later_us = sorted(offsets)
        # Clamp both inside the period (drawn offsets may exceed total_us).
        earlier = start + timedelta(microseconds=min(earlier_us, total_us))
        later = start + timedelta(microseconds=min(later_us, total_us))

        earlier_fraction = _unwrap(
            calculate_proration_fraction(effective_date=earlier, period_start=start, period_end=end)
        )
        later_fraction = _unwrap(
            calculate_proration_fraction(effective_date=later, period_start=start, period_end=end)
        )
        assert earlier_fraction >= later_fraction


# ---------------------------------------------------------------------------
# Remaining fraction — input validation
# ---------------------------------------------------------------------------


class TestProrationFractionRejection:
    """Naive datetimes, out-of-period effective dates, and empty/inverted
    periods are all rejected with a Failure, never computed."""

    @given(
        period=proration_period_strategy(),
        field=st.sampled_from(("start", "end", "effective")),
    )
    @settings(max_examples=200)
    def test_naive_datetimes_are_rejected(
        self, period: tuple[datetime, datetime, datetime], field: str
    ) -> None:
        start, end, effective = period
        if field == "start":
            start = start.replace(tzinfo=None)
        elif field == "end":
            end = end.replace(tzinfo=None)
        else:
            effective = effective.replace(tzinfo=None)
        result = calculate_proration_fraction(
            effective_date=effective, period_start=start, period_end=end
        )
        _expect_failure(result)

    @given(
        start=_AWARE_DATETIME,
        total_us=st.integers(min_value=1, max_value=MICROSECOND_LIMIT),
        before_us=st.integers(min_value=1, max_value=MICROSECOND_LIMIT),
    )
    @settings(max_examples=200)
    def test_effective_before_period_start_is_rejected(
        self, start: datetime, total_us: int, before_us: int
    ) -> None:
        end = start + timedelta(microseconds=total_us)
        result = calculate_proration_fraction(
            effective_date=start - timedelta(microseconds=before_us),
            period_start=start,
            period_end=end,
        )
        _expect_failure(result)

    @given(
        start=_AWARE_DATETIME,
        total_us=st.integers(min_value=1, max_value=MICROSECOND_LIMIT),
        after_us=st.integers(min_value=1, max_value=MICROSECOND_LIMIT),
    )
    @settings(max_examples=200)
    def test_effective_after_period_end_is_rejected(
        self, start: datetime, total_us: int, after_us: int
    ) -> None:
        end = start + timedelta(microseconds=total_us)
        result = calculate_proration_fraction(
            effective_date=end + timedelta(microseconds=after_us),
            period_start=start,
            period_end=end,
        )
        _expect_failure(result)

    @given(
        start=_AWARE_DATETIME,
        backward_us=st.integers(min_value=0, max_value=MICROSECOND_LIMIT),
    )
    @settings(max_examples=200)
    def test_empty_or_inverted_period_is_rejected(self, start: datetime, backward_us: int) -> None:
        end = start - timedelta(microseconds=backward_us)  # backward_us == 0 is the empty period
        result = calculate_proration_fraction(
            effective_date=start, period_start=start, period_end=end
        )
        _expect_failure(result)


# ---------------------------------------------------------------------------
# Paisa rounding — idempotence, monotonicity, nearest, half-even ties
# ---------------------------------------------------------------------------


class TestPaisaRounding:
    """_round_paisa is exact ROUND_HALF_EVEN quantization to the paisa grid."""

    @given(value=st.decimals(min_value=Decimal(-MAX_PAISA), max_value=Decimal(MAX_PAISA), places=6))
    @settings(max_examples=200)
    def test_rounding_is_idempotent(self, value: Decimal) -> None:
        rounded = _round_paisa(value)
        assert _round_paisa(Decimal(rounded)) == rounded

    @given(
        values=st.lists(
            st.decimals(min_value=Decimal(-MAX_PAISA), max_value=Decimal(MAX_PAISA), places=6),
            min_size=2,
            max_size=2,
        )
    )
    @settings(max_examples=200)
    def test_rounding_is_monotonic_in_the_input(self, values: list[Decimal]) -> None:
        smaller, larger = sorted(values)
        assert _round_paisa(smaller) <= _round_paisa(larger)

    @given(value=st.decimals(min_value=Decimal(-MAX_PAISA), max_value=Decimal(MAX_PAISA), places=6))
    @settings(max_examples=200)
    def test_rounding_is_nearest(self, value: Decimal) -> None:
        # Half-even is a nearest-value rounding: the error is at most half a paisa.
        assert abs(Decimal(_round_paisa(value)) - value) <= Decimal("0.5")

    @given(n=st.integers(min_value=-(10**6), max_value=10**6))
    @settings(max_examples=200)
    def test_exact_ties_round_half_even(self, n: int) -> None:
        # n + 0.5 goes to the even neighbour: n when n is even, n + 1 when odd.
        assert _round_paisa(Decimal(n) + Decimal("0.5")) == (n if n % 2 == 0 else n + 1)


# ---------------------------------------------------------------------------
# Plan-change proration — envelopes, exact identities, direction, monotonicity
# ---------------------------------------------------------------------------


class TestPlanChangeProrationEnvelope:
    """Prorated parts stay inside [0, plan amount]; the chargeable total is
    non-negative and equals |new - current|."""

    @given(data=plan_change_strategy())
    @settings(max_examples=200)
    def test_prorated_amounts_stay_within_plan_envelopes(self, data: PlanChangeCase) -> None:
        subscription, current_plan, new_plan, effective = data
        calc = _unwrap(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=effective
            )
        )
        assert 0 <= calc.current_plan_prorated <= current_plan.amount
        assert 0 <= calc.new_plan_prorated <= new_plan.amount
        assert calc.total_amount == abs(calc.proration_amount)
        assert calc.total_amount >= 0

    @given(data=plan_change_strategy())
    @settings(max_examples=200)
    def test_proration_amount_is_the_exact_signed_difference(self, data: PlanChangeCase) -> None:
        subscription, current_plan, new_plan, effective = data
        calc = _unwrap(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=effective
            )
        )
        assert calc.proration_amount == calc.new_plan_prorated - calc.current_plan_prorated

    @given(data=plan_change_strategy())
    @settings(max_examples=200)
    def test_direction_matches_sign_of_proration(self, data: PlanChangeCase) -> None:
        subscription, current_plan, new_plan, effective = data
        calc = _unwrap(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=effective
            )
        )
        if calc.proration_amount > 0:
            assert calc.direction is ProrationDirection.UPGRADE
        elif calc.proration_amount < 0:
            assert calc.direction is ProrationDirection.DOWNGRADE
        else:
            assert calc.direction is ProrationDirection.NO_CHANGE

    @given(period=proration_period_strategy(), amount=PAISA_AMOUNTS)
    @settings(max_examples=200)
    def test_equal_plan_amounts_produce_no_change(
        self, period: tuple[datetime, datetime, datetime], amount: int
    ) -> None:
        start, end, effective = period
        plan = SimpleNamespace(
            id="plan", amount=amount, interval="monthly", tax_rate=Decimal("0.18")
        )
        subscription = SimpleNamespace(
            id="subscription-1",
            status=SubscriptionStatus.ACTIVE,
            current_period_start=start,
            current_period_end=end,
        )
        calc = _unwrap(
            calculate_plan_change_proration(subscription, plan, plan, effective_date=effective)
        )
        assert calc.direction is ProrationDirection.NO_CHANGE
        assert calc.proration_amount == 0
        assert calc.tax_amount == 0
        assert calc.total_amount == 0

    @given(data=plan_change_strategy())
    @settings(max_examples=200)
    def test_tax_amount_stays_within_charge_envelope(self, data: PlanChangeCase) -> None:
        subscription, current_plan, new_plan, effective = data
        calc = _unwrap(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=effective
            )
        )
        charge = abs(calc.proration_amount)
        assert 0 <= calc.tax_amount <= charge
        # The tax is exactly the inclusive-split remainder for the chargeable
        # amount under the new plan's rate (zero only on a zero charge).
        if calc.proration_amount > 0:
            expected_tax = split_tax_inclusive(calc.proration_amount, new_plan.tax_rate)[1]
        elif calc.proration_amount < 0:
            expected_tax = split_tax_inclusive(charge, new_plan.tax_rate)[1]
        else:
            expected_tax = 0
        assert calc.tax_amount == expected_tax


class TestProrationMonotonicity:
    """An earlier effective date (more remaining usage under the same policy)
    never yields a smaller prorated plan amount."""

    @given(
        data=plan_change_strategy(),
        shift_us=st.integers(min_value=0, max_value=MICROSECOND_LIMIT),
    )
    @settings(max_examples=200)
    def test_earlier_effective_date_never_yields_smaller_prorated_amount(
        self, data: PlanChangeCase, shift_us: int
    ) -> None:
        subscription, current_plan, new_plan, effective = data
        earlier = effective - timedelta(microseconds=shift_us)
        start = subscription.current_period_start
        earlier = max(earlier, start)

        at_effective = _unwrap(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=effective
            )
        )
        at_earlier = _unwrap(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=earlier
            )
        )
        assert at_earlier.current_plan_prorated >= at_effective.current_plan_prorated
        assert at_earlier.new_plan_prorated >= at_effective.new_plan_prorated


class TestPlanChangeProrationRejection:
    """Interval mismatch, non-active subscriptions, and naive effective dates
    are rejected with a Failure, never computed."""

    @given(
        period=proration_period_strategy(),
        intervals=st.tuples(
            st.sampled_from(["monthly", "quarterly", "yearly"]),
            st.sampled_from(["monthly", "quarterly", "yearly"]),
        ).filter(lambda pair: pair[0] != pair[1]),
        amount=PAISA_AMOUNTS,
    )
    @settings(max_examples=200)
    def test_interval_mismatch_is_rejected(
        self,
        period: tuple[datetime, datetime, datetime],
        intervals: tuple[str, str],
        amount: int,
    ) -> None:
        current_interval, new_interval = intervals
        start, end, effective = period
        subscription = SimpleNamespace(
            id="subscription-1",
            status=SubscriptionStatus.ACTIVE,
            current_period_start=start,
            current_period_end=end,
        )
        current_plan = SimpleNamespace(
            id="plan-current", amount=amount, interval=current_interval, tax_rate=Decimal("0.18")
        )
        new_plan = SimpleNamespace(
            id="plan-new", amount=amount, interval=new_interval, tax_rate=Decimal("0.18")
        )
        _expect_failure(
            calculate_plan_change_proration(
                subscription, current_plan, new_plan, effective_date=effective
            )
        )

    @given(
        period=proration_period_strategy(),
        status=st.sampled_from(
            [s for s in SubscriptionStatus if s is not SubscriptionStatus.ACTIVE]
        ),
    )
    @settings(max_examples=200)
    def test_inactive_subscription_is_rejected(
        self, period: tuple[datetime, datetime, datetime], status: SubscriptionStatus
    ) -> None:
        start, end, effective = period
        plan = SimpleNamespace(id="plan", amount=1000, interval="monthly", tax_rate=Decimal("0.18"))
        subscription = SimpleNamespace(
            id="subscription-1",
            status=status,
            current_period_start=start,
            current_period_end=end,
        )
        _expect_failure(
            calculate_plan_change_proration(subscription, plan, plan, effective_date=effective)
        )

    @given(period=proration_period_strategy())
    @settings(max_examples=200)
    def test_naive_effective_date_is_rejected(
        self, period: tuple[datetime, datetime, datetime]
    ) -> None:
        start, end, effective = period
        plan = SimpleNamespace(id="plan", amount=1000, interval="monthly", tax_rate=Decimal("0.18"))
        subscription = SimpleNamespace(
            id="subscription-1",
            status=SubscriptionStatus.ACTIVE,
            current_period_start=start,
            current_period_end=end,
        )
        _expect_failure(
            calculate_plan_change_proration(
                subscription,
                plan,
                plan,
                effective_date=effective.replace(tzinfo=None),
            )
        )


# ---------------------------------------------------------------------------
# money.py siblings — inclusive splits sum exactly to the whole
# ---------------------------------------------------------------------------


class TestInclusiveTaxSplitsSumToWhole:
    """Every currency split's parts sum exactly to the whole, in integer paisa."""

    @given(amount=PAISA_AMOUNTS, rate=TAX_RATES)
    @settings(max_examples=200)
    def test_inclusive_split_sums_exactly_to_amount(self, amount: int, rate: Decimal) -> None:
        subtotal, tax = split_tax_inclusive(amount, rate)
        assert subtotal + tax == amount
        assert 0 <= subtotal <= amount
        assert 0 <= tax <= amount

    @given(amount=PAISA_AMOUNTS)
    @settings(max_examples=200)
    def test_zero_rate_keeps_the_whole_amount_as_subtotal(self, amount: int) -> None:
        # A zero rate is a real rate (exempt supply), not a missing one.
        assert split_tax_inclusive(amount, Decimal(0)) == (amount, 0)

    @given(tax=TAX_PAISA)
    @settings(max_examples=200)
    def test_cgst_sgst_pair_sums_exactly_to_tax(self, tax: int) -> None:
        cgst, sgst = split_cgst_sgst(tax)
        assert cgst + sgst == tax
        assert 0 <= cgst <= tax
        assert 0 <= sgst <= tax
        assert abs(cgst - sgst) <= 1

    @given(tax=TAX_PAISA, buyer_same_or_missing=st.sampled_from(["same", "other", "missing"]))
    @settings(max_examples=200)
    def test_gst_routing_splits_or_routes_the_whole_tax(
        self, tax: int, buyer_same_or_missing: str
    ) -> None:
        seller = "27"  # Maharashtra
        buyer = {"same": "27", "other": "29", "missing": None}[buyer_same_or_missing]
        cgst, sgst, igst = split_tax_for_gst(tax, seller_state_code=seller, buyer_state_code=buyer)
        assert cgst + sgst + igst == tax
        if buyer_same_or_missing == "other":
            assert (cgst, sgst, igst) == (0, 0, tax)
        else:
            assert igst == 0
            assert cgst + sgst == tax

    @given(paisa=st.integers(min_value=0, max_value=10**12))
    @settings(max_examples=200)
    def test_paisa_rupees_roundtrip_is_exact(self, paisa: int) -> None:
        # paisa/100 has at most two decimals, so both quantizations are exact.
        assert rupees_to_paisa(paisa_to_rupees(paisa)) == paisa
        assert paisa_to_rupees(paisa) == Decimal(paisa) / Decimal(100)

    @given(amount=PAISA_AMOUNTS)
    @settings(max_examples=200)
    def test_missing_rate_falls_back_to_gst_default(self, amount: int) -> None:
        # Only a missing rate falls back to the 18% GST default.
        assert split_tax_inclusive(amount, None) == split_tax_inclusive(amount, GST_RATE)
