"""Proration calculations with exact decimal arithmetic."""

from __future__ import annotations

from datetime import timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from typing import TYPE_CHECKING

from returns.result import Failure, Success

from app.features.billing.money import split_tax_inclusive

from .dto import ProrationCalculation, ProrationDirection
from .exceptions import SubscriptionInvalidTransitionError, SubscriptionValidationError
from .models import SubscriptionStatus

if TYPE_CHECKING:
    from datetime import datetime

    from app.features.billing.plans.models import Plan
    from app.features.billing.subscriptions.models import Subscription

    from .exceptions import SubscriptionResult


def calculate_proration_fraction(
    *, effective_date: datetime, period_start: datetime, period_end: datetime
) -> SubscriptionResult[Decimal]:
    """Fraction of the billing period remaining after ``effective_date``.

    Uses exact integer microsecond arithmetic (Requirement 33): ``timedelta //
    timedelta(microseconds=1)`` never passes through binary floating point,
    so no precision is lost converting between datetimes and Decimal.
    """

    for name, value in (
        ("period_start", period_start),
        ("period_end", period_end),
        ("effective_date", effective_date),
    ):
        if value.tzinfo is None or value.utcoffset() is None:
            return Failure(
                SubscriptionValidationError(
                    message=f"{name} must include a timezone offset",
                    details={"field": name},
                    source="proration",
                )
            )
    total_microseconds = (period_end - period_start) // timedelta(microseconds=1)
    if total_microseconds <= 0:
        msg = "Billing period is empty or inverted"
        return Failure(
            SubscriptionValidationError(
                message=msg,
                details={
                    "period_start": period_start.isoformat(),
                    "period_end": period_end.isoformat(),
                },
                source="proration",
            )
        )
    if effective_date < period_start:
        msg = "Effective date is before the current billing period start"
        return Failure(
            SubscriptionValidationError(
                message=msg,
                details={
                    "effective_date": effective_date.isoformat(),
                    "period_start": period_start.isoformat(),
                },
                source="proration",
            )
        )
    remaining_microseconds = (period_end - effective_date) // timedelta(microseconds=1)
    if remaining_microseconds < 0:
        msg = "Effective date is after the current billing period end"
        return Failure(
            SubscriptionValidationError(
                message=msg,
                details={
                    "effective_date": effective_date.isoformat(),
                    "period_end": period_end.isoformat(),
                },
                source="proration",
            )
        )
    return Success(Decimal(remaining_microseconds) / Decimal(total_microseconds))


def _round_paisa(value: Decimal) -> int:
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_EVEN))


def calculate_plan_change_proration(
    subscription: Subscription,
    current_plan: Plan,
    new_plan: Plan,
    *,
    effective_date: datetime | None = None,
) -> SubscriptionResult[ProrationCalculation]:
    """Compute the prorated charge/credit for a mid-cycle plan change."""
    if current_plan.interval != new_plan.interval:
        msg = "Cannot change between different billing intervals"
        return Failure(
            SubscriptionValidationError(
                message=msg,
                details={
                    "current_interval": current_plan.interval,
                    "new_interval": new_plan.interval,
                },
                source="proration",
            )
        )
    if subscription.status != SubscriptionStatus.ACTIVE:
        msg = "Proration is only valid for active subscriptions"
        return Failure(
            SubscriptionInvalidTransitionError(
                message=msg,
                details={
                    "subscription_id": str(subscription.id),
                    "status": subscription.status,
                },
                source="proration",
                subscription_id=str(subscription.id),
                current=subscription.status,
                target=SubscriptionStatus.ACTIVE.value,
            )
        )
    if subscription.current_period_start is None or subscription.current_period_end is None:
        msg = "Subscription has no active billing period"
        return Failure(
            SubscriptionValidationError(
                message=msg,
                details={"subscription_id": str(subscription.id)},
                source="proration",
            )
        )

    if effective_date is None:
        return Failure(
            SubscriptionValidationError(
                message="effective_date is required",
                details={"field": "effective_date"},
                source="proration",
            )
        )
    now = effective_date
    if now.tzinfo is None or now.utcoffset() is None:
        msg = "effective_date must include a timezone offset"
        return Failure(
            SubscriptionValidationError(
                message=msg,
                details={"effective_date": str(effective_date)},
                source="proration",
            )
        )
    fraction_result = calculate_proration_fraction(
        effective_date=now,
        period_start=subscription.current_period_start,
        period_end=subscription.current_period_end,
    )
    if isinstance(fraction_result, Failure):
        return fraction_result
    fraction = fraction_result.unwrap()

    current_prorated = _round_paisa(Decimal(current_plan.amount) * fraction)
    new_prorated = _round_paisa(Decimal(new_plan.amount) * fraction)
    proration_amount = new_prorated - current_prorated

    if proration_amount > 0:
        direction = ProrationDirection.UPGRADE
        _, tax_amount = split_tax_inclusive(proration_amount, new_plan.tax_rate)
    elif proration_amount < 0:
        direction = ProrationDirection.DOWNGRADE
        _, tax_amount = split_tax_inclusive(abs(proration_amount), new_plan.tax_rate)
    else:
        direction = ProrationDirection.NO_CHANGE
        tax_amount = 0

    return Success(
        ProrationCalculation(
            subscription_id=str(subscription.id),
            current_plan_id=str(current_plan.id),
            new_plan_id=str(new_plan.id),
            effective_date=now,
            remaining_fraction=fraction,
            current_plan_prorated=current_prorated,
            new_plan_prorated=new_prorated,
            proration_amount=proration_amount,
            tax_amount=tax_amount,
            total_amount=abs(proration_amount),
            direction=direction,
        )
    )
