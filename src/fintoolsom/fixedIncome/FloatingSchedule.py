"""Bond payment schedules backed by the shared coupon projection engine."""

from bisect import bisect_right
from copy import copy
from dataclasses import replace
from datetime import date
from itertools import groupby
from math import isclose, isfinite
from typing import Self

import numpy as np

from ..cashflows import (
    FixedCoupon,
    FixedLeg,
    OvernightCoupon,
    OvernightLeg,
    TermRateCoupon,
    TermRateLeg,
    accrued_interest,
    project_flows,
)
from ..market import Currency, CurrencyName, Market, OvernightIndex, TermRateIndex

from .Coupons import CouponSequence

ScheduledCoupon = FixedCoupon | OvernightCoupon | TermRateCoupon
ScheduledLeg = FixedLeg | OvernightLeg | TermRateLeg


def _contracts(source):
    if isinstance(source, FixedLeg):
        return list(source.coupons)
    if isinstance(source, (TermRateLeg, OvernightLeg)):
        # Leg-level terms are authoritative for schedules built by swap clients.
        return [
            replace(
                c,
                index=source.index,
                spread=source.spread,
                **(
                    {"fixing_date": source.fixing_dates[i]}
                    if isinstance(source, TermRateLeg)
                    else {}
                ),
            )
            for i, c in enumerate(source.coupons)
        ]
    return list(source)


def _group_key(c):
    if isinstance(c, FixedCoupon):
        return (FixedCoupon,)
    return type(c), c.index, c.spread


def _leg(group, currency):
    c = group[0]
    if isinstance(c, FixedCoupon):
        return FixedLeg(group, currency)
    if isinstance(c, TermRateCoupon):
        return TermRateLeg(group, c.index, c.spread, [x.fixing_date for x in group])
    return OvernightLeg(group, c.index, c.spread)


class FloatingSchedule(CouponSequence[ScheduledCoupon]):
    """Contract data on base 100. Projection produces a separate settlement snapshot."""

    settlement: date | None = None
    flows: np.ndarray | None = None
    accrued: float | None = None

    def __init__(self, source, currency: str):
        self.currency = Currency(CurrencyName(currency.upper()))
        table = _contracts(source)
        if not table or not all(isinstance(c, ScheduledCoupon) for c in table):
            raise TypeError("Expected fixed, term or overnight coupons.")
        if not isfinite(table[0].residual) or table[0].residual <= 0:
            raise ValueError("The initial residual must be positive and finite.")
        scale = 100 / table[0].residual
        self.coupons = []
        balance = 100.0
        for c in table:
            if not isinstance(c, FixedCoupon):
                expected = (
                    TermRateIndex if isinstance(c, TermRateCoupon) else OvernightIndex
                )
                if not isinstance(c.index, expected):
                    raise TypeError(f"Expected {expected.__name__} on the coupon.")
                if c.index.currency is not None and c.index.currency != self.currency:
                    raise ValueError("Bond and index currencies must agree.")
            if c.residual <= 0 or not isclose(
                c.residual * scale, balance, abs_tol=1e-10
            ):
                raise ValueError(
                    "Coupon residual does not match outstanding principal."
                )
            if not 0 <= c.amortization <= c.residual:
                raise ValueError("Invalid amortization.")
            c = replace(
                c, residual=c.residual * scale, amortization=c.amortization * scale
            )
            balance -= c.amortization
            self.coupons.append(c)
        if abs(balance) > 1e-8:
            raise ValueError("The final coupon must repay all outstanding principal.")
        self.first_start_date = table[0].start_date
        # The common bond engine discounts on payment dates, even with a lag.
        self.end_dates = [c.payment_date for c in table]
        if any(a >= b for a, b in zip(self.end_dates, self.end_dates[1:])):
            raise ValueError("Payment dates must increase.")
        self.legs = tuple(
            _leg(list(group), self.currency)
            for _, group in groupby(self.coupons, key=_group_key)
        )

    def get_current_coupon(self, date: date) -> ScheduledCoupon | None:
        if self.settlement is not None and date != self.settlement:
            raise ValueError("Project the schedule again for a different settlement.")
        if self.first_start_date <= date < self.end_dates[-1]:
            return self.coupons[bisect_right(self.end_dates, date)]
        return None

    def get_remaining_end_dates(self, date: date) -> list[date]:
        return self.end_dates[bisect_right(self.end_dates, date) :]

    def get_remaining_flows(self, date: date) -> np.ndarray:
        if self.flows is None or date != self.settlement:
            raise ValueError(
                "Floating coupons require a market. Use bond.project(date, market)."
            )
        return self.flows.copy()

    def get_accrued_interest(self, date: date, market: Market | None) -> float:
        """Accrued amount per 100 outstanding, including earned unpaid coupons."""
        current = self.get_current_coupon(date)
        if current is None:
            raise ValueError("Settlement outside bond life.")
        if market is None:
            if self.accrued is None:
                raise ValueError("Floating coupons require a market.")
            return self.accrued
        if date < market.t:
            raise ValueError("Settlement precedes the market date.")
        earned = sum(
            accrued_interest(
                c, date, market, termination_date=self.coupons[-1].end_date
            )
            for c in self.coupons
            if c.start_date < date < c.payment_date
        )
        return 100 * earned / current.residual

    def project(self, date: date, market: Market) -> Self:
        result = copy(self)
        result.accrued = self.get_accrued_interest(date, market)
        result.settlement = date
        result.flows = np.concatenate(
            [project_flows(leg, market, settlement=date)[1] for leg in self.legs]
        )
        result.flows.setflags(write=False)
        return result
