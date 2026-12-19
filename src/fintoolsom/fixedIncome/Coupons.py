from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Self, TypeVar, overload

import numpy as np

from .. import dates, rates
from ..rates import (
    Rate,
    RateConvention,
)


@dataclass(slots=True)
class Coupon:
    amortization: float
    interest: float
    residual: float
    start_date: date
    end_date: date
    accrue_rate_convention: RateConvention
    context: dates.AccrualContext | None = field(default=None, kw_only=True)

    flow: float = field(init=False)
    wf: float = field(init=False)
    accrue_rate: Rate = field(init=False)

    def __post_init__(self):
        self._validate_inputs()
        self.amortization = float(self.amortization)
        self.interest = float(self.interest)
        self.flow = self.amortization + self.interest
        self.residual = float(self.residual)
        self.wf = (self.residual + self.interest) / self.residual
        self.accrue_rate = Rate.from_wealth_factor(
            self.accrue_rate_convention,
            self.wf,
            self.start_date,
            self.end_date,
            context=self.context,
        )

    def _validate_inputs(self):
        if not isinstance(self.amortization, (float, int)):
            raise TypeError(
                f"Amortization must be an int or float. Got {type(self.amortization)}"
            )
        if not isinstance(self.residual, (float, int)):
            raise TypeError(
                f"Residual must be an int or float. Got {type(self.residual)}"
            )
        if self.residual <= 0:
            raise ValueError(f"Residual must be greater than 0. Got {self.residual}")
        if self.residual < self.amortization:
            raise ValueError(
                f"Amortization cannot be greater than residual. Amortization: {self.amortization}, Residual: {self.residual}"
            )

        if not isinstance(self.interest, (float, int)):
            raise TypeError(
                f"Interest must be an int or float. Got {type(self.interest)}"
            )

        if not isinstance(self.start_date, date):
            raise TypeError(
                f"Start date must be of type date. Got {type(self.start_date)}"
            )
        if not isinstance(self.end_date, date):
            raise TypeError(f"End date must be of type date. Got {type(self.end_date)}")
        if self.start_date >= self.end_date:
            raise ValueError(
                f"Start date must be earlier than end date. Start date: {self.start_date}, End date: {self.end_date}"
            )

        if not isinstance(self.accrue_rate_convention, rates.RateConvention):
            raise TypeError(
                f"accrue_rate_convention must be an instance of rates.RateConvention. Got {type(self.accrue_rate_convention)}"
            )

    def copy(self) -> Self:
        return Coupon(
            self.amortization,
            self.interest,
            self.residual,
            self.start_date,
            self.end_date,
            self.accrue_rate.rate_convention.copy(),
            context=self.context,
        )

    def get_accrued_interest(self, date: date, accrue_rate: Rate = None) -> float:
        accrue_rate = self.accrue_rate if accrue_rate is None else accrue_rate
        if date >= self.end_date or date <= self.start_date:
            return 0
        accrued_interest = accrue_rate.get_accrued_interest(
            self.residual, self.start_date, date, context=self.context
        )
        return accrued_interest

    def __copy__(self) -> Self:
        return self.copy()


_T = TypeVar("_T")


def uniform(values: tuple[_T, ...], plural: str) -> _T:
    """Return the common value, including None for an inapplicable field."""
    first = values[0]
    if any(x != first for x in values[1:]):
        raise ValueError(
            f"Coupon terms differ. Use bond.{plural} for individual values."
        )
    return first


class CouponSequence(Sequence[_T]):
    """Sequence view of a bond's contractual coupons, in payment order."""

    __slots__ = ()
    coupons: list[_T]

    def __len__(self) -> int:
        return len(self.coupons)

    def __iter__(self) -> Iterator[_T]:
        return iter(self.coupons)

    @overload
    def __getitem__(self, key: int) -> _T: ...

    @overload
    def __getitem__(self, key: slice) -> list[_T]: ...

    def __getitem__(self, key):
        return self.coupons[key]

    @property
    def spreads(self) -> tuple[Rate | None, ...]:
        return tuple(getattr(c, "spread", None) for c in self)

    @property
    def spread(self) -> Rate | None:
        return uniform(self.spreads, "spreads")


@dataclass(slots=True)
class Coupons(CouponSequence[Coupon]):
    coupons: list[Coupon]

    first_start_date: date = field(init=False, default=None)
    flows: np.ndarray = field(init=False, default=None)
    end_dates: list[date] = field(init=False, default=None)
    check_residuals: bool = field(init=True, default=None)

    def __post_init__(self):
        if not isinstance(self.coupons, list):
            raise TypeError(f"coupons must be of type list. Got {type(self.coupons)}")
        for c in self.coupons:
            if not isinstance(c, Coupon):
                raise TypeError(
                    f"coupons elements must be of type Coupon. Got {type(c)}"
                )
        if not self.coupons:
            raise ValueError("A coupon table must contain at least one coupon.")
        self.sort()
        if self.check_residuals:
            self._validate_residuals()

    def copy(self) -> Self:
        return Coupons(
            [c.copy() for c in self.coupons], check_residuals=self.check_residuals
        )

    def __copy__(self) -> Self:
        return self.copy()

    def sort(self):
        self.coupons = sorted(self.coupons, key=lambda c: c.start_date)
        self.first_start_date = self.coupons[0].start_date
        self.flows = self.get_flows()
        self.end_dates = self.get_end_dates()

    def _validate_residuals(self):
        for i in range(len(self.coupons)):
            calculated_residual = sum(
                [self.coupons[j].amortization for j in range(i, len(self.coupons))]
            )
            # Remaining amortizations must repay the residual (within 1%), both ways.
            if (
                abs(
                    round(calculated_residual, 1) / round(self.coupons[i].residual, 1)
                    - 1
                )
                > 1 / 100
            ):
                raise ValueError(
                    f"Residual of coupon {i} is {self.coupons[i].residual} but sum of remaining amortizations is {calculated_residual}"
                )

    def get_accrue_rate(self) -> Rate:
        return self.coupons[0].accrue_rate

    def get_flows(self) -> np.ndarray:
        return np.array([c.flow for c in self.coupons])

    def get_remaining_flows(self, date: date) -> np.ndarray:
        return self.flows[bisect_right(self.end_dates, date) :].copy()

    def get_flows_between_dates(self, t1, t2) -> np.ndarray:
        return np.array([c.flow for c in self.coupons if t1 < c.end_date <= t2])

    def get_end_dates(self) -> list[date]:
        return [c.end_date for c in self.coupons]

    def get_remaining_end_dates(self, date: date) -> list[date]:
        return self.end_dates[bisect_right(self.end_dates, date) :]

    def get_flows_maturities(self, date: date):
        return dates.ActualDayCountConvention.get_day_count(date, self.end_dates)

    def get_current_coupon(self, date: date) -> Coupon:
        for c in self.coupons:
            if c.start_date <= date and c.end_date > date:
                return c
        return None

    def get_residual_amount(self, date: date) -> float:
        current_coupon = self.get_current_coupon(date)
        residual = current_coupon.residual
        return residual

    def get_accrued_interest(self, date: date, rate: Rate = None) -> float:
        cc = self.get_current_coupon(date)
        return cc.get_accrued_interest(date, accrue_rate=rate)

    def adjust_to_notional(self, notional: float):
        """Rescale the coupons in place so the first residual is `notional`.

        Amortizations, interests, residuals and flows all scale by the same ratio;
        the accrual rates and wealth factors do not change.
        """
        coupons_notional = self.coupons[0].residual
        ratio = notional / coupons_notional
        n = 0
        for coupon in self.coupons:
            coupon.amortization *= ratio
            coupon.interest *= ratio
            coupon.residual *= ratio
            coupon.flow = coupon.amortization + coupon.interest
            n += coupon.amortization
        self.flows = self.get_flows()
        if self.check_residuals:
            if abs(round(float(n), 1) / round(float(notional), 1) - 1) >= 1 / 100:
                raise ValueError(
                    f"Could not adjust to notional {notional}. Sum of amortization is {n}."
                )
            self._validate_residuals()
