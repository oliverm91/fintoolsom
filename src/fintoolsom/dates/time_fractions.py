"""Scalar and vector accrual fractions, including schedule-dependent conventions."""

import calendar
from abc import ABC, abstractmethod
from bisect import bisect_right, bisect_left
from dataclasses import dataclass
from datetime import date
from math import isfinite

import numpy as np

from .date_counts import (
    ActualDayCountConvention,
    DayCountConventionBase,
    Days30ADayCountConvention,
    Days30EDayCountConvention,
    Days30EISDADayCountConvention,
    Days30UDayCountConvention,
    _d1_d2_30e_360_isda,
)

DateArg = date | list[date]


@dataclass(frozen=True, slots=True)
class AccrualContext:
    """Schedule information for a single accrual or a vector of accruals.

    Supply a reference period or all nominal boundaries covering the accruals.
    """

    frequency: int | None = None
    reference_start: date | None = None
    reference_end: date | None = None
    termination_date: date | None = None
    reference_dates: tuple[date, ...] = ()

    def __post_init__(self):
        if self.frequency is not None and (
            type(self.frequency) is not int or self.frequency < 1
        ):
            raise ValueError("frequency must be a positive integer.")
        dates = tuple(self.reference_dates)
        if self.reference_start is not None or self.reference_end is not None:
            if dates or self.reference_start is None or self.reference_end is None:
                raise ValueError("Provide a complete reference period or a schedule.")
            dates = (self.reference_start, self.reference_end)
        if dates and (len(dates) < 2 or any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("Reference dates must be strictly increasing.")
        object.__setattr__(self, "reference_dates", tuple(self.reference_dates))

    @property
    def boundaries(self):
        if self.reference_start is not None:
            return self.reference_start, self.reference_end
        return self.reference_dates


class TimeFraction(ABC):
    __slots__ = ()

    def get_time_fraction(
        self,
        start_date: DateArg,
        end_date: DateArg,
        *,
        context: AccrualContext | None = None,
    ) -> float | np.ndarray:
        if isinstance(start_date, date) and isinstance(end_date, date):
            return self._fraction(start_date, end_date, context)
        if isinstance(start_date, date):
            pairs = ((start_date, e) for e in end_date)
        elif isinstance(end_date, date):
            pairs = ((s, end_date) for s in start_date)
        else:
            pairs = zip(start_date, end_date, strict=True)
        return np.fromiter(
            (self._fraction(s, e, context) for s, e in pairs), dtype=float
        )

    def _fraction(self, start, end, context):
        return self.get_day_count_factor(start, end)

    @abstractmethod
    def get_day_count_factor(self, start_date: date, end_date: date) -> float:
        pass

    def get_coupon_factor(self, start_date, end_date, *, context=None):
        return self.get_time_fraction(start_date, end_date, context=context)


@dataclass(frozen=True, slots=True)
class FixedBasis(TimeFraction):
    """Adapt a day-count class and constant denominator."""

    day_count: type[DayCountConventionBase]
    base: float

    def __post_init__(self):
        if not isfinite(self.base) or self.base <= 0:
            raise ValueError("base must be positive and finite.")

    def get_time_fraction(self, start_date, end_date, *, context=None):
        if context is None or context.termination_date is None:
            return self.day_count.get_time_fraction(start_date, end_date, self.base)
        return self.day_count.get_time_fraction(
            start_date, end_date, self.base, termination_date=context.termination_date
        )

    def get_day_count_factor(self, start_date, end_date):
        return self.get_time_fraction(start_date, end_date)


class ActualFixed(FixedBasis):
    __slots__ = ()

    def __init__(self, base):
        super().__init__(ActualDayCountConvention, base)


class Actual30(ActualFixed):
    __slots__ = ()

    def __init__(self):
        super().__init__(30)


class Actual360(ActualFixed):
    __slots__ = ()

    def __init__(self):
        super().__init__(360)


class Actual364(ActualFixed):
    __slots__ = ()

    def __init__(self):
        super().__init__(364)


class Actual365(ActualFixed):
    __slots__ = ()

    def __init__(self):
        super().__init__(365)


class Actual36525(ActualFixed):
    __slots__ = ()

    def __init__(self):
        super().__init__(365.25)


class Thirty360US(FixedBasis):
    __slots__ = ()

    def __init__(self):
        super().__init__(Days30UDayCountConvention, 360)


class TF_30_360Base(TimeFraction):
    """Compatibility hook for custom 30/360 day adjustment rules."""

    __slots__ = ()

    @abstractmethod
    def get_d_1_and_2(self, start_date: date, end_date: date) -> tuple[int, int]:
        """Return adjusted day numbers for the two endpoints."""

    def get_day_count_factor(self, start_date, end_date):
        d1, d2 = self.get_d_1_and_2(start_date, end_date)
        months = (
            (end_date.year - start_date.year) * 12 + end_date.month - start_date.month
        )
        return (30 * months + d2 - d1) / 360


class Thirty360BondBasis(FixedBasis, TF_30_360Base):
    __slots__ = ()

    def __init__(self):
        super().__init__(Days30ADayCountConvention, 360)

    def get_d_1_and_2(self, start_date, end_date):
        d = min(30, start_date.day)
        return d, min(30, end_date.day) if d == 30 else end_date.day


class ThirtyE360(FixedBasis, TF_30_360Base):
    __slots__ = ()

    def __init__(self):
        super().__init__(Days30EDayCountConvention, 360)

    def get_d_1_and_2(self, start_date, end_date):
        return min(30, start_date.day), min(30, end_date.day)


@dataclass(frozen=True, slots=True, init=False)
class ThirtyE360ISDA(FixedBasis, TF_30_360Base):
    termination_date: date | None

    def __init__(self, termination_date=None):
        FixedBasis.__init__(self, Days30EISDADayCountConvention, 360)
        object.__setattr__(self, "termination_date", termination_date)

    def get_time_fraction(self, start_date, end_date, *, context=None):
        termination = (context and context.termination_date) or self.termination_date
        return self.day_count.get_time_fraction(
            start_date, end_date, 360, termination_date=termination
        )

    def get_d_1_and_2(self, start_date, end_date):
        return _d1_d2_30e_360_isda(
            start_date, end_date, end_date == self.termination_date
        )


def _feb_29_count(start_date: date, end_date: date) -> int:
    """Leap days in (start_date, end_date]."""
    if start_date > end_date:
        return -_feb_29_count(end_date, start_date)
    return sum(
        1
        for year in range(start_date.year, end_date.year + 1)
        if calendar.isleap(year) and start_date < date(year, 2, 29) <= end_date
    )


@dataclass(frozen=True, slots=True)
class Actual365L(TimeFraction):
    def _fraction(self, start, end, context):
        if context is None or not context.frequency:
            raise ValueError("Actual/365L requires a frequency.")
        if context.frequency == 1:
            leap = _feb_29_count(start, end)
        else:
            period_end = next((d for d in context.boundaries[1:] if d >= end), end)
            leap = calendar.isleap(period_end.year)
        return (end - start).days / (366 if leap else 365)

    def get_day_count_factor(self, start_date, end_date, frequency):
        return self._fraction(start_date, end_date, AccrualContext(frequency))


@dataclass(frozen=True, slots=True)
class NL360(TimeFraction):
    def get_day_count_factor(self, start_date, end_date):
        return (
            (end_date - start_date).days - _feb_29_count(start_date, end_date)
        ) / 360


@dataclass(frozen=True, slots=True)
class NL365(TimeFraction):
    def get_day_count_factor(self, start_date, end_date):
        return (
            (end_date - start_date).days - _feb_29_count(start_date, end_date)
        ) / 365


@dataclass(frozen=True, slots=True)
class ActualActualISDA(TimeFraction):
    def get_day_count_factor(self, start_date, end_date):
        if end_date < start_date:
            return -self.get_day_count_factor(end_date, start_date)
        t = start_date
        value = 0.0
        while t < end_date:
            stop = end_date if t.year == end_date.year else date(t.year + 1, 1, 1)
            value += (stop - t).days / (366 if calendar.isleap(t.year) else 365)
            t = stop
        return value


@dataclass(frozen=True, slots=True)
class ActualActualICMA(TimeFraction):
    """Sum the portions of nominal coupon periods, each worth 1/frequency."""

    def _fraction(self, start, end, context):
        if context is None or not context.frequency or not context.boundaries:
            raise ValueError(
                "Actual/Actual ICMA requires frequency and reference dates."
            )
        dates = context.boundaries
        if start > end:
            return -self._fraction(end, start, context)
        if start < dates[0] or end > dates[-1]:
            raise ValueError("Reference periods do not cover the accrual dates.")
        if start == end:
            return 0.0
        # Only the two boundary periods can be partial. Count full periods
        # directly so pricing a long vector avoids scanning it for each flow.
        first = bisect_right(dates, start) - 1
        last = bisect_left(dates, end)
        first_days = (dates[first + 1] - dates[first]).days
        if last == first + 1:
            return (end - start).days / (context.frequency * first_days)
        left = (dates[first + 1] - start).days / first_days
        right = (end - dates[last - 1]).days / (dates[last] - dates[last - 1]).days
        full_periods = last - first - 2
        return (left + full_periods + right) / context.frequency

    def get_day_count_factor(
        self, start_date, end_date, frequency, period_start=None, period_end=None
    ):
        if start_date == end_date:
            return 0.0
        return self._fraction(
            start_date,
            end_date,
            AccrualContext(
                frequency, period_start or start_date, period_end or end_date
            ),
        )


# Compatibility with the original names, including the historical 365.25 spelling.
TimeFractionBase = TimeFraction
TF_Actual30 = Actual30
TF_Actual360 = Actual360
TF_Actual364 = Actual364
TF_Actual365 = Actual365
TF_Actual360_25 = Actual36525
TF_30_360BondBasis = Thirty360BondBasis
TF_30E_360 = ThirtyE360
TF_30E_360ISDA = ThirtyE360ISDA
TF_ActualActualISDA = ActualActualISDA
TF_ActualActualICMA = ActualActualICMA
TF_Actual365_Long = Actual365L
TF_NL_360 = NL360
TF_NL_365 = NL365
