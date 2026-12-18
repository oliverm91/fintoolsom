import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Self
import numpy as np

from ..dates import (
    AccrualContext,
    ActualDayCountConvention,
    DayCountConventionBase,
    TimeFraction,
    FixedBasis,
    ActualFixed,
    Actual30,
    Actual360,
    Actual364,
    Actual365,
    Actual36525,
    Thirty360BondBasis,
    Thirty360US,
    ThirtyE360,
    ThirtyE360ISDA,
)
from ..dates.time_fractions import DateArg


class InterestConventionBase(ABC):
    __slots__ = ()
    # Term coupons may need to accrue a fixing over a different window.
    linear_accrual = False

    @classmethod
    def get_df_derivative(cls, rate_value, time_fraction):
        """First derivative of the discount factor with respect to the quoted rate."""
        raise NotImplementedError

    @classmethod
    def get_df_second_derivative(cls, rate_value, time_fraction):
        """Second derivative with respect to the quoted rate."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_wf_from_rate(
        rate_value: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        pass

    @abstractmethod
    def _strfy() -> str:
        pass

    @classmethod
    def __str__(cls) -> str:
        return cls._strfy()

    @staticmethod
    @abstractmethod
    def get_rate_from_wf(
        wf: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        pass

    @classmethod
    def get_df_from_rate(
        cls, rate_value: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return 1 / cls.get_wf_from_rate(rate_value, time_fraction)

    @classmethod
    def get_rate_from_df(
        cls, df: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return cls.get_rate_from_wf(1 / df, time_fraction)


class LinearInterestConvention(InterestConventionBase):
    __slots__ = ()
    linear_accrual = True

    @classmethod
    def get_df_derivative(cls, rate_value, time_fraction):
        return -time_fraction * cls.get_df_from_rate(rate_value, time_fraction) ** 2

    @classmethod
    def get_df_second_derivative(cls, rate_value, time_fraction):
        return (
            2 * time_fraction**2 * cls.get_df_from_rate(rate_value, time_fraction) ** 3
        )

    @staticmethod
    def get_wf_from_rate(
        rate_value: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return 1 + rate_value * time_fraction

    @staticmethod
    def get_rate_from_wf(
        wf: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return (wf - 1) / time_fraction

    @staticmethod
    def _strfy():
        return "lin"


class CompoundedInterestConvention(InterestConventionBase):
    __slots__ = ()

    @classmethod
    def get_df_derivative(cls, rate_value, time_fraction):
        return (
            -time_fraction
            * cls.get_df_from_rate(rate_value, time_fraction)
            / (1 + rate_value)
        )

    @classmethod
    def get_df_second_derivative(cls, rate_value, time_fraction):
        return (
            time_fraction
            * (time_fraction + 1)
            * cls.get_df_from_rate(rate_value, time_fraction)
            / (1 + rate_value) ** 2
        )

    @staticmethod
    def get_wf_from_rate(
        rate_value: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return (1 + rate_value) ** time_fraction

    @staticmethod
    def get_rate_from_wf(
        wf: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return wf ** (1 / time_fraction) - 1

    @staticmethod
    def _strfy():
        return "comp"


class ExponentialInterestConvention(InterestConventionBase):
    __slots__ = ()

    @classmethod
    def get_df_derivative(cls, rate_value, time_fraction):
        return -time_fraction * cls.get_df_from_rate(rate_value, time_fraction)

    @classmethod
    def get_df_second_derivative(cls, rate_value, time_fraction):
        return time_fraction**2 * cls.get_df_from_rate(rate_value, time_fraction)

    @staticmethod
    def get_wf_from_rate(
        rate_value: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return np.exp(rate_value * time_fraction)

    @staticmethod
    def get_rate_from_wf(
        wf: float | np.ndarray, time_fraction: float | np.ndarray
    ) -> float | np.ndarray:
        return np.log(wf) / time_fraction

    @staticmethod
    def _strfy():
        return "exp"


@dataclass(frozen=True, slots=True)
class Linear(LinearInterestConvention):
    """Simple interest over the quoted time fraction."""


@dataclass(frozen=True, slots=True)
class Continuous(ExponentialInterestConvention):
    """Continuous compounding."""


@dataclass(frozen=True, slots=True)
class Compounded(CompoundedInterestConvention):
    """Nominal annual rate compounded `frequency` times per year."""

    frequency: int = 1

    def __post_init__(self):
        if type(self.frequency) is not int or self.frequency <= 0:
            raise ValueError("frequency must be a positive integer.")

    def get_wf_from_rate(self, rate_value, time_fraction):
        m = self.frequency
        if m == 1:
            return CompoundedInterestConvention.get_wf_from_rate(
                rate_value, time_fraction
            )
        if np.any(rate_value <= -m):
            raise ValueError("Rate must be greater than -frequency.")
        return np.exp((m * time_fraction) * np.log1p(rate_value / m))

    def get_rate_from_wf(self, wf, time_fraction):
        if self.frequency == 1:
            return CompoundedInterestConvention.get_rate_from_wf(wf, time_fraction)
        return self.frequency * np.expm1(np.log(wf) / (self.frequency * time_fraction))

    def get_df_from_rate(self, rate_value, time_fraction):
        return 1 / self.get_wf_from_rate(rate_value, time_fraction)

    def get_rate_from_df(self, df, time_fraction):
        return self.get_rate_from_wf(1 / df, time_fraction)

    def get_df_derivative(self, rate_value, time_fraction):
        return (
            -time_fraction
            * self.get_df_from_rate(rate_value, time_fraction)
            / (1 + rate_value / self.frequency)
        )

    def get_df_second_derivative(self, rate_value, time_fraction):
        m = self.frequency
        return (
            time_fraction
            * (time_fraction + 1 / m)
            * self.get_df_from_rate(rate_value, time_fraction)
            / (1 + rate_value / m) ** 2
        )

    def __str__(self):
        return "comp" if self.frequency == 1 else f"comp({self.frequency})"


_ACTUAL = {
    tf.base: tf
    for tf in (Actual30(), Actual360(), Actual364(), Actual365(), Actual36525())
}
_THIRTY = {
    tf.day_count: tf
    for tf in (Thirty360BondBasis(), Thirty360US(), ThirtyE360(), ThirtyE360ISDA())
}
_INTEREST = {
    LinearInterestConvention: Linear(),
    CompoundedInterestConvention: Compounded(),
    ExponentialInterestConvention: Continuous(),
}


def _legacy_basis(day_count, base):
    if not isinstance(day_count, type):
        day_count = type(day_count)
    if day_count is ActualDayCountConvention:
        return _ACTUAL.get(base) or ActualFixed(base)
    if base == 360 and day_count in _THIRTY:
        return _THIRTY[day_count]
    if not issubclass(day_count, DayCountConventionBase):
        raise TypeError("Expected a day-count convention or time fraction.")
    return FixedBasis(day_count, base)


@dataclass(frozen=True, slots=True, init=False)
class RateConvention:
    """Compounding rule and time basis. The legacy (interest, day count, base)
    constructor is equivalent to passing a fixed time fraction.
    """

    interest_convention: InterestConventionBase | type[InterestConventionBase] = field(
        compare=False
    )
    time_fraction: TimeFraction
    compounding: InterestConventionBase = field(init=False, repr=False)

    def __init__(
        self,
        interest_convention=CompoundedInterestConvention,
        day_count_convention=None,
        time_fraction_base=None,
        *,
        time_fraction=None,
    ):
        if isinstance(day_count_convention, TimeFraction):
            if time_fraction is not None:
                raise TypeError("Specify time_fraction only once.")
            time_fraction, day_count_convention = day_count_convention, None
        if time_fraction is not None:
            if day_count_convention is not None or time_fraction_base is not None:
                raise TypeError(
                    "A time fraction already defines its day count and basis."
                )
            if not isinstance(time_fraction, TimeFraction):
                raise TypeError("Expected a TimeFraction instance.")
        else:
            time_fraction = _legacy_basis(
                day_count_convention or ActualDayCountConvention,
                365 if time_fraction_base is None else time_fraction_base,
            )
        rule = interest_convention
        if isinstance(rule, type):
            rule = _INTEREST.get(rule) or rule()
        elif type(rule) in _INTEREST:
            rule = _INTEREST[type(rule)]
        if not isinstance(rule, InterestConventionBase):
            raise TypeError("Expected an interest convention.")
        object.__setattr__(self, "interest_convention", interest_convention)
        object.__setattr__(self, "compounding", rule)
        object.__setattr__(self, "time_fraction", time_fraction)

    @property
    def day_count_convention(self):
        """Legacy accessor for fixed bases."""
        return self.time_fraction.day_count

    @property
    def time_fraction_base(self):
        """Legacy accessor for fixed bases."""
        return self.time_fraction.base

    def get_time_fraction(
        self,
        start_date: DateArg,
        end_date: DateArg,
        *,
        context: AccrualContext | None = None,
    ):
        return self.time_fraction.get_time_fraction(
            start_date, end_date, context=context
        )

    def get_wealth_factor(self, rate, start_date, end_date, *, context=None):
        return self.compounding.get_wf_from_rate(
            rate, self.get_time_fraction(start_date, end_date, context=context)
        )

    def get_discount_factor(self, rate, start_date, end_date, *, context=None):
        return self.compounding.get_df_from_rate(
            rate, self.get_time_fraction(start_date, end_date, context=context)
        )

    def get_rate_from_df(self, df, start_date, end_date, *, context=None):
        return self.compounding.get_rate_from_df(
            df, self.get_time_fraction(start_date, end_date, context=context)
        )

    def get_rate_from_wf(self, wf, start_date, end_date, *, context=None):
        return self.compounding.get_rate_from_wf(
            wf, self.get_time_fraction(start_date, end_date, context=context)
        )

    def __copy__(self) -> Self:
        return self.copy()

    def copy(self) -> Self:
        return RateConvention(self.interest_convention, self.time_fraction)

    def __str__(self):
        tf = self.time_fraction
        basis = (
            f"{tf.day_count.__str__()}/{tf.base}"
            if isinstance(tf, FixedBasis)
            else type(tf).__name__
        )
        return f"{self.compounding}/{basis}"


_RATE_VALUE_DEPRECATION = "Rate.rate_value is deprecated; use Rate.rate instead."


def _warn_rate_value() -> None:
    warnings.warn(_RATE_VALUE_DEPRECATION, DeprecationWarning, stacklevel=3)


@dataclass(slots=True, init=False)
class Rate:
    """An interest rate value quoted in a rate convention.

    Parameters
    ----------
    rate_convention : RateConvention
        Interest convention, day count and time-fraction base of the rate.
    rate : float
        Rate value as a decimal (``0.05`` for 5%).
    rate_value : float, optional
        Deprecated keyword alias of `rate`; emits a ``DeprecationWarning``.

    Raises
    ------
    TypeError
        If neither or both of `rate` and `rate_value` are given.
    """

    rate_convention: RateConvention
    rate: float

    def __init__(
        self,
        rate_convention: RateConvention,
        rate: float | None = None,
        *,
        rate_value: float | None = None,
    ):
        if rate_value is not None:
            _warn_rate_value()
            if rate is not None:
                raise TypeError(
                    "Pass either rate or rate_value (deprecated), not both."
                )
            rate = rate_value
        if rate is None:
            raise TypeError("Rate() missing required argument: 'rate'.")
        self.rate_convention = rate_convention
        self.rate = rate

    @property
    def rate_value(self) -> float:
        """Deprecated alias of :attr:`rate`; emits a ``DeprecationWarning``."""
        _warn_rate_value()
        return self.rate

    @rate_value.setter
    def rate_value(self, value: float) -> None:
        _warn_rate_value()
        self.rate = value

    def __copy__(self) -> Self:
        return self.copy()

    def copy(self) -> Self:
        return Rate(self.rate_convention.copy(), self.rate)

    @classmethod
    def from_discount_factor(
        cls,
        rate_convention: RateConvention,
        df: float,
        start_date: date,
        end_date: date,
        *,
        context=None,
    ) -> Self:
        value = rate_convention.get_rate_from_df(
            df, start_date, end_date, context=context
        )
        return cls(rate_convention, float(value))

    @classmethod
    def from_wealth_factor(
        cls,
        rate_convention: RateConvention,
        wf: float,
        start_date: date,
        end_date: date,
        *,
        context=None,
    ) -> Self:
        value = rate_convention.get_rate_from_wf(
            wf, start_date, end_date, context=context
        )
        return cls(rate_convention, float(value))

    @staticmethod
    def _context(termination_date, context):
        if termination_date is None:
            return context
        if context is not None:
            raise TypeError("Pass termination_date within context or separately.")
        return AccrualContext(termination_date=termination_date)

    def get_wealth_factor(
        self,
        start_date: DateArg,
        end_date: DateArg,
        termination_date: date | None = None,
        *,
        context: AccrualContext | None = None,
    ) -> float | np.ndarray:
        return self.rate_convention.get_wealth_factor(
            self.rate,
            start_date,
            end_date,
            context=self._context(termination_date, context),
        )

    def get_discount_factor(
        self,
        start_date: DateArg,
        end_date: DateArg,
        termination_date: date | None = None,
        *,
        context: AccrualContext | None = None,
    ) -> float | np.ndarray:
        return self.rate_convention.get_discount_factor(
            self.rate,
            start_date,
            end_date,
            context=self._context(termination_date, context),
        )

    def get_accrued_interest(
        self,
        n: float | np.ndarray,
        start_date: DateArg,
        end_date: DateArg,
        termination_date: date | None = None,
        *,
        context: AccrualContext | None = None,
    ) -> float | np.ndarray:
        return n * (
            self.get_wealth_factor(
                start_date, end_date, termination_date, context=context
            )
            - 1
        )

    def with_rate(self, rate: float) -> Self:
        return type(self)(self.rate_convention, rate)

    def bump_bps(self, bps: float) -> Self:
        return self.with_rate(self.rate + bps / 10_000)

    def convert_to(
        self,
        rate_convention: RateConvention,
        start_date: date,
        end_date: date,
        *,
        context=None,
    ) -> Self:
        """Return an equivalent rate preserving the wealth factor over this period."""
        wf = self.get_wealth_factor(start_date, end_date, context=context)
        return self.from_wealth_factor(
            rate_convention, wf, start_date, end_date, context=context
        )

    def convert_rate_convention(
        self, rate_convention: RateConvention, start_date: date, end_date: date
    ):
        converted = self.convert_to(rate_convention, start_date, end_date)
        self.rate_convention = converted.rate_convention
        self.rate = converted.rate
