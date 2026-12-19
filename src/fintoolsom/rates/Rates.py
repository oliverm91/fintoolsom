from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Self
import numpy as np

from ..dates import AccrualContext, Actual365, FixedBasis, TimeFraction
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


_INTEREST = {
    LinearInterestConvention: Linear(),
    CompoundedInterestConvention: Compounded(),
    ExponentialInterestConvention: Continuous(),
}


@dataclass(frozen=True, slots=True)
class RateConvention:
    """Compounding rule and time fraction, defaulting to annual Act/365."""

    interest_convention: InterestConventionBase | type[InterestConventionBase] = field(
        default=CompoundedInterestConvention, compare=False
    )
    time_fraction: TimeFraction = Actual365()
    compounding: InterestConventionBase = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.time_fraction, TimeFraction):
            raise TypeError("Expected a TimeFraction instance.")
        rule = self.interest_convention
        if isinstance(rule, type):
            rule = _INTEREST.get(rule) or rule()
        elif type(rule) in _INTEREST:
            rule = _INTEREST[type(rule)]
        if not isinstance(rule, InterestConventionBase):
            raise TypeError("Expected an interest convention.")
        object.__setattr__(self, "compounding", rule)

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


@dataclass(slots=True, frozen=True)
class Rate:
    """A decimal rate (0.05 for 5%) quoted in a rate convention."""

    rate_convention: RateConvention
    rate: float

    def __post_init__(self):
        if self.rate is None:
            raise TypeError("Expected a decimal rate.")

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
