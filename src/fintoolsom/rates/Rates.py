import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Self
import numpy as np

from ..dates import DayCountConventionBase, ActualDayCountConvention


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


@dataclass(slots=True)
class RateConvention:
    interest_convention: InterestConventionBase = field(
        default=CompoundedInterestConvention
    )
    day_count_convention: DayCountConventionBase = field(
        default=ActualDayCountConvention
    )  # Replaced by time_fraction_convention: TimeFractionBase
    time_fraction_base: int = field(default=365)  # Dissapears in next Update

    def __copy__(self) -> Self:
        return self.copy()

    def copy(self) -> Self:
        return RateConvention(
            interest_convention=self.interest_convention,
            day_count_convention=self.day_count_convention,
            time_fraction_base=self.time_fraction_base,
        )

    def __str__(self) -> str:
        # The conventions are classes: str() of a class ignores its __str__ classmethod.
        return (
            self.interest_convention.__str__()
            + "/"
            + self.day_count_convention.__str__()
            + "/"
            + str(self.time_fraction_base)
        )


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

    def get_wealth_factor(
        self,
        start_date: date | list[date],
        end_date: date | list[date],
        termination_date: date | None = None,
    ) -> float | np.ndarray:
        """Wealth factor from `start_date` to `end_date`.

        `termination_date` is the schedule's last date, for day counts with a rule
        for it (30E/360 ISDA keeps an end on the last of February that is it).
        """
        tfb = self.rate_convention.time_fraction_base
        dcc = self.rate_convention.day_count_convention
        if termination_date is None:
            tf = dcc.get_time_fraction(start_date, end_date, tfb)
        else:
            tf = dcc.get_time_fraction(
                start_date, end_date, tfb, termination_date=termination_date
            )
        return self.rate_convention.interest_convention.get_wf_from_rate(self.rate, tf)

    def get_discount_factor(
        self,
        start_date: date | list[date],
        end_date: date | list[date],
        termination_date: date | None = None,
    ) -> float | np.ndarray:
        wf = self.get_wealth_factor(start_date, end_date, termination_date)
        df = 1 / wf
        return df

    def get_accrued_interest(
        self,
        n: float | np.ndarray,
        start_date: date | list[date],
        end_date: date | list[date],
        termination_date: date | None = None,
    ) -> float | np.ndarray:
        wf = self.get_wealth_factor(start_date, end_date, termination_date)
        interest = n * (wf - 1)
        return interest

    def convert_rate_convention(
        self, rate_convention: RateConvention, start_date: date, end_date: date
    ):
        current_wf = self.get_wealth_factor(start_date, end_date)
        self.rate_convention = rate_convention
        new_tf = self.rate_convention.day_count_convention.get_time_fraction(
            start_date, end_date, self.rate_convention.time_fraction_base
        )
        self.rate = self.rate_convention.interest_convention.get_rate_from_wf(
            current_wf, new_tf
        )
