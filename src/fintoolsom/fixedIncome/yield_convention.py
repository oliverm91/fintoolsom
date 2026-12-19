"""Yield conventions and nominal schedules shared by bond markets."""

from dataclasses import dataclass
from datetime import date
from typing import Self

from ..dates import AccrualContext, Tenor
from ..rates import US_BOND_YIELD, Compounded, RateConvention


@dataclass(frozen=True, slots=True)
class BondYieldConvention:
    """Yield basis and nominal coupon schedule, independent of compounding."""

    rate_convention: RateConvention = US_BOND_YIELD
    frequency: int = 2
    reference_dates: tuple[date, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rate_convention, RateConvention):
            raise TypeError("Expected a RateConvention.")
        context = AccrualContext(self.frequency, reference_dates=self.reference_dates)
        if self.frequency is None or (not context.boundaries and 12 % self.frequency):
            raise ValueError("Supply reference_dates for a non-monthly schedule.")
        object.__setattr__(self, "reference_dates", context.boundaries)

    @classmethod
    def from_rate_convention(cls, convention: RateConvention) -> Self:
        rule = convention.compounding
        return cls(convention, rule.frequency if isinstance(rule, Compounded) else 2)

    def get_context(self, start: date, maturity: date) -> AccrualContext:
        refs = self.reference_dates
        if not refs:
            # Anchor each date to maturity to avoid drift after short months.
            step = Tenor(f"{12 // self.frequency}m")
            backwards = [maturity]
            while backwards[-1] > start:
                backwards.append(
                    step.get_unadjusted_maturity(
                        maturity, forward=False, periods=len(backwards)
                    )
                )
            refs = tuple(reversed(backwards))
        if refs[0] > start or refs[-1] < maturity:
            raise ValueError("Reference dates must cover the life of the bond.")
        return AccrualContext(
            self.frequency, termination_date=maturity, reference_dates=refs
        )
