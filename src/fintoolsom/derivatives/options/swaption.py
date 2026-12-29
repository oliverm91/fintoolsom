"""European interest-rate swaptions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING

from ...cashflows.legs import FixedLeg, FloatingLeg
from ...dates import AdjustmentDateConventionBase, ModifiedFollowingConvention, Term
from ...market.conventions import PaymentFrequency
from ...rates import Rate
from ..swaps import Swap, fixed_leg, floating_leg

if TYPE_CHECKING:
    from ...market.currencies import Currency
    from ...market.index import InterestIndex


class SwaptionSettlement(StrEnum):
    PHYSICAL = "physical"
    CASH_PAR_YIELD = "cash_par_yield"


@dataclass(frozen=True)
class Swaption:
    """European swaption giving the right to enter ``swap`` at ``expiry_date``.

    A *payer* swaption pays fixed and receives floating on the underlying swap;
    a *receiver* swaption receives fixed and pays floating.
    """

    swap: Swap
    expiry_date: date
    is_buy: bool = True
    settlement_type: SwaptionSettlement = SwaptionSettlement.PHYSICAL

    def __post_init__(self):
        if isinstance(self.settlement_type, str):
            object.__setattr__(
                self, "settlement_type", SwaptionSettlement(self.settlement_type)
            )
        rec, pay = self.swap.receive_leg, self.swap.pay_leg
        is_payer = isinstance(pay, FixedLeg) and isinstance(rec, FloatingLeg)
        is_receiver = isinstance(rec, FixedLeg) and isinstance(pay, FloatingLeg)
        if not (is_payer or is_receiver):
            raise ValueError(
                "Swaption underlying swap must have one fixed leg and one floating leg"
            )
        if rec.currency != pay.currency:
            raise ValueError("Swaption underlying swap must be single-currency")
        if self.expiry_date > min(rec.start_dates[0], pay.start_dates[0]):
            raise ValueError(
                "Swaption expiry_date cannot follow the underlying swap start"
            )

    @property
    def payer(self) -> bool:
        return isinstance(self.swap.pay_leg, FixedLeg)

    @property
    def sign(self) -> int:
        return 1 if self.is_buy else -1

    @property
    def fixed_leg(self) -> FixedLeg:
        return self.swap.pay_leg if self.payer else self.swap.receive_leg

    @property
    def floating_leg(self) -> FloatingLeg:
        return self.swap.receive_leg if self.payer else self.swap.pay_leg

    @property
    def strike(self) -> float:
        return float(self.fixed_leg.coupons[0].rate.rate)

    @property
    def notional(self) -> float:
        return float(self.fixed_leg.residuals[0])

    @property
    def index(self) -> InterestIndex:
        return self.floating_leg.index

    @property
    def currency(self) -> Currency:
        return self.fixed_leg.currency

    @property
    def collateral_index(self) -> InterestIndex | None:
        return self.swap.collateral_index

    @property
    def swap_start_date(self) -> date:
        return min(self.fixed_leg.start_dates[0], self.floating_leg.start_dates[0])

    @property
    def swap_maturity(self) -> date:
        return max(
            self.fixed_leg.payment_dates[-1], self.floating_leg.payment_dates[-1]
        )

    @classmethod
    def from_terms(
        cls,
        notional: float,
        strike: float | Rate,
        expiry_date: date,
        swap_term: Term,
        index: InterestIndex,
        frequency: str | PaymentFrequency = PaymentFrequency.SEMIANNUAL,
        adj_convention: AdjustmentDateConventionBase | None = None,
        *,
        payer: bool = True,
        is_buy: bool = True,
        swap_start_date: date | None = None,
        collateral_index: InterestIndex | None = None,
        settlement_type: SwaptionSettlement = SwaptionSettlement.PHYSICAL,
    ) -> "Swaption":
        """Build a European swaption directly from option and swap terms."""
        start = (
            swap_start_date
            if swap_start_date is not None
            else index.calendar.add_business_days(
                expiry_date, getattr(index, "spot_lag", 0)
            )
        )
        freq = (
            PaymentFrequency(frequency.upper())
            if isinstance(frequency, str)
            else frequency
        )
        adj = (
            ModifiedFollowingConvention(index.calendar)
            if adj_convention is None
            else adj_convention
        )
        rate = (
            strike
            if isinstance(strike, Rate)
            else Rate(index.rate_convention.copy(), float(strike))
        )
        common = dict(
            notional=notional,
            start_date=start,
            term=swap_term,
            frequency=freq.value,
            adj_convention=adj,
        )
        fix = fixed_leg(rate=rate, currency=index.currency, **common)
        flt = floating_leg(index=index, **common)
        receive, pay = (flt, fix) if payer else (fix, flt)
        underlying = Swap(
            receive_leg=receive,
            pay_leg=pay,
            collateral_index=collateral_index,
        )
        return cls(
            swap=underlying,
            expiry_date=expiry_date,
            is_buy=is_buy,
            settlement_type=settlement_type,
        )
