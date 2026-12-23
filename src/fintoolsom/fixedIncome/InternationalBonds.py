"""Clean and dirty prices per 100 outstanding, with settlement-date yields."""

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from typing import Self

from ..cashflows import OvernightCoupon, TermRateCoupon
from ..dates import Actual360, TimeFraction
from ..market import Currency, CurrencyName, Market
from ..rates import US_BOND_YIELD, Curve, Rate, RateConvention
from .Bonds import Bond
from .Coupons import Coupon, Coupons
from .discount_margin import MarginDiscount
from .FloatingSchedule import FloatingSchedule, ScheduledCoupon, ScheduledLeg
from .yield_convention import BondYieldConvention


@dataclass(frozen=True, slots=True)
class BondValuation:
    """Prices and accrued per 100 outstanding, PV per 100 original, amount in cash."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    present_value: float
    amount: float
    irr: Rate | None
    discount_margin_bps: float | None = None


@dataclass(frozen=True, slots=True)
class BondRisk:
    """Signed market DV01 breakdown on the original notional."""

    dv01: float
    projection_dv01: float
    discount_dv01: float
    spread_dv01: float


def _positive(value: float, name: str) -> float:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


class InternationalBond(Bond):
    """Fixed, floating or mixed payments quoted per 100 of outstanding principal."""

    def __init__(
        self,
        coupons: Coupons | ScheduledLeg | Sequence[ScheduledCoupon] | FloatingSchedule,
        currency: str,
        notional: float,
        yield_convention: BondYieldConvention | RateConvention = US_BOND_YIELD,
        *,
        discount_margin_basis: TimeFraction = Actual360(),
    ):
        if isinstance(yield_convention, RateConvention):
            yield_convention = BondYieldConvention.from_rate_convention(
                yield_convention
            )
        if not isinstance(yield_convention, BondYieldConvention):
            raise TypeError("Expected a BondYieldConvention or RateConvention.")
        if not isinstance(discount_margin_basis, TimeFraction):
            raise TypeError("Expected a TimeFraction for discount_margin_basis.")
        self.discount_margin_basis = discount_margin_basis
        self.yield_convention = yield_convention
        super().__init__(coupons, currency, notional, yield_convention.rate_convention)
        table = self.coupons
        if any(a.end_date != b.start_date for a, b in zip(table, table[1:])):
            raise ValueError("Coupon periods must be contiguous.")
        self.yield_context = yield_convention.get_context(
            self.start_date, self.get_maturity_date()
        )

    def _set_coupons(self, coupons) -> None:
        if isinstance(coupons, Coupons):
            super()._set_coupons(coupons)
            return
        if not isinstance(coupons, FloatingSchedule):
            coupons = FloatingSchedule(coupons, self.currency)
        if coupons.currency.value.lower() != self.currency:
            raise ValueError("Schedule and bond currencies must agree.")
        self.coupons = coupons
        self.accrue_rate = None
        self.flows_amount = coupons.flows

    def project(self, date: date, market: Market) -> Self:
        """Resolve flows once for this settlement. The contract remains unchanged."""
        self._current(date)
        if date < market.t:
            raise ValueError("Settlement precedes the market date.")
        if isinstance(self.coupons, Coupons):
            return self
        return type(self)(
            self.coupons.project(date, market),
            self.currency,
            self.notional,
            self.yield_convention,
            discount_margin_basis=self.discount_margin_basis,
        )

    def copy(self) -> Self:
        return type(self)(
            self.coupons,
            self.currency,
            self.notional,
            self.yield_convention,
            discount_margin_basis=self.discount_margin_basis,
        )

    def _map_spreads(self, transform: Callable[[Rate], Rate]) -> Self:
        if not any(s is not None for s in self.spreads):
            raise ValueError("The bond has no floating coupons.")
        # Rebuild the legs and discard any projection tied to the old terms.
        table = [
            replace(c, spread=transform(c.spread))
            if isinstance(c, (OvernightCoupon, TermRateCoupon))
            else c
            for c in self.coupons
        ]
        return type(self)(
            table,
            self.currency,
            self.notional,
            self.yield_convention,
            discount_margin_basis=self.discount_margin_basis,
        )

    def with_spread(self, spread: Rate) -> Self:
        """Return a contract with the supplied spread on all floating coupons."""
        if not isinstance(spread, Rate):
            raise TypeError("spread must be a Rate.")
        return self._map_spreads(lambda _: spread)

    def bump_spread_bps(self, bps: float) -> Self:
        """Shift each contractual spread, preserving step sizes and fixed coupons."""
        if not isfinite(bps):
            raise ValueError("Spread bump must be finite.")
        return self._map_spreads(lambda spread: spread.bump_bps(bps))

    def _current(self, date: date) -> Coupon | ScheduledCoupon:
        coupon = self.coupons.get_current_coupon(date)
        if coupon is None:
            raise ValueError(
                "Settlement must be on or after issue and before maturity."
            )
        return coupon

    def _curve_value_date(self, settlement: date, curve: Curve) -> date:
        self._current(settlement)
        return settlement

    def get_yield_time_fractions(self, date: date, convention: RateConvention):
        self._current(date)
        return super().get_yield_time_fractions(date, convention)

    def get_accrued_interest(self, date: date, market: Market | None = None) -> float:
        """Contractual interest accrued per 100 of the outstanding balance."""
        if isinstance(self.coupons, FloatingSchedule):
            return self.coupons.get_accrued_interest(date, market)
        coupon = self._current(date)
        if date == coupon.start_date or not coupon.interest:
            return 0.0
        context = coupon.context or self.yield_context
        fraction = coupon.accrue_rate_convention.get_time_fraction
        elapsed = fraction(coupon.start_date, date, context=context)
        full = fraction(coupon.start_date, coupon.end_date, context=context)
        return 100 * coupon.interest / coupon.residual * elapsed / full

    def valuate(
        self,
        date: date,
        *,
        market: Market | None = None,
        discount_curve: Curve | None = None,
        discount_margin_bps: float | None = None,
        clean_price: float | None = None,
        dirty_price: float | None = None,
        irr: Rate | None = None,
        present_value: float | None = None,
        amount: float | None = None,
        fx: float = 1.0,
        compute_irr: bool = True,
    ) -> BondValuation:
        """Resolve one quote into prices, PV, amount, yield and discount margin.

        Pass ``compute_irr=False`` to skip the yield solver when converting
        between prices, present value and cash amount. ``fx`` scales the
        settlement amount only.
        """
        if (
            sum(
                x is not None
                for x in (
                    clean_price,
                    dirty_price,
                    irr,
                    present_value,
                    amount,
                    discount_margin_bps,
                )
            )
            != 1
        ):
            raise ValueError(
                "Provide exactly one of clean_price, dirty_price, irr, present_value, amount or discount_margin_bps."
            )
        fx_rate = _positive(fx, "FX")
        resolved = self if market is None else self.project(date, market)
        residual = resolved._current(date).residual
        accrued = resolved.get_accrued_interest(date)
        discount = None
        if discount_curve is not None or market is not None:
            discount = resolved._margin_discount(
                date, resolved._discount_curve(market, discount_curve)
            )
        if discount_margin_bps is not None:
            if discount is None:
                raise ValueError(
                    "A discount margin requires a market or a discount curve."
                )
            present_value = discount.pv(discount_margin_bps)
        elif irr is not None:
            if not isinstance(irr, Rate):
                raise TypeError("irr must be a Rate.")
            if irr.rate_convention != resolved.irr_default_convention:
                raise ValueError("The yield must use the bond's yield convention.")
            present_value = resolved.get_present_value(date, irr)
        elif amount is not None:
            present_value = (
                _positive(amount, "Amount") * 100 / resolved.notional / fx_rate
            )
        elif clean_price is not None:
            dirty_price = _positive(clean_price + accrued, "Dirty price")
        if dirty_price is None:
            present_value = _positive(present_value, "Present value")
            dirty_price = present_value * 100 / residual
        else:
            dirty_price = _positive(dirty_price, "Dirty price")
            present_value = dirty_price * residual / 100
        amount = present_value * resolved.notional / 100 * fx_rate
        if irr is None and compute_irr:
            irr = resolved.get_irr_from_present_value(date, present_value)
        if discount is not None and discount_margin_bps is None:
            discount_margin_bps = discount.margin_bps(present_value)
        return BondValuation(
            dirty_price - accrued,
            dirty_price,
            accrued,
            present_value,
            amount,
            irr,
            discount_margin_bps,
        )

    def _discount_curve(self, market: Market, discount_curve: Curve | None) -> Curve:
        if discount_curve is not None:
            return discount_curve
        return market.get_discount_curve(Currency(CurrencyName(self.currency.upper())))

    def _margin_discount(self, date: date, curve: Curve) -> MarginDiscount:
        return MarginDiscount(
            date,
            self.coupons.get_remaining_end_dates(date),
            self.coupons.get_remaining_flows(date),
            curve,
            self.discount_margin_basis,
            self.yield_context,
        )

    def valuate_from_market(
        self,
        date: date,
        market: Market,
        *,
        discount_curve: Curve | None = None,
        fx: float = 1.0,
        compute_irr: bool = True,
    ) -> BondValuation:
        """Project with index curves and discount separately to settlement."""
        return self.valuate(
            date,
            market=market,
            discount_curve=discount_curve,
            discount_margin_bps=0.0,
            fx=fx,
            compute_irr=compute_irr,
        )

    def _floating_indexes(self, date: date, market: Market) -> set:
        if not isinstance(self.coupons, FloatingSchedule):
            return set()
        return {
            c.index
            for c in self.coupons
            if isinstance(c, (OvernightCoupon, TermRateCoupon))
            and c.payment_date > date
            and c.index in market.curves
        }

    def _bumped_projection(
        self, date: date, market: Market, indexes: set, shift_bps: float
    ) -> Self:
        scenario = copy(market)
        scenario.curves = market.curves.copy()
        for index in indexes:
            scenario.curves[index] = market.get_index_curve(index).parallel_bump_bps(
                shift_bps
            )
        return self.project(date, scenario)

    def get_risk(
        self,
        date: date,
        market: Market,
        *,
        discount_curve: Curve | None = None,
        discount_margin_bps: float = 0.0,
    ) -> BondRisk:
        """Joint, projection, discount and margin DV01 on the original notional."""
        curve = self._discount_curve(market, discount_curve)
        indexes = self._floating_indexes(date, market)
        scale = self.notional / 200

        base = self.project(date, market)
        base_discount = base._margin_discount(date, curve)
        curve_up = curve.parallel_bump_bps(1.0)
        curve_dn = curve.parallel_bump_bps(-1.0)

        discount_dv01 = (
            base._margin_discount(date, curve_up).pv(discount_margin_bps)
            - base._margin_discount(date, curve_dn).pv(discount_margin_bps)
        ) * scale
        spread_dv01 = (
            base_discount.pv(discount_margin_bps + 1.0)
            - base_discount.pv(discount_margin_bps - 1.0)
        ) * scale

        if indexes:
            proj_up = self._bumped_projection(date, market, indexes, 1.0)
            proj_dn = self._bumped_projection(date, market, indexes, -1.0)
            projection_dv01 = (
                proj_up._margin_discount(date, curve).pv(discount_margin_bps)
                - proj_dn._margin_discount(date, curve).pv(discount_margin_bps)
            ) * scale
            dv01 = (
                proj_up._margin_discount(date, curve_up).pv(discount_margin_bps)
                - proj_dn._margin_discount(date, curve_dn).pv(discount_margin_bps)
            ) * scale
        else:
            projection_dv01 = 0.0
            dv01 = discount_dv01

        return BondRisk(dv01, projection_dv01, discount_dv01, spread_dv01)

    def get_dv01(
        self,
        date: date,
        irr: Rate | None = None,
        *,
        market: Market | None = None,
        discount_curve: Curve | None = None,
        discount_margin_bps: float = 0.0,
    ) -> float:
        """Yield sensitivity for a rate, or joint projection/discount risk for a market."""
        if irr is not None:
            if discount_curve is not None or discount_margin_bps:
                raise ValueError("Yield DV01 does not take discount inputs.")
            resolved = self.project(date, market) if market is not None else self
            return Bond.get_dv01(resolved, date, irr)
        if market is None:
            raise ValueError("Provide an irr or market for DV01.")
        curve = self._discount_curve(market, discount_curve)
        indexes = self._floating_indexes(date, market)
        proj_up = (
            self._bumped_projection(date, market, indexes, 1.0)
            if indexes
            else self.project(date, market)
        )
        proj_dn = (
            self._bumped_projection(date, market, indexes, -1.0) if indexes else proj_up
        )
        return (
            proj_up._margin_discount(date, curve.parallel_bump_bps(1.0)).pv(
                discount_margin_bps
            )
            - proj_dn._margin_discount(date, curve.parallel_bump_bps(-1.0)).pv(
                discount_margin_bps
            )
        ) * (self.notional / 200)
