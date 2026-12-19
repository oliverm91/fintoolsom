"""Clean and dirty prices per 100 outstanding, with settlement-date yields."""

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from typing import Self

from ..cashflows import OvernightCoupon, TermRateCoupon
from ..dates import AccrualContext, Actual360, Tenor, TimeFraction
from .discount_margin import MarginDiscount
from ..rates import US_BOND_YIELD, Compounded, Curve, Rate, RateConvention
from ..market import Currency, CurrencyName, Market
from .FloatingSchedule import FloatingSchedule, ScheduledCoupon, ScheduledLeg
from .Bonds import Bond
from .Coupons import Coupon, Coupons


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


@dataclass(frozen=True, slots=True)
class BondValuation:
    """Prices and accrued per 100 outstanding, PV per 100 original, amount in cash."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    present_value: float
    amount: float
    irr: Rate
    discount_margin_bps: float | None = None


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
            rule = yield_convention.compounding
            frequency = rule.frequency if isinstance(rule, Compounded) else 2
            yield_convention = BondYieldConvention(yield_convention, frequency)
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

    def get_dirty_price_from_clean_price(self, date: date, clean_price: float) -> float:
        return _positive(clean_price + self.get_accrued_interest(date), "Dirty price")

    def get_clean_price_from_dirty_price(self, date: date, dirty_price: float) -> float:
        return _positive(dirty_price, "Dirty price") - self.get_accrued_interest(date)

    def get_present_value_from_dirty_price(
        self, date: date, dirty_price: float
    ) -> float:
        return (
            _positive(dirty_price, "Dirty price") * self._current(date).residual / 100
        )

    def get_present_value_from_clean_price(
        self, date: date, clean_price: float
    ) -> float:
        dirty = self.get_dirty_price_from_clean_price(date, clean_price)
        return self.get_present_value_from_dirty_price(date, dirty)

    def get_dirty_price_from_present_value(
        self, date: date, present_value: float
    ) -> float:
        return (
            _positive(present_value, "Present value")
            * 100
            / self._current(date).residual
        )

    def get_clean_price_from_present_value(
        self, date: date, present_value: float
    ) -> float:
        dirty = self.get_dirty_price_from_present_value(date, present_value)
        return self.get_clean_price_from_dirty_price(date, dirty)

    def get_dirty_price(self, date: date, irr: Rate) -> float:
        return self.get_dirty_price_from_present_value(
            date, self.get_present_value(date, irr)
        )

    def get_clean_price(self, date: date, irr: Rate) -> float:
        return self.get_clean_price_from_dirty_price(
            date, self.get_dirty_price(date, irr)
        )

    def get_irr_from_dirty_price(self, date: date, dirty_price: float) -> Rate:
        return self.get_irr_from_present_value(
            date, self.get_present_value_from_dirty_price(date, dirty_price)
        )

    def get_irr_from_clean_price(self, date: date, clean_price: float) -> Rate:
        return self.get_irr_from_present_value(
            date, self.get_present_value_from_clean_price(date, clean_price)
        )

    def get_amount_from_present_value(
        self, present_value: float, fx: float = 1.0
    ) -> float:
        return (
            _positive(present_value, "Present value")
            * self.notional
            / 100
            * _positive(fx, "FX")
        )

    def get_present_value_from_amount(self, amount: float, fx: float = 1.0) -> float:
        return _positive(amount, "Amount") * 100 / self.notional / _positive(fx, "FX")

    def get_amount_value(self, date: date, irr: Rate, fx: float = 1.0) -> float:
        return self.get_amount_from_present_value(self.get_present_value(date, irr), fx)

    def get_amount_from_dirty_price(
        self, date: date, dirty_price: float, fx: float = 1.0
    ) -> float:
        return self.get_amount_from_present_value(
            self.get_present_value_from_dirty_price(date, dirty_price), fx
        )

    def get_amount_from_clean_price(
        self, date: date, clean_price: float, fx: float = 1.0
    ) -> float:
        return self.get_amount_from_present_value(
            self.get_present_value_from_clean_price(date, clean_price), fx
        )

    def get_dirty_price_from_amount(
        self, date: date, amount: float, fx: float = 1.0
    ) -> float:
        return self.get_dirty_price_from_present_value(
            date, self.get_present_value_from_amount(amount, fx)
        )

    def get_clean_price_from_amount(
        self, date: date, amount: float, fx: float = 1.0
    ) -> float:
        return self.get_clean_price_from_present_value(
            date, self.get_present_value_from_amount(amount, fx)
        )

    def get_irr_from_amount(
        self,
        date: date,
        amount: float,
        irr_rate_convention: RateConvention | None = None,
        fx: float = 1.0,
    ) -> Rate:
        return self.get_irr_from_present_value(
            date, self.get_present_value_from_amount(amount, fx), irr_rate_convention
        )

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
    ) -> BondValuation:
        """Resolve exactly one quote. FX scales the settlement amount only."""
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
        resolved = self if market is None else self.project(date, market)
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
            present_value = resolved.get_present_value_from_amount(amount, fx)
        elif clean_price is not None:
            dirty_price = clean_price + accrued
        if dirty_price is None:
            dirty_price = resolved.get_dirty_price_from_present_value(
                date, present_value
            )
        else:
            present_value = resolved.get_present_value_from_dirty_price(
                date, dirty_price
            )
        amount = resolved.get_amount_from_present_value(present_value, fx)
        if irr is None:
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
    ) -> BondValuation:
        """Project with index curves and discount separately to settlement."""
        return self.valuate(
            date,
            market=market,
            discount_curve=discount_curve,
            discount_margin_bps=0.0,
            fx=fx,
        )

    def get_yield_dv01(
        self, date: date, irr: Rate, *, market: Market | None = None
    ) -> float:
        """Signed yield DV01 on the original notional with projected flows fixed."""
        resolved = self.project(date, market) if market is not None else self
        return Bond.get_dv01(resolved, date, irr)

    def _curve_dv01(
        self,
        date: date,
        market: Market,
        discount_curve: Curve | None,
        discount_margin_bps: float,
        *,
        projection: bool,
        discount: bool,
    ) -> float:
        # Isolate the two roles even if a single curve supplies them both.
        curve = self._discount_curve(market, discount_curve)
        indexes = set()
        if projection and isinstance(self.coupons, FloatingSchedule):
            indexes = {
                c.index
                for c in self.coupons
                if isinstance(c, (OvernightCoupon, TermRateCoupon))
                and c.payment_date > date
                and c.index in market.curves
            }

        def pv(shift):
            scenario = copy(market)
            scenario.curves = market.curves.copy()
            for index in indexes:
                scenario.curves[index] = market.get_index_curve(
                    index
                ).parallel_bump_bps(shift)
            funding = curve.parallel_bump_bps(shift) if discount else curve
            resolved = self.project(date, scenario)
            return resolved._margin_discount(date, funding).pv(discount_margin_bps)

        return (pv(1.0) - pv(-1.0)) * self.notional / 200

    def get_projection_dv01(
        self,
        date: date,
        market: Market,
        *,
        discount_curve: Curve | None = None,
        discount_margin_bps: float = 0.0,
    ) -> float:
        """Bump the projection curves only, preserving observed fixings."""
        return self._curve_dv01(
            date,
            market,
            discount_curve,
            discount_margin_bps,
            projection=True,
            discount=False,
        )

    def get_discount_dv01(
        self,
        date: date,
        market: Market,
        *,
        discount_curve: Curve | None = None,
        discount_margin_bps: float = 0.0,
    ) -> float:
        """Bump the discount curve only."""
        return self._curve_dv01(
            date,
            market,
            discount_curve,
            discount_margin_bps,
            projection=False,
            discount=True,
        )

    def get_spread_dv01(
        self,
        date: date,
        market: Market,
        *,
        discount_curve: Curve | None = None,
        discount_margin_bps: float = 0.0,
    ) -> float:
        """Bump the discount margin while holding both curves fixed."""
        curve = self._discount_curve(market, discount_curve)
        discount = self.project(date, market)._margin_discount(date, curve)
        return (
            (
                discount.pv(discount_margin_bps + 1)
                - discount.pv(discount_margin_bps - 1)
            )
            * self.notional
            / 200
        )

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
            return self.get_yield_dv01(date, irr, market=market)
        if market is None:
            raise ValueError("Provide an irr or market for DV01.")
        return self._curve_dv01(
            date,
            market,
            discount_curve,
            discount_margin_bps,
            projection=True,
            discount=True,
        )
