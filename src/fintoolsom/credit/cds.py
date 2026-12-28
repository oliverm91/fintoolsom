"""Spot starting single-name CDS, decimal spreads and upfront per unit notional."""

from dataclasses import dataclass, replace
from datetime import date
from dateutil.relativedelta import relativedelta
from scipy.optimize import brentq
import numpy as np
from .survival import SurvivalCurve


@dataclass(frozen=True)
class CDSQuote:
    maturity: date
    running_spread: float
    upfront: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite([self.running_spread, self.upfront]).all()
            or self.running_spread < 0
        ):
            raise ValueError("Invalid CDS quote")


@dataclass(frozen=True)
class CDSValue:
    mtm: float
    par_spread: float
    risky_pv01: float
    protection_pv: float
    premium_pv: float


@dataclass(frozen=True)
class CDS:
    start_date: date
    maturity: date
    running_spread: float
    notional: float = 1.0
    upfront: float = 0.0
    buy_protection: bool = True
    payment_months: int = 3
    pay_accrued_on_default: bool = True

    def __post_init__(self):
        CDSQuote(self.maturity, self.running_spread, self.upfront)
        if (
            self.start_date >= self.maturity
            or self.notional <= 0
            or not np.isfinite(self.notional)
            or self.payment_months <= 0
        ):
            raise ValueError("Invalid CDS terms")

    def valuate(self, discount_curve, survival):
        """Unadjusted backward coupon schedule. Act/360, monthly midpoint integration."""
        if (
            self.start_date != discount_curve.curve_date
            or survival.curve_date != self.start_date
            or survival.measure != "Q"
        ):
            raise ValueError("Use spot CDS with matching Q and discount curve dates")
        ends = []
        day = self.maturity
        while day > self.start_date:
            ends.append(day)
            day = self.maturity - relativedelta(months=self.payment_months * len(ends))
        ends.reverse()
        starts = [self.start_date] + ends[:-1]
        alpha = np.array([(e - s).days / 360 for s, e in zip(starts, ends)])
        annuity = alpha @ (discount_curve.get_dfs(ends) * survival.get_survival(ends))
        grid = set([self.start_date] + ends)
        grid.update(d for d in survival.dates if d < self.maturity)
        d = self.start_date
        while d < self.maturity:
            grid.add(d)
            d += relativedelta(months=1)
        grid = sorted(grid)
        mids = [a + (b - a) // 2 for a, b in zip(grid, grid[1:])]
        dp = survival.get_incremental_pd(grid[:-1], grid[1:]) * discount_curve.get_dfs(
            mids
        )
        if self.pay_accrued_on_default:
            i = np.searchsorted(ends, grid[1:])
            annuity += dp @ np.array(
                [(d - starts[j]).days / 360 for d, j in zip(mids, i)]
            )
        protection = (1 - survival.recovery_rate) * dp.sum()
        premium = self.running_spread * annuity
        sign = 1 if self.buy_protection else -1
        return CDSValue(
            sign * self.notional * (protection - premium - self.upfront),
            protection / annuity,
            self.notional * annuity * 1e-4,
            self.notional * protection,
            self.notional * premium,
        )


def build_survival_curve(cds_quotes, discount_curve, recovery_rate=0.4):
    quotes = sorted(cds_quotes, key=lambda q: q.maturity)
    if not quotes:
        raise ValueError("Empty CDS strip")
    t = discount_curve.curve_date
    days, h = [], []
    for q in quotes:
        days.append(q.maturity)
        trade = CDS(t, q.maturity, q.running_spread, upfront=q.upfront)

        def residual(x):
            curve = SurvivalCurve(t, days, h + [x], "Q", recovery_rate, "cds")
            return trade.valuate(discount_curve, curve).mtm

        if residual(0) > 1e-12 or residual(20) < 0:
            raise ValueError(f"Inconsistent CDS quote at {q.maturity}")
        h.append(0 if abs(residual(0)) < 1e-12 else brentq(residual, 0, 20))
    return SurvivalCurve(t, days, h, "Q", recovery_rate, "cds")


def cds_cs01(trade, quotes, discount_curve, recovery_rate=0.4):
    """Parallel +1bp to par spreads, rebootstrap, then reprice the original trade."""
    quotes = list(quotes)
    if any(q.upfront for q in quotes):
        raise ValueError("Use par quotes for CS01")

    def value(strip):
        return trade.valuate(
            discount_curve, build_survival_curve(strip, discount_curve, recovery_rate)
        ).mtm

    return value(
        [replace(q, running_spread=q.running_spread + 1e-4) for q in quotes]
    ) - value(quotes)
