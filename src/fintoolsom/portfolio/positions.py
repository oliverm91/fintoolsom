"""Holdings and bond discount conventions, separate from contract definitions."""

from dataclasses import dataclass
import numpy as np
from ..market import Currency, CurveKey, Index
from ..fixedIncome import Bond
from ..credit import SurvivalCurve


@dataclass(frozen=True)
class Position:
    instrument: object
    quantity: float = 1.0
    trade_id: str | None = None

    def __post_init__(self):
        if not np.isfinite(self.quantity):
            raise ValueError("Nonfinite quantity")


@dataclass(frozen=True)
class BondPosition:
    """Dirty value in currency units. Quantity multiplies original face amount.

    For a defaultable bond supply Q survival and use the funding curve.
    A named discount curve is an alternative all-in spread valuation.
    """

    bond: Bond
    discount_curve_key: CurveKey | Index | Currency | None = None
    z_spread_bps: float = 0.0
    quantity: float = 1.0
    trade_id: str | None = None
    survival: SurvivalCurve | None = None

    def __post_init__(self):
        if (
            not isinstance(self.bond, Bond)
            or not np.isfinite([self.quantity, self.z_spread_bps]).all()
        ):
            raise ValueError("Invalid bond position")
        key = self.discount_curve_key
        if (
            key is not None
            and (key if isinstance(key, Currency) else key.currency) != self.currency
        ):
            raise ValueError("Discount curve currency differs from bond")
        if self.survival is not None and (
            self.survival.measure != "Q" or key is not None or self.z_spread_bps
        ):
            raise ValueError("Use Q survival with risk-free discounting only")

    @property
    def currency(self):
        return getattr(
            Currency,
            {"UF": "CLF"}.get(self.bond.currency.upper(), self.bond.currency.upper()),
        )

    @property
    def scale(self):
        return self.quantity * self.bond.notional / 100

    def weights(self, t):
        """Payment weights and recovery-of-face legs on the coupon grid."""
        start = t
        for j, d in enumerate(self.bond.end_dates):
            if d <= t:
                continue
            if self.survival is None:
                yield (
                    j,
                    d,
                    np.exp(-self.z_spread_bps * 1e-4 * (d - t).days / 365),
                    None,
                    0.0,
                )
            else:
                c = self.survival
                alive = c.get_survival(t)
                recovery = (
                    self.bond.coupons[j].residual
                    * c.recovery_rate
                    * c.get_incremental_pd(start, d)
                    / alive
                )
                yield (
                    j,
                    d,
                    c.get_survival(d) / alive,
                    start + (d - start) // 2,
                    recovery,
                )
            start = d

    def valuate(self, market, currency):
        if market.t >= self.bond.end_dates[-1]:
            return 0.0
        key = self.discount_curve_key
        curve = (
            market.get_discount_curve(key or self.currency)
            if key is None or isinstance(key, Currency)
            else market.curves[key]
        )
        if self.survival is None and self.z_spread_bps:
            curve = curve.parallel_bump_bps(self.z_spread_bps)
        table = self.bond.coupons
        if hasattr(table, "legs"):
            from ..cashflows.projection import project_flows

            flows = np.concatenate(
                [project_flows(leg, market)[1] for leg in table.legs]
            )
        else:
            flows = table.get_remaining_flows(market.t)
        if self.survival is None:
            pv = np.sum(flows * curve.get_dfs(table.get_remaining_end_dates(market.t)))
        else:
            pv = sum(
                f * s * curve.get_df(d) + r * curve.get_df(mid)
                for f, (_, d, s, mid, r) in zip(flows, self.weights(market.t))
            )
        return market.convert_value_currency(
            float(pv * self.scale), self.currency, currency
        )


class Portfolio:
    """Ordered, uniquely identified positions. Plain instruments have unit quantity."""

    def __init__(self, positions):
        self.positions = tuple(
            p if isinstance(p, (BondPosition, Position)) else Position(p)
            for p in positions
        )
        self.ids = tuple(p.trade_id or str(i) for i, p in enumerate(self.positions))
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected a nonempty portfolio with unique ids")

    def __len__(self):
        return len(self.positions)

    def values(self, market, currency):
        from ..derivatives import Calculator

        return Calculator.valuate_many(self.positions, market, currency)

    def valuate(self, market, currency):
        return float(self.values(market, currency).sum())

    def valuate_scenarios(self, simulation, currency=None, **kwargs):
        from .valuation import valuate_scenarios

        return valuate_scenarios(self, simulation, currency, **kwargs)
