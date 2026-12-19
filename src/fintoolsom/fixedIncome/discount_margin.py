"""Simple annual margins on consecutive forward discount periods."""

from datetime import date

import numpy as np
from scipy.optimize import brentq

from ..dates import AccrualContext, TimeFraction
from ..rates import Curve


class MarginDiscount:
    """Keep projected cash flows fixed while solving for the discount margin."""

    def __init__(
        self,
        settlement: date,
        payments: list[date],
        flows: np.ndarray,
        curve: Curve,
        basis: TimeFraction,
        context: AccrualContext,
    ):
        if settlement < curve.curve_date:
            raise ValueError("The discount curve starts after settlement.")
        dates = [settlement, *payments]
        dfs = curve.get_dfs(dates)
        self.growth = dfs[:-1] / dfs[1:]
        self.years = basis.get_time_fraction(dates[:-1], payments, context=context)
        if not np.all(np.isfinite(self.years) & (self.years > 0)):
            raise ValueError(
                "Margin discount periods must have positive year fractions."
            )
        self.flows = flows
        self.base_pv = float((flows * (dfs[1:] / dfs[0])).sum())

    def pv(self, bps: float) -> float:
        """Add the margin to each simple forward from settlement onward."""
        if bps == 0:
            return self.base_pv
        growth = self.growth + bps * 1e-4 * self.years
        if not np.isfinite(bps) or np.any(growth <= 0):
            raise ValueError(
                "The discount margin must produce positive growth factors."
            )
        return float(self.flows @ np.cumprod(1.0 / growth))

    def margin_bps(self, pv: float) -> float:
        """Bracket the margin on the positive-growth side of the first pole."""
        if self.base_pv == pv:
            return 0.0
        sign = 1 if self.base_pv > pv else -1
        bound = -1e4 * float(np.min(self.growth / self.years))
        previous = 0.0
        trial = 100.0 * sign
        for _ in range(80):
            if trial <= bound:
                trial = (previous + bound) / 2
            if sign * (self.pv(trial) - pv) <= 0:
                return float(
                    brentq(
                        lambda bps: self.pv(bps) - pv,
                        min(0.0, trial),
                        max(0.0, trial),
                        xtol=1e-10,
                    )
                )
            previous = trial
            trial *= 2
        raise ValueError("Could not bracket a discount margin for this value.")
