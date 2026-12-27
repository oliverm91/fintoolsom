"""Reversible zero-rate transformations evaluated on the original curves."""

from dataclasses import dataclass, replace
from datetime import date
import numpy as np
from ..rates import Curve, DAY_BASE
from ..market.curve_history import CurveHistory


@dataclass
class _CombinedCurve(Curve):
    base: Curve
    other: Curve
    sign: int
    bump: float = 0.0

    def __post_init__(self):
        if self.base.curve_date != self.other.curve_date:
            raise ValueError("Curves must have the same date")
        self.curve_date = self.base.curve_date

    @property
    def last_date(self):
        return min(self.base.last_date, self.other.last_date)

    def get_dfs(self, dates):
        result = self.base.get_dfs(dates) * self.other.get_dfs(dates) ** self.sign
        if self.bump:
            result *= np.exp(
                -self.bump
                * np.array([(d - self.curve_date).days for d in dates])
                / DAY_BASE
            )
        return result

    def copy(self):
        return replace(self, base=self.base.copy(), other=self.other.copy())

    def parallel_bump_bps(self, bps):
        return replace(self, bump=self.bump + bps / 10000)

    def get_aged_curve(self, date: date):
        self._check_aging_date(date)
        return replace(
            self,
            base=self.base.get_aged_curve(date),
            other=self.other.get_aged_curve(date),
        )


class AdditiveSpread:
    """Funding zero rate minus reference zero rate, including negative spreads."""

    sign = 1

    def extract(self, curve: Curve, reference: Curve) -> Curve:
        return _CombinedCurve(curve, reference, -1)

    def reconstruct(self, reference: Curve, factor: Curve) -> Curve:
        return _CombinedCurve(reference, factor, self.sign)

    def extract_history(
        self, history: CurveHistory, reference: CurveHistory
    ) -> CurveHistory:
        return history.get_spread_history(reference)


class InflationSpread(AdditiveSpread):
    """Nominal minus real zero rates. Market applies the known UF anchor for forwards."""

    sign = -1

    def extract(self, curve: Curve, reference: Curve) -> Curve:
        return _CombinedCurve(reference, curve, -1)

    def extract_history(
        self, history: CurveHistory, reference: CurveHistory
    ) -> CurveHistory:
        return reference.get_spread_history(history)
