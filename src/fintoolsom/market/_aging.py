"""Deterministic carry of a single market snapshot. Never consult later closes."""

from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import TYPE_CHECKING

import numpy as np

from ..dates.date_counts import date_ordinals
from ..rates import DAY_BASE, Curve, Rate
from .currencies import FX_Rate
from .index import OvernightInterestPriceIndex, OvernightRateIndex, TermRateIndex
from .index_history import (
    OvernightInterestPriceHistory,
    OvernightRateHistory,
    TermRateHistory,
)

if TYPE_CHECKING:
    from .market import Market


@dataclass
class _RebasedCurve(Curve):
    """Retain the original interpolant even inside its final segment.

    Refitting a spline after dropping its first knots changes off-pillar DFs.
    On repeated rolls keep a single underlying curve and one normalization.
    """

    source: Curve
    curve_date: date
    spread: float = 0.0

    def __post_init__(self):
        self.source._check_aging_date(self.curve_date)
        self._df0 = self.source.get_df(self.curve_date)

    @property
    def last_date(self):
        return self.source.last_date

    def _dfs_at_ordinals(self, ordinals):
        dfs = self.source._dfs_at_ordinals(ordinals) / self._df0
        if self.spread:
            tau = (ordinals - self.curve_date.toordinal()) / DAY_BASE
            dfs *= np.exp(-self.spread * tau)
        return dfs

    def get_dfs(self, dates):
        return self._dfs_at_ordinals(date_ordinals(dates))

    def parallel_bump_bps(self, bps):
        return replace(self, spread=self.spread + bps / 10000)

    def get_aged_curve(self, date):
        self._check_aging_date(date)
        return replace(self, curve_date=date, source=self.source.copy())

    def copy(self):
        return replace(self, source=self.source.copy())


def _business_days(calendar, start, end):
    d = calendar.add_business_days(start, 0)
    while d <= end:
        yield d
        d = calendar.add_business_days(d, 1)


def _project_indexes(source: Market, aged: Market) -> None:
    for index, curve in source.curves.items():
        if not isinstance(
            index, (OvernightRateIndex, TermRateIndex, OvernightInterestPriceIndex)
        ):
            continue
        history = aged.indexes_history.get(index.name.upper())
        if isinstance(index, OvernightInterestPriceIndex):
            # Only level ratios matter for accrual when no history is supplied.
            if history is None:
                history = OvernightInterestPriceHistory(index, {source.t: 100.0})
                aged.add_index(history)
            if not isinstance(history, OvernightInterestPriceHistory):
                raise TypeError(f"Incompatible level history for {index.name}")
            if source.t not in history.values:
                raise ValueError(
                    f"Need {index.name} level at {source.t} to roll forward"
                )
            dates = list(
                _business_days(index.calendar, source.t + timedelta(days=1), aged.t)
            )
            # A running coupon also needs a valuation boundary on a holiday.
            if not dates or dates[-1] != aged.t:
                dates.append(aged.t)
            anchor = history.values[source.t]
            for day, df in zip(dates, curve.get_dfs(dates)):
                if day in history.values and day not in history._filled_dates:
                    anchor = history.values[day] * df
                else:
                    history.values[day] = float(anchor / df)
                    history._filled_dates.discard(day)
            continue

        cls = (
            OvernightRateHistory
            if isinstance(index, OvernightRateIndex)
            else TermRateHistory
        )
        if history is None:
            history = cls(index)
            aged.add_index(history)
        if not isinstance(history, cls):
            raise TypeError(f"Incompatible rate history for {index.name}")
        filled = getattr(history, "_filled_dates", ())
        fixings = [
            d
            for d in _business_days(index.calendar, source.t, aged.t)
            if d not in history.rates or d in filled
        ]
        if not fixings:
            continue
        starts = (
            fixings
            if cls is OvernightRateHistory
            else [index.calendar.add_business_days(d, index.spot_lag) for d in fixings]
        )
        ends = [index.get_maturity(d) for d in starts]
        dfs = curve.get_dfs_fwds(starts, ends)
        for d, start, end, df in zip(fixings, starts, ends, dfs):
            rate = Rate.from_discount_factor(
                index.rate_convention.copy(), df, start, end
            )
            history.add_rate(d, rate)


def _project_fx(source: Market, aged: Market) -> None:
    done = set()
    for pair in source.fx_history:
        if pair in done or pair.base_currency == pair.quote_currency:
            continue
        done.add(pair.invert())
        known = source.get_fx_known_until(pair)
        if known >= aged.t:
            # Published levels such as UF may already cover the new date.
            continue
        if known not in source.fx_history[pair].historic_data:
            continue  # Historical observations only, no current quote.
        try:
            source.get_discount_curve(pair.base_currency)
            source.get_discount_curve(pair.quote_currency)
        except (KeyError, ValueError) as error:
            # A market can include an auxiliary spot without its funding curve.
            warnings.warn(
                f"Cannot project {pair} without both funding curves. Keeping its history only. {error}",
                stacklevel=4,
            )
            continue
        # Quoted spot is for its settlement date. This also makes the new
        # cash spot equal the original forward for immediate delivery at aged.t.
        dates = [known + timedelta(days=i) for i in range(1, (aged.t - known).days + 1)]
        settlements = date_ordinals([pair.get_spot_date(d) for d in dates])
        values = source._future_fx_rates_at_ordinals(pair, settlements)
        for day, value in zip(dates, values):
            aged.add_fx_rate(day, FX_Rate(pair, float(value)))


def age_market(source: Market, future_date: date) -> Market:
    from .market import Market

    if future_date <= source.t:
        raise ValueError("Market aging requires a strictly later date")
    curves = {
        key: (
            curve.get_aged_curve(future_date)
            if isinstance(curve, _RebasedCurve)
            else _RebasedCurve(curve.copy(), future_date)
        )
        for key, curve in source.curves.items()
    }
    aged = Market(
        future_date,
        risk_free_index=source.risk_free_index,
        curves=curves,
        indexes_history=deepcopy(source.indexes_history),
        interest_rates=deepcopy(source.interest_rates),
        fx_history=deepcopy(source.fx_history),
    )
    _project_indexes(source, aged)
    _project_fx(source, aged)
    roll_surfaces(source, aged)
    return aged


def roll_surfaces(source: Market, aged: Market, *, fx_policy="forward_variance"):
    """Rebuild quoted smiles with the scenario foreign discount factors."""
    elapsed = (aged.t - source.t).days
    for pair, surface in source.volatility_surfaces.items():
        if callable(fx_policy):
            aged.volatility_surfaces[pair] = fx_policy(pair)
            continue
        foreign = aged.get_discount_curve(pair.base_currency)
        if fx_policy == "forward_variance":
            rolled = surface.get_aged_surface(elapsed, foreign)
        elif fx_policy == "sticky_delta":
            rolled = type(surface)(
                surface.days,
                surface.deltas,
                surface.vols.copy(),
                foreign,
                surface.interpolation_method,
                **surface._interpolation_kwargs,
            )
        else:
            raise ValueError("Unknown FX volatility policy")
        aged.volatility_surfaces[pair] = rolled
    for index, surface in source.cap_floor_vol_surfaces.items():
        aged.cap_floor_vol_surfaces[index] = surface.get_aged_surface(elapsed)
    for index, cube in source.swaption_vol_cubes.items():
        aged.swaption_vol_cubes[index] = cube.get_aged_cube(elapsed)
