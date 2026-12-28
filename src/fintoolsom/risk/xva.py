"""Pathwise first-to-default loss under conditional independence of default clocks."""

from dataclasses import dataclass, replace
import numpy as np
from ..credit import DefaultScenarios, SurvivalCurve
from .exposure import Counterparty, ExposureCalculator, ExposureProfile


@dataclass(frozen=True)
class XVAResult:
    unilateral_cva: float
    unilateral_dva: float
    cva: float
    dva: float
    cva_steps: np.ndarray
    dva_steps: np.ndarray
    measures: tuple

    @property
    def bcva(self):
        return self.dva - self.cva

    @property
    def market_consistent_measures(self):
        return set(self.measures) == {"Q"}


class XVACalculator:
    @classmethod
    def incremental(
        cls,
        valuation,
        counterparty,
        trade_id,
        own=None,
        *,
        simulation=None,
        allow_mixed=False,
    ):
        """Change from adding one position, rebuilding variation margin both ways.

        A negative incremental CVA is possible when the position offsets others.
        """
        if not isinstance(counterparty, Counterparty):
            raise TypeError("Need a counterparty with explicit netting sets")
        groups = counterparty.netting_sets
        if not any(trade_id in s.trade_ids for s in groups):
            raise KeyError(trade_id)
        remaining = []
        for group in groups:
            ids = tuple(k for k in group.trade_ids if k != trade_id)
            if ids:
                remaining.append(replace(group, trade_ids=ids))

        def value(sets):
            if sets:
                exp = ExposureCalculator.calculate(
                    valuation, sets, simulation=simulation
                )
            else:
                zero = np.zeros_like(valuation.discounts)
                exp = ExposureProfile(
                    valuation.dates, zero, zero, valuation.discounts, valuation.measure
                )
            return cls.calculate(exp, counterparty, own, allow_mixed=allow_mixed)

        full = value(groups)
        before = value(remaining)
        return XVAResult(
            full.unilateral_cva - before.unilateral_cva,
            full.unilateral_dva - before.unilateral_dva,
            full.cva - before.cva,
            full.dva - before.dva,
            full.cva_steps - before.cva_steps,
            full.dva_steps - before.dva_steps,
            full.measures,
        )

    @staticmethod
    def calculate(exposure, counterparty, own=None, *, allow_mixed=False):
        """Positive CVA loss and DVA benefit. Apply DVA - CVA to clean PV.

        Spread default intensity uniformly inside each interval in log survival.
        Use trapezoidal discounted exposures and exact competing-clock shares.
        """
        measures = [exposure.measure]

        def inputs(item):
            if isinstance(item, Counterparty):
                item = item.survival_curve
            if isinstance(item, DefaultScenarios):
                if (
                    item.dates != exposure.dates
                    or item.survival.shape != exposure.positive.shape
                ):
                    raise ValueError("Default paths and exposures must align")
                curve = item.curve
                s = item.survival
                if np.any(s <= 0):
                    raise ValueError("Zero conditional survival on grid")
                h = -np.diff(np.log(s), axis=0)
            elif isinstance(item, SurvivalCurve):
                curve = item
                s = curve.get_survival(exposure.dates)[:, None]
                h = np.diff(curve.cumulative_hazard(exposure.dates))[:, None]
            else:
                raise ValueError("Supply an explicit default curve")
            if curve.curve_date != exposure.dates[0]:
                raise ValueError("Unaligned credit as-of date")
            measures.append(curve.measure)
            return s, h, 1 - curve.recovery_rate

        sc, hc, lc = inputs(counterparty)
        so, ho, lo = (
            inputs(own)
            if own is not None
            else (np.ones_like(sc), np.zeros_like(hc), 0.0)
        )
        if len(set(measures)) != 1 and not allow_mixed:
            raise ValueError("Mixed probability measures require allow_mixed=True")

        def loss(paths, lgd):
            v = paths * exposure.discounts
            return lgd * (v[1:] + v[:-1]) / 2

        pos = loss(exposure.positive, lc)
        neg = loss(-exposure.negative, lo)
        h = hc + ho
        common = (
            sc[:-1]
            * so[:-1]
            * np.divide(-np.expm1(-h), h, out=np.ones_like(h), where=h > 0)
        )
        c = (pos * hc * common).mean(axis=1)
        d = (neg * ho * common).mean(axis=1)
        return XVAResult(
            float((-np.diff(sc, axis=0) * pos).mean(axis=1).sum()),
            float((-np.diff(so, axis=0) * neg).mean(axis=1).sum()),
            float(c.sum()),
            float(d.sum()),
            c,
            d,
            tuple(measures),
        )
