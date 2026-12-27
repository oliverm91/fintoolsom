"""Constant-tenor observations. Yields and forwards are continuous Act/365."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from numbers import Real
from typing import NamedTuple

import numpy as np
from dateutil.relativedelta import relativedelta

from ..dates import Term
from ..rates import Curve, DAY_BASE

Tenor = Term | timedelta | str | float


def maturity(day: date, tenor: Tenor) -> date:
    """Terms use their own adjustments. Strings are unadjusted and numbers are years."""
    if isinstance(tenor, Term):
        return tenor.advance(day)
    if isinstance(tenor, timedelta):
        return day + tenor
    if isinstance(tenor, Real):
        return day + timedelta(days=round(float(tenor) * DAY_BASE))
    if isinstance(tenor, str) and tenor[:-1].isdigit():
        unit = {"D": "days", "W": "weeks", "M": "months", "Y": "years"}.get(
            tenor[-1].upper()
        )
        if unit:
            return day + relativedelta(**{unit: int(tenor[:-1])})
    raise ValueError(f"Invalid tenor {tenor!r}")


class PCAResult(NamedTuple):
    eigenvalues: np.ndarray
    loadings: np.ndarray
    explained_variance_ratio: np.ndarray
    scores: np.ndarray


class CurveHistory:
    """One curve role across sorted closes. Panels have shape (dates, tenors)."""

    def __init__(self, curves: Mapping[date, Curve]):
        self.curves = dict(sorted(curves.items()))
        if any(c.curve_date != d for d, c in self.curves.items()):
            raise ValueError("Curve date must match its history key")

    @property
    def dates(self) -> tuple[date, ...]:
        return tuple(self.curves)

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, day: date) -> Curve:
        return self.curves[day]

    def between(self, start: date = date.min, end: date = date.max) -> CurveHistory:
        if end < start:
            raise ValueError("End precedes start")
        return CurveHistory({d: c for d, c in self.curves.items() if start <= d <= end})

    def _panel(self, tenors, *, starts=None, discount=False):
        if starts is not None and len(starts) != len(tenors):
            raise ValueError("One start per end tenor is required")
        panel = np.empty((len(self), len(tenors)))
        for i, (day, curve) in enumerate(self.curves.items()):
            ends = [maturity(day, t) for t in tenors]
            begin = (
                [day] * len(ends)
                if starts is None
                else [maturity(day, t) for t in starts]
            )
            if any(
                a < day or b < a or (a == b and not discount)
                for a, b in zip(begin, ends)
            ):
                raise ValueError(f"Invalid tenor interval on {day}")
            dfs = (
                curve.get_dfs(ends)
                if starts is None
                else curve.get_dfs_fwds(begin, ends)
            )
            if np.any(dfs <= 0) or not np.all(np.isfinite(dfs)):
                raise ValueError(f"Invalid discount factor on {day}")
            if discount:
                panel[i] = dfs
            else:
                panel[i] = (
                    -np.log(dfs)
                    * DAY_BASE
                    / np.array([(b - a).days for a, b in zip(begin, ends)])
                )
        return panel

    def get_dfs(self, tenors: Sequence[Tenor]):
        return self._panel(tenors, discount=True)

    def get_zero_rates(self, tenors: Sequence[Tenor]):
        return self._panel(tenors)

    def get_forward_rates(
        self, start_tenors: Sequence[Tenor], end_tenors: Sequence[Tenor]
    ):
        """Both endpoints are measured from each close, e.g. [1], [2] for 1y1y."""
        return self._panel(end_tenors, starts=start_tenors)

    def get_changes(self, tenors, lag: int = 1):
        if lag < 1 or lag >= len(self):
            raise ValueError("Lag must be positive and shorter than the sample")
        rates = self.get_zero_rates(tenors)
        return rates[lag:] - rates[:-lag]

    def get_spread_history(self, reference: CurveHistory, tenors=None):
        """Self minus reference on common dates. Omit tenors for a curve-valued history."""
        from ..risk_factors import AdditiveSpread

        spread = AdditiveSpread()
        common = {
            d: spread.extract(c, reference[d])
            for d, c in self.curves.items()
            if d in reference.curves
        }
        if not common:
            raise ValueError("Curve histories have no common dates")
        result = CurveHistory(common)
        return result if tenors is None else result.get_zero_rates(tenors)

    def pca(self, tenors, lag=1) -> PCAResult:
        changes = self.get_changes(tenors, lag)
        if len(changes) < 2 or not changes.shape[1]:
            raise ValueError("PCA needs at least two changes and one tenor")
        centered = changes - changes.mean(axis=0)
        _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
        values = singular**2 / (len(centered) - 1)
        if not values.sum():
            raise ValueError("No variation in curve changes")
        return PCAResult(values, vectors.T, values / values.sum(), centered @ vectors.T)
