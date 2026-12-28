"""Dated survival structures and conditional default scenarios (Act/365)."""

from dataclasses import dataclass
from datetime import date
import warnings
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class SurvivalCurve:
    curve_date: date
    dates: tuple[date, ...]
    hazards: tuple[float, ...]
    measure: str
    recovery_rate: float = 0.4
    source: str = "supplied"

    def __post_init__(self):
        object.__setattr__(self, "dates", tuple(self.dates))
        object.__setattr__(self, "hazards", tuple(self.hazards))
        if (
            self.measure not in ("P", "Q")
            or not 0 <= self.recovery_rate < 1
            or not self.dates
            or len(self.hazards) != len(self.dates)
            or any(x >= y for x, y in zip((self.curve_date, *self.dates), self.dates))
            or not np.isfinite(self.hazards).all()
            or min(self.hazards) < 0
        ):
            raise ValueError("Invalid survival curve")

    @classmethod
    def from_flat_hazard(
        cls, curve_date, hazard, *, measure, recovery_rate=0.4, source="flat"
    ):
        return cls(curve_date, (date.max,), (hazard,), measure, recovery_rate, source)

    @classmethod
    def from_flat_spread(cls, curve_date, spread, recovery_rate=0.4):
        if not 0 <= recovery_rate < 1:
            raise ValueError("Invalid recovery")
        return cls.from_flat_hazard(
            curve_date,
            spread / (1 - recovery_rate),
            measure="Q",
            recovery_rate=recovery_rate,
            source="flat_spread_proxy",
        )

    @classmethod
    def from_survivals(
        cls,
        curve_date,
        dates,
        survivals,
        *,
        measure,
        recovery_rate=0.4,
        source="survivals",
    ):
        dates = tuple(dates)
        s = np.r_[1.0, survivals]
        dt = np.diff([d.toordinal() for d in (curve_date, *dates)]) / 365
        if len(s) != len(dt) + 1 or np.any(s <= 0) or np.any(dt <= 0):
            raise ValueError("Need strictly increasing dates and positive survival")
        return cls(
            curve_date, dates, -np.diff(np.log(s)) / dt, measure, recovery_rate, source
        )

    @classmethod
    def from_pds(cls, curve_date, dates, pds, **kwargs):
        return cls.from_survivals(curve_date, dates, 1 - np.asarray(pds), **kwargs)

    def cumulative_hazard(self, dates):
        scalar = isinstance(dates, date)
        d = np.array(
            [(day - self.curve_date).days for day in ([dates] if scalar else dates)]
        )
        if np.any(d < 0):
            raise ValueError("Before the credit curve date")
        knots = np.array([0, *[(day - self.curve_date).days for day in self.dates]])
        integrated = np.r_[0, np.cumsum(np.diff(knots) * self.hazards)]
        values = (
            np.interp(d, knots, integrated)
            + np.maximum(d - knots[-1], 0) * self.hazards[-1]
        ) / 365
        return float(values[0]) if scalar else values

    def get_survival(self, dates):
        return np.exp(-self.cumulative_hazard(dates))

    def get_pd(self, dates):
        return -np.expm1(-self.cumulative_hazard(dates))

    def get_incremental_pd(self, starts, ends):
        delta = self.get_survival(starts) - self.get_survival(ends)
        if np.any(delta < 0):
            raise ValueError("Reversed default interval")
        return delta

    def get_hazard_rate(self, start, end):
        if end <= start:
            raise ValueError("Empty hazard interval")
        return (
            (self.cumulative_hazard(end) - self.cumulative_hazard(start))
            * 365
            / (end - start).days
        )

    def get_aged_curve(self, future_date):
        if future_date < self.curve_date:
            raise ValueError("Cannot roll backwards")
        i = sum(d <= future_date for d in self.dates)
        return SurvivalCurve(
            future_date,
            self.dates[i:] or (date.max,),
            self.hazards[i:] or self.hazards[-1:],
            self.measure,
            self.recovery_rate,
            self.source,
        )

    def sample(self, dates, n_paths, seed=None):
        """Independent default rows on a grid including the initial close."""
        dates = tuple(dates)
        if (
            not dates
            or dates[0] != self.curve_date
            or n_paths < 1
            or any(a >= b for a, b in zip(dates, dates[1:]))
        ):
            raise ValueError("Use increasing dates starting at the curve date")
        thresholds = np.random.default_rng(seed).exponential(size=n_paths)
        return np.searchsorted(self.cumulative_hazard(dates), thresholds, side="left")

    def parallel_bump_bps(self, bps):
        """Bump intensity in basis points. Use cds_cs01 for quoted spread risk."""
        return SurvivalCurve(
            self.curve_date,
            self.dates,
            np.array(self.hazards) + bps * 1e-4,
            self.measure,
            self.recovery_rate,
            self.source,
        )


def proxy_curve(peers, weights=None, *, spread_bps=0.0, source="peer_proxy"):
    """Pool comparable Q hazard curves supplied by caller on their union grid."""
    peers = tuple(peers)
    if not peers or any(
        c.measure != "Q"
        or c.curve_date != peers[0].curve_date
        or c.recovery_rate != peers[0].recovery_rate
        for c in peers
    ):
        raise ValueError("Provide aligned Q peers with the same recovery")
    if weights is not None and (np.any(np.asarray(weights) < 0) or sum(weights) <= 0):
        raise ValueError("Invalid peer weights")
    days = sorted(set().union(*(c.dates for c in peers)))
    first = peers[0]
    h = [
        np.average([c.get_hazard_rate(s, e) for c in peers], weights=weights)
        for s, e in zip([first.curve_date] + days, days)
    ]
    return SurvivalCurve(
        first.curve_date,
        days,
        np.array(h) + spread_bps * 1e-4 / (1 - first.recovery_rate),
        "Q",
        first.recovery_rate,
        source,
    )


def survival_curve_from_z_spread(
    curve_date, z_spread_bps, *, liquidity_bps=0.0, recovery_rate=0.4
):
    warnings.warn(
        "Bond spread proxy can include liquidity, tax and option premia", stacklevel=2
    )
    if not 0 <= recovery_rate < 1:
        raise ValueError("Invalid recovery")
    return SurvivalCurve.from_flat_hazard(
        curve_date,
        (z_spread_bps - liquidity_bps) * 1e-4 / (1 - recovery_rate),
        measure="Q",
        recovery_rate=recovery_rate,
        source="bond_spread_proxy",
    )


@dataclass(frozen=True)
class DefaultScenarios:
    """Conditional survival given factor paths, including the initial close."""

    curve: SurvivalCurve
    dates: tuple[date, ...]
    survival: np.ndarray

    def __post_init__(self):
        s = np.asarray(self.survival, float)
        if (
            not self.dates
            or self.dates[0] != self.curve.curve_date
            or any(d >= e for d, e in zip(self.dates, self.dates[1:]))
            or s.ndim != 2
            or len(s) != len(self.dates)
            or not s.shape[1]
            or not np.isfinite(s).all()
            or np.any(s[0] != 1)
            or np.any(np.diff(s, axis=0) > 0)
            or np.any(s < 0)
        ):
            raise ValueError("Invalid conditional survival paths")
        object.__setattr__(self, "survival", s)

    def sample(self, seed=None):
        """First grid index in default, len(dates) if still alive at horizon."""
        u = np.random.default_rng(seed).random(self.survival.shape[1])
        return (self.survival > u).sum(axis=0)


def wrong_way_risk(curve, dates, factor, beta):
    """Cox intensity on lagged risk scores. Match marginal survival on every date.

    A positive beta raises hazard on paths with high input scores. Supply
    standardized, observable scores at the start of each interval.
    """
    dates = tuple(dates)
    x = np.asarray(factor, float)
    if (
        x.ndim != 2
        or len(x) != len(dates)
        or not np.isfinite(x).all()
        or not np.isfinite(beta)
    ):
        raise ValueError("Expected finite date-by-path scores")
    targets = curve.get_survival(dates)
    s = np.ones_like(x)
    for i in range(1, len(dates)):
        if targets[i] == targets[i - 1]:
            s[i] = s[i - 1]
            continue
        w = np.exp(np.clip(beta * x[i - 1], -25, 25))

        def residual(a):
            return np.mean(s[i - 1] * np.exp(-a * w)) - targets[i]

        upper = 1.0
        while residual(upper) > 0:
            upper *= 2
        a = brentq(residual, 0, upper) if residual(0) > 0 else 0.0
        s[i] = s[i - 1] * np.exp(-a * w)
    return DefaultScenarios(curve, dates, s)


def survival_curve_from_bonds(market, quotes, *, recovery_rate=0.4):
    """Bootstrap a Q proxy from (bond, dirty price per 100 original) pairs.

    Supply one bullet or amortising bond per pillar from one credit family
    with consistent currency and seniority. Prices must be as of market.t.
    """
    from ..portfolio.positions import BondPosition

    strip = sorted(quotes, key=lambda item: item[0].end_dates[-1])
    if not strip:
        raise ValueError("No bond quotes")
    warnings.warn(
        "Bond prices can include liquidity, tax and option premia", stacklevel=2
    )
    days = []
    hazards = []
    for bond, price in strip:
        if (
            bond.currency != strip[0][0].currency
            or not np.isfinite(price)
            or price <= 0
        ):
            raise ValueError("Need positive dirty prices in a single currency")
        days.append(bond.end_dates[-1])

        def residual(hazard):
            candidate = SurvivalCurve(
                market.t,
                days,
                hazards + [hazard],
                "Q",
                recovery_rate,
                "bond_price_proxy",
            )
            p = BondPosition(bond, survival=candidate)
            return p.valuate(market, p.currency) / p.scale - price

        if abs(residual(0)) < 1e-12:
            hazards.append(0.0)
        else:
            try:
                h = brentq(residual, 0.0, 20.0)
            except ValueError as exc:
                raise ValueError(
                    f"No nonnegative hazard fits bond at {days[-1]}"
                ) from exc
            hazards.append(h)
    return SurvivalCurve(
        market.t, days, hazards, "Q", recovery_rate, "bond_price_proxy"
    )
