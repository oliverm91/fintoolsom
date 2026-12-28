"""Simulate published UF vintages and conditional real curves."""

from datetime import timedelta
import numpy as np
from dateutil.relativedelta import relativedelta

from ..dates import last_known_uf_date, next_cpi_publication_date
from ..market import Currency, FX_Rate
from ..market.uf import extend_with_cpi
from ..models.processes import (
    B,
    integral_covariance,
    integral_covariance_interval,
    is_piecewise_vol,
    vol_value,
)
from ..rates import DAY_BASE, InterpolationMethod, PillarCurve
from .model_set import UFCLP


class UFPaths:
    """Monthly ninths are the modeled forwards. Daily reajustes use rounded levels.

    At each release freeze the next ninth, retaining the surprise in all later
    forwards. Under Q compensate the Gaussian log forward for its covariance
    with the nominal money market account.
    """

    def __init__(self, market, model, measure, end, cross):
        self.market = market
        self.model = model
        self.measure = measure
        self.cross = cross
        self._time_dependent = any(
            len(item) == 3 and is_piecewise_vol(item[2]) for item in cross
        )
        self.anchor = last_known_uf_date(market.t)
        if market.get_fx_known_until(UFCLP) != self.anchor:
            raise ValueError(
                f"Load published UF through {self.anchor} before simulating"
            )
        for i in range((self.anchor - market.t).days + 1):
            market.get_fx_rate(market.t + timedelta(days=i), UFCLP)
        self.releases = {}
        publication = next_cpi_publication_date(market.t)
        while publication <= end:
            self.releases[publication] = last_known_uf_date(publication)
            publication = next_cpi_publication_date(publication)
        self.levels = {}
        self.offsets = {}
        self.offset = 0.0

    def _correction(self, t):
        m = self.model.expectations
        variance = m.sigma**2 * integral_covariance(m.a, m.a, t)
        correction = -0.5 * variance
        if self.measure == "Q":
            for item in self.cross:
                if len(item) == 3:
                    speed, signed_corr, vol_j = item
                    cov = signed_corr * vol_value(vol_j, 0.0) * m.sigma
                else:
                    speed, cov = item
                correction += cov * integral_covariance(m.a, speed, t)
        return correction

    def _correction_between(self, t0: float, t1: float) -> float:
        m = self.model.expectations
        dt = t1 - t0
        correction = -0.5 * m.sigma**2 * float(integral_covariance(m.a, m.a, dt))
        if self.measure == "Q":
            for item in self.cross:
                if len(item) == 3:
                    speed, signed_corr, vol_j = item
                    correction += signed_corr * integral_covariance_interval(
                        m.a, speed, m.sigma, vol_j, t0, t1
                    )
                else:
                    speed, cov = item
                    correction += cov * float(integral_covariance(m.a, speed, dt))
        return float(correction)

    def _initial(self, ends):
        if self.measure == "Q":
            return self.market._future_fx_rates_at_ordinals(
                UFCLP, np.array([d.toordinal() for d in ends])
            )
        targets = []
        level = self.market.get_fx_rate(self.anchor, UFCLP).value
        start = self.anchor
        for end in ends:
            while start < end:
                month = (start.month - 2) % 12
                level *= np.exp(
                    self.model.annual_mean / 12 + self.model.seasonality[month]
                )
                start += relativedelta(months=1)
            targets.append(level)
        return np.array(targets)

    def _forward(self, day, ends, state, offset):
        tau = np.array([(d - day).days for d in ends]) / DAY_BASE
        t = (day - self.market.t).days / DAY_BASE
        maturity = tau + t
        if self._time_dependent:
            adj = np.array(
                [
                    self._correction_between(0.0, float(T))
                    - self._correction_between(t, float(T))
                    for T in maturity
                ],
                dtype=float,
            )
        else:
            adj = self._correction(maturity) - self._correction(tau)
        return self._initial(ends) * np.exp(
            offset + B(self.model.expectations.a, tau) * state + adj
        )

    def step(self, day, state, integral, rng, *, store: bool = True):
        self.offset = self.offset + integral
        if day in self.releases:
            sigma = self.model.surprise_sigma
            self.offset += sigma * rng.standard_normal(len(state)) - 0.5 * sigma**2
            end = self.releases[day]
            self.levels[day] = np.round(
                self._forward(day, [end], state, self.offset), 2
            )
        if store:
            self.offsets[day] = self.offset

    def populate(self, scenario, path, state):
        day = scenario.t
        last = self.anchor
        level = self.market.get_fx_rate(last, UFCLP).value
        for release, end in self.releases.items():
            if release > day:
                break
            target = self.levels[release][path]
            for d, u in extend_with_cpi(
                {last: level}, target / level - 1, last
            ).items():
                if d > last:
                    scenario.add_fx_rate(d, FX_Rate(UFCLP, float(u)))
            last, level = end, target
        # Rebuild relative to today's UF. Beyond the last published level the
        # usual Market funding ratio then returns precisely the monthly forwards.
        nominal = scenario.get_discount_curve(Currency.CLP)
        horizon = min(nominal.last_date, self.market.curves[Currency.CLF].last_date)
        ends = []
        end = last
        while end < horizon or len(ends) < 2:
            end += relativedelta(months=1)
            ends.append(end)
        forwards = self._forward(day, ends, state, self.offsets[day][path])
        known = [day + timedelta(days=i + 1) for i in range((last - day).days)]
        dates = known + ends
        current = scenario.get_fx_rate(day, UFCLP).value
        levels = np.r_[[scenario.get_fx_rate(d, UFCLP).value for d in known], forwards]
        dfs = nominal.get_dfs(dates) * levels / current
        scenario.set_curve(
            Currency.CLF,
            PillarCurve.from_dfs(
                day,
                dates,
                dfs,
                InterpolationMethod.PiecewiseConstant,
                precalculate=False,
            ),
        )
