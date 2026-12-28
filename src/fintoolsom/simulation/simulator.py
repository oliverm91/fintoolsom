"""Correlated market paths with lazily materialized pricing markets."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..market import (
    Currency,
    FX_Rate,
    Market,
    OvernightInterestPriceHistory,
    OvernightRateHistory,
)
from ..models import CIR
from ..models.processes import (
    B,
    _B_integral,
    covariance_root,
    is_piecewise_vol,
    joint_covariance,
    joint_covariance_interval,
    vol_segments,
    vol_value,
)
from ..models.short_rate import GaussianModel
from ..rates import DAY_BASE
from .inflation import UFPaths
from .model_set import ModelSet


class _JointCurve(GaussianModel):
    """A base and its spread share a shift including their cross variance."""

    def __init__(self, curve, speeds, vols, factor_corr):
        self.curve = curve
        self._speeds = np.asarray(speeds, float)
        self._vols = tuple(vols)
        self._factor_corr = np.asarray(factor_corr, float)

    @property
    def speeds(self):
        return self._speeds

    @property
    def vol_schedules(self):
        return self._vols

    @property
    def factor_correlation(self):
        return self._factor_corr


@dataclass
class _CurveDynamics:
    model: object
    indices: list[int]
    signs: np.ndarray

    def integral(self, t, end, integrals):
        return (
            self.model.shift_integral(t, end) + integrals[:, self.indices] @ self.signs
        )

    def curve_at(self, initial, day, state):
        x = state[self.indices] * self.signs
        if isinstance(self.model, CIR):
            x = x[0]
        return self.model.get_curve(day, x, initial)


class _Dynamics:
    def __init__(self, models, market, measure, end):
        self.market = market
        self.measure = measure
        self.fx = dict(models.fx)
        drivers = models.drivers
        if not drivers:
            raise ValueError("Register at least one model")
        self.correlation = models.correlation
        n = len(drivers)
        self.speeds = np.zeros(n)
        self.sigma = np.ones(n)
        self.vols = [1.0] * n
        self.x0 = np.zeros(n)
        self.drift = np.zeros(n)
        self._quanto_links = []  # (foreign_driver_idx, fx_driver_idx)
        self.curves = {}
        self.cir = {}
        self.uf = None
        self.funding = market.risk_free_index
        if (self.fx or models.inflation) and self.funding is None:
            raise ValueError("FX simulation requires a funding index")
        for key in models.order:
            node = models.curves[key]
            model = node.model
            initial = market.curves[key]
            first = drivers.index((key, 0))
            if isinstance(model, CIR):
                if (
                    node.base_curve is not None
                    or np.count_nonzero(self.correlation[first]) != 1
                ):
                    raise ValueError("CIR requires an independent principal factor")
                self.cir[first] = model
                self.x0[first] = model.x0
                indices = [first]
            else:
                indices = list(range(first, first + len(model.speeds)))
                self.speeds[indices] = model.speeds
                schedules = model.vol_schedules
                for idx, sched in zip(indices, schedules):
                    self.vols[idx] = sched
                    self.sigma[idx] = vol_value(sched, 0.0)
                self.x0[indices] = model.initial_state
            signs = np.ones(len(indices))
            if node.base_curve is None:
                if model.shifted:
                    model = model.fit_curve(initial)
            elif key == Currency.CLF and models.inflation:
                if (
                    node.base_curve != self.funding
                    or self.funding.currency != Currency.CLP
                ):
                    raise ValueError("UF must reference the CLP funding curve")
                self.uf_index = first
                continue
            else:
                base = self.curves[node.base_curve]
                if not all(
                    isinstance(m, GaussianModel) and m.shifted
                    for m in (base.model, model)
                ):
                    raise ValueError(
                        "Joint derived dynamics require shifted Gaussian curves"
                    )
                indices = base.indices + indices
                signs = np.r_[base.signs, signs * node.transformation.sign]
                signed_corr = self.correlation[np.ix_(indices, indices)] * np.outer(
                    signs, signs
                )
                joint_vols = [self.vols[idx] for idx in indices]
                model = _JointCurve(initial, self.speeds[indices], joint_vols, signed_corr)
            self.curves[key] = _CurveDynamics(model, indices, signs)

        for key, initial in market.curves.items():
            if initial.curve_date != market.t or end >= initial.last_date:
                raise ValueError(f"Simulation outside curve horizon for {key}")
            if key not in models.curves:
                # No shocks for unassigned curves. Preserve forward discount ratios.
                self.curves[key] = _CurveDynamics(
                    _JointCurve(initial, np.empty(0), (), np.empty((0, 0))),
                    [],
                    np.empty(0),
                )
        if models.inflation:
            base = self.curves[self.funding]
            if not isinstance(base.model, GaussianModel):
                raise ValueError("UF expectations require Gaussian nominal rates")
            k = self.uf_index
            cross = [
                (
                    self.speeds[j],
                    w * self.correlation[j, k],
                    self.vols[j],
                )
                for w, j in zip(base.signs, base.indices)
            ]
            self.uf = UFPaths(market, models.inflation, measure, end, cross)
        self.fx_indices = {}
        foreign_drivers = set()
        for pair, fx in self.fx.items():
            if pair.quote_currency != self.funding.currency:
                raise ValueError("Quote FX in the funding index currency")
            if pair.base_currency not in self.curves:
                raise ValueError("Missing foreign discount curve")
            k = drivers.index((pair, 0))
            self.fx_indices[pair] = k
            self.vols[k] = fx.sigma
            self.sigma[k] = vol_value(fx.sigma, 0.0)
            if measure == "Q":
                indices = self.curves[pair.base_currency].indices
                if foreign_drivers.intersection(indices) or set(
                    self.curves[self.funding].indices
                ).intersection(indices):
                    raise ValueError(
                        "Foreign and domestic rates require separate factors"
                    )
                foreign_drivers.update(indices)
                for i in indices:
                    self._quanto_links.append((i, k))
                    self.drift[i] = (
                        -self.sigma[i] * self.correlation[i, k] * self.sigma[k]
                    )
        self.is_time_dependent = any(is_piecewise_vol(v) for v in self.vols)

    def step(self, state, t, end, rng, roots):
        dt = end - t
        n = len(self.speeds)
        b = B(self.speeds, dt)
        if not self.is_time_dependent:
            if dt not in roots:
                roots[dt] = covariance_root(
                    joint_covariance(self.speeds, self.correlation, dt)
                )
            noise = rng.standard_normal((len(state), 2 * n)) @ roots[dt].T
            dw, di = np.split(noise, 2, axis=1)
            drift_weight = np.divide(
                dt - b,
                self.speeds,
                out=np.full_like(b, dt * dt / 2),
                where=self.speeds != 0,
            )
            new = state * np.exp(-self.speeds * dt) + dw * self.sigma + b * self.drift
            integral = state * b + di * self.sigma + drift_weight * self.drift
            fx_shocks = dw * self.sigma
        else:
            key = (round(t, 10), round(end, 10))
            if key not in roots:
                roots[key] = covariance_root(
                    joint_covariance_interval(
                        self.speeds, self.vols, self.correlation, t, end
                    )
                )
            noise = rng.standard_normal((len(state), 2 * n)) @ roots[key].T
            dw, di = np.split(noise, 2, axis=1)
            drift_x = np.zeros(n, dtype=float)
            drift_int = np.zeros(n, dtype=float)
            if self._quanto_links:
                for u0, u1, sig in vol_segments(self.vols, t, end):
                    du = u1 - u0
                    sk = end - u1
                    for i, k_fx in self._quanto_links:
                        a = float(self.speeds[i])
                        d_i = -sig[i] * self.correlation[i, k_fx] * sig[k_fx]
                        drift_x[i] += d_i * float(np.exp(-a * sk) * B(a, du))
                        drift_int[i] += d_i * (
                            float(B(a, sk)) * du
                            + float(np.exp(-a * sk)) * _B_integral(a, du)
                        )
            new = state * np.exp(-self.speeds * dt) + dw + drift_x
            integral = state * b + di + drift_int
            fx_shocks = dw
        for i, model in self.cir.items():
            new[:, i] = model.transition(state[:, i], dt, rng)
            # Exact marginal CIR transitions with trapezoidal integrated rates.
            integral[:, i] = 0.5 * dt * (state[:, i] + new[:, i])
        return new, integral, fx_shocks


@dataclass
class Simulation:
    """Arrays indexed by date, then path. State columns follow ModelSet.drivers."""

    dates: tuple[date, ...]
    states: dict
    discounts: dict
    cash_fx: dict
    drivers: tuple
    _dynamics: _Dynamics

    def _curves(self, day, path):
        dynamics = self._dynamics
        return {
            k: c.curve_at(dynamics.market.curves[k], day, self.states[day][path])
            for k, c in dynamics.curves.items()
        }

    def get_market(self, day, path=0):
        """Return an independent Market including grid fixings up to day."""
        if day not in self.states:
            raise KeyError(day)
        if not 0 <= path < len(self.states[day]):
            raise IndexError(path)
        dynamics = self._dynamics
        original = dynamics.market
        curves = self._curves(day, path)
        market = Market(
            day,
            risk_free_index=original.risk_free_index,
            curves=curves,
            indexes_history=deepcopy(original.indexes_history),
            interest_rates=deepcopy(original.interest_rates),
            fx_history={p: h.copy() for p, h in original.fx_history.items()},
        )
        for d in self.dates:
            if d > day:
                break
            step_curves = curves if d == day else self._curves(d, path)
            for pair, paths in self.cash_fx.items():
                spot = pair.get_spot_date(d)
                ratio = step_curves[pair.base_currency].get_df(spot) / step_curves[
                    dynamics.funding
                ].get_df(spot)
                market.add_fx_rate(d, FX_Rate(pair, float(paths[d][path] * ratio)))
            for name, history in market.indexes_history.items():
                index = history.index
                if index not in step_curves:
                    continue
                if isinstance(history, OvernightInterestPriceHistory):
                    levels = original.indexes_history[name].values
                    if original.t in levels:
                        history.add_value(
                            d, levels[original.t] / self.discounts[index][d][path]
                        )
                elif isinstance(
                    history, OvernightRateHistory
                ) and not index.calendar.is_holiday(d):
                    rate = step_curves[index].get_forward_rate(
                        d, index.get_maturity(d), index.rate_convention
                    )
                    history.add_rate(d, rate)
        if dynamics.uf:
            dynamics.uf.populate(
                market, path, self.states[day][path, dynamics.uf_index]
            )
        return market

    def get_markets(self, path=0):
        return {d: self.get_market(d, path) for d in self.dates}

    def rebootstrap(self, day, quotes, path=0, **kwargs):
        """Rebuild from a full set of scenario quotes using the usual curve builder."""
        from ..curve_builder import build_curves

        market = self.get_market(day, path)
        market.curves.clear()
        build_curves(list(quotes), market, **kwargs)
        return market


class MarketSimulator:
    def __init__(self, models: ModelSet):
        self.models = models

    def simulate(
        self, market: Market, dates, n_paths=1, *, measure="Q", seed=None
    ) -> Simulation:
        """Simulate at strictly increasing future dates, inserting CPI releases.

        Under P use GBM drift and the supplied rate dynamics. Under domestic Q
        use integrated funding rates for FX carry. Curves are re-anchored at the
        supplied close for every shifted model.
        """
        dates = tuple(dates)
        if not dates or any(d <= p for d, p in zip(dates, (market.t, *dates))):
            raise ValueError("Expected strictly increasing future dates")
        if measure not in ("P", "Q") or n_paths < 1:
            raise ValueError("Use a positive path count and P or Q")
        rng = np.random.default_rng(seed)
        dynamics = _Dynamics(self.models, market, measure, dates[-1])
        state = np.tile(dynamics.x0, (n_paths, 1))
        cash = {
            p: np.full(n_paths, market.get_cash_fx_rate(p).value, dtype=float)
            for p in dynamics.fx
        }
        log_df = {key: np.zeros(n_paths) for key in dynamics.curves}
        result = Simulation(
            dates,
            {},
            {key: {} for key in log_df},
            {p: {} for p in cash},
            self.models.drivers,
            dynamics,
        )
        requested = set(dates)
        grid = sorted(requested.union(dynamics.uf.releases if dynamics.uf else ()))
        previous = market.t
        roots = {}
        for day in grid:
            dt = (day - previous).days / DAY_BASE
            t = (previous - market.t).days / DAY_BASE
            end = (day - market.t).days / DAY_BASE
            state, integral, fx_shocks = dynamics.step(state, t, end, rng, roots)
            rates = {
                k: c.integral(t, end, integral) for k, c in dynamics.curves.items()
            }
            for k, v in rates.items():
                log_df[k] -= v
            for p, fx in dynamics.fx.items():
                drift = (
                    rates[dynamics.funding] - rates[p.base_currency]
                    if measure == "Q"
                    else fx.mu * dt
                )
                fx_var = fx.integrated_variance(t, end)
                cash[p] = cash[p] * np.exp(
                    drift - 0.5 * fx_var + fx_shocks[:, dynamics.fx_indices[p]]
                )
            if dynamics.uf:
                i = dynamics.uf_index
                dynamics.uf.step(day, state[:, i], integral[:, i], rng)
            if day in requested:
                result.states[day] = state
                for k, v in log_df.items():
                    result.discounts[k][day] = np.exp(v)
                for p, v in cash.items():
                    result.cash_fx[p][day] = v
            previous = day
        return result
