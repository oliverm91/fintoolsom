"""Affine short-rate models with Act/365 times. Shifted models fit a Curve."""

from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import date
import numpy as np
from scipy.special import ndtr
from scipy.stats import ncx2

from ..rates import Curve, DAY_BASE
from .processes import (
    B,
    OrnsteinUhlenbeck,
    SquareRoot,
    VolParam,
    check_parameters,
    covariance_root,
    factor_covariance,
    factor_covariance_interval,
    integral_variance,
    integral_variance_interval,
    is_piecewise_vol,
    joint_covariance,
    joint_covariance_interval,
    vol_segments,
    vol_value,
)


def curve_df(curve: Curve, t):
    """Use daily DFs directly and interpolate log DFs for fractional days."""
    days = np.asarray(t, float) * DAY_BASE
    if np.any(days < 0) or not np.isfinite(days).all():
        raise ValueError("Invalid curve time")
    start = np.floor(days).astype(np.int64)
    frac = days - start
    ordinals = (start + curve.curve_date.toordinal()).reshape(-1)
    left = curve._dfs_at_ordinals(ordinals).reshape(days.shape)
    if not np.any(frac):
        return left
    right = curve._dfs_at_ordinals(ordinals + 1).reshape(days.shape)
    return left * (right / left) ** frac


def black_price(forward, strike, volatility, is_call=True):
    """Undiscounted Black value with total log standard deviation."""
    if strike <= 0 or forward <= 0 or volatility < 0:
        raise ValueError("Invalid option inputs")
    sign = 1 if is_call else -1
    if volatility == 0:
        return max(sign * (forward - strike), 0.0)
    d1 = np.log(forward / strike) / volatility + volatility / 2
    return sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * (d1 - volatility)))


@dataclass
class ConditionalCurve(Curve):
    """Curve observed on a scenario date. Aging holds its observed state fixed."""

    model: ShortRateModel
    curve_date: date
    state: np.ndarray
    origin: date
    horizon: date
    spread: float = 0.0
    observation: date | None = None

    def __post_init__(self):
        if self.observation is None:
            self.observation = self.curve_date
        self.state = np.array(self.state, float, copy=True)

    @property
    def last_date(self):
        return self.horizon

    def get_dfs(self, dates):
        t = (self.observation - self.origin).days / DAY_BASE
        times = np.array([(d - self.origin).days for d in dates]) / DAY_BASE
        start = (self.curve_date - self.origin).days / DAY_BASE
        dfs = self.model.bond_price(t, times, self.state)
        if start != t:
            dfs = dfs / self.model.bond_price(t, start, self.state)
        return dfs * np.exp(-self.spread * (times - start))

    def get_aged_curve(self, date):
        self._check_aging_date(date)
        return replace(self, curve_date=date)

    def parallel_bump_bps(self, bps):
        return replace(self, spread=self.spread + bps / 10000)

    def copy(self):
        return replace(self)


class ShortRateModel:
    curve = None
    shifted = False

    def fit_curve(self, curve):
        if not self.shifted:
            raise ValueError("Only shifted models fit an arbitrary initial curve")
        return replace(self, curve=curve.copy())

    def get_df(self, t):
        if self.shifted:
            if self.curve is None:
                raise ValueError("Fit an initial curve first")
            return curve_df(self.curve, t)
        return self.bond_price(0, t, self.initial_state)

    def get_curve(self, day, state, initial_curve=None):
        curve = self.curve if self.curve is not None else initial_curve
        if curve is None or not curve.curve_date <= day < curve.last_date:
            raise ValueError("Scenario date must be within the initial horizon")
        return ConditionalCurve(self, day, state, curve.curve_date, curve.last_date)

    def bond_option(self, expiry, maturity, strike, is_call=True):
        if not 0 <= expiry <= maturity or strike <= 0:
            raise ValueError("Invalid bond option dates or strike")
        p, q = self.get_df(expiry), self.get_df(maturity)
        if expiry == 0 or maturity == expiry:
            return p * black_price(q / p, strike, 0, is_call)
        call = self._bond_call(expiry, maturity, strike)
        return float(call if is_call else call - q + strike * p)

    def caplet(self, expiry, maturity, strike, accrual=None, is_cap=True):
        accrual = maturity - expiry if accrual is None else accrual
        if accrual <= 0 or 1 + strike * accrual <= 0:
            raise ValueError("Invalid caplet accrual or strike")
        scale = 1 + strike * accrual
        return scale * self.bond_option(expiry, maturity, 1 / scale, not is_cap)


class GaussianModel(ShortRateModel):
    """States are centered OU factors, with last axis indexing the factors."""

    shifted = True

    @property
    def speeds(self):
        return np.array([self.a])

    @property
    def vol_schedules(self) -> tuple[VolParam, ...]:
        return (self.sigma,)

    @property
    def factor_correlation(self) -> np.ndarray:
        return np.ones((1, 1), dtype=float)

    @property
    def is_time_dependent(self) -> bool:
        return any(is_piecewise_vol(v) for v in self.vol_schedules)

    @property
    def covariance(self):
        s0 = np.array([vol_value(v, 0.0) for v in self.vol_schedules], dtype=float)
        return self.factor_correlation * np.outer(s0, s0)

    @property
    def initial_state(self):
        return np.zeros(len(self.speeds))

    def variance_between(self, t0, t1):
        """Exact variance of ``sum_i int_{t0}^{t1} x_i(u) du`` given ``F_{t0}``."""
        t1_arr = np.asarray(t1, float)
        if not self.is_time_dependent:
            return integral_variance(self.speeds, self.covariance, t1_arr - float(t0))
        if t1_arr.ndim == 0:
            return integral_variance_interval(
                self.speeds,
                self.vol_schedules,
                self.factor_correlation,
                float(t0),
                float(t1_arr),
            )
        # Integrate each constant-covariance segment for all maturities.
        # Truncation at zero excludes segments beyond a given maturity.
        result = np.zeros_like(t1_arr)
        if not t1_arr.size:
            return result
        if np.any(t1_arr < t0):
            raise ValueError("Negative variance interval")
        for left, right, sigma in vol_segments(
            self.vol_schedules, float(t0), float(t1_arr.max())
        ):
            cov = self.factor_correlation * np.outer(sigma, sigma)
            result += integral_variance(
                self.speeds, cov, np.maximum(t1_arr - left, 0.0)
            )
            result -= integral_variance(
                self.speeds, cov, np.maximum(t1_arr - right, 0.0)
            )
        return result

    def variance(self, t):
        return self.variance_between(0.0, t)

    def factor_cov(self, t0: float, t1: float) -> np.ndarray:
        if not self.is_time_dependent:
            return factor_covariance(self.speeds, self.covariance, t1 - t0)
        return factor_covariance_interval(
            self.speeds, self.vol_schedules, self.factor_correlation, t0, t1
        )

    def moments(self, state, dt, t0: float = 0.0):
        if dt < 0:
            raise ValueError("Negative time step")
        return np.asarray(state) * np.exp(-self.speeds * dt), self.factor_cov(
            t0, t0 + dt
        )

    def shift_integral(self, t, end):
        return np.log(self.get_df(t) / self.get_df(end)) + 0.5 * (
            self.variance(end) - self.variance(t)
        )

    def transition_with_integral(self, state, t, end, rng):
        if end < t:
            raise ValueError("Negative time step")
        dt = end - t
        n = len(self.speeds)
        state = np.atleast_1d(state)
        if self.is_time_dependent:
            cov = joint_covariance_interval(
                self.speeds, self.vol_schedules, self.factor_correlation, t, end
            )
        else:
            cov = joint_covariance(self.speeds, self.covariance, dt)
        noise = rng.standard_normal((*state.shape[:-1], 2 * n)) @ covariance_root(cov).T
        new = state * np.exp(-self.speeds * dt) + noise[..., :n]
        integral = self.shift_integral(t, end) + (
            state * B(self.speeds, dt) + noise[..., n:]
        ).sum(axis=-1)
        return new, integral

    def transition(self, state, dt, rng, t0: float = 0.0):
        mean, cov = self.moments(state, dt, t0=t0)
        return mean + rng.standard_normal(mean.shape) @ covariance_root(cov).T

    def bond_price(self, t, maturity, state):
        tau = np.asarray(maturity) - t
        if t < 0 or np.any(tau < 0):
            raise ValueError("Invalid bond times")
        loading = B(self.speeds, tau[..., None])
        exponent = 0.5 * self.variance_between(t, maturity) - np.sum(
            loading * np.asarray(state), axis=-1
        )
        return np.exp(exponent - self.shift_integral(t, maturity))

    def _bond_call(self, expiry, maturity, strike):
        b = B(self.speeds, maturity - expiry)
        var = b @ self.factor_cov(0.0, expiry) @ b
        p = self.get_df(expiry)
        return p * black_price(self.get_df(maturity) / p, strike, np.sqrt(max(var, 0)))


@dataclass(frozen=True)
class HullWhite1F(GaussianModel):
    a: float = 0.1
    sigma: VolParam = 0.01
    curve: Curve | None = None

    def __post_init__(self):
        check_parameters(a=self.a, sigma=self.sigma)


@dataclass(frozen=True)
class G2PlusPlus(GaussianModel):
    a: float = 0.1
    b: float = 0.8
    sigma: VolParam = 0.01
    eta: VolParam = 0.008
    rho: float = -0.5
    curve: Curve | None = None

    def __post_init__(self):
        check_parameters(
            a=self.a, b=self.b, sigma=self.sigma, eta=self.eta, rho=self.rho
        )

    @property
    def speeds(self):
        return np.array([self.a, self.b])

    @property
    def vol_schedules(self) -> tuple[VolParam, ...]:
        return (self.sigma, self.eta)

    @property
    def factor_correlation(self) -> np.ndarray:
        return np.array([[1.0, self.rho], [self.rho, 1.0]], dtype=float)


@dataclass(frozen=True)
class Vasicek(GaussianModel, OrnsteinUhlenbeck):
    """State x = r - theta. The observable short rate follows an OU process."""

    a: float = 0.3
    theta: float = 0.04
    sigma: float = 0.01
    r0: float = 0.04
    shifted = False

    def __post_init__(self):
        super().__post_init__()
        check_parameters(r0=self.r0)

    @property
    def initial_state(self):
        return np.array([self.r0 - self.theta])

    def shift_integral(self, t, end):
        return self.theta * (np.asarray(end) - t)


@dataclass(frozen=True)
class CIR(SquareRoot, ShortRateModel):
    x0: float = 0.04

    def __post_init__(self):
        super().__post_init__()
        check_parameters(x0=self.x0)

    @property
    def initial_state(self):
        return self.x0

    def coefficients(self, tau):
        tau = np.asarray(tau)
        if self.sigma == 0:
            b = B(self.a, tau)
            return self.theta * (b - tau), b
        h = np.hypot(self.a, np.sqrt(2) * self.sigma)
        u = -np.expm1(-h * tau)
        # Rationalize a - h to retain the deterministic limit at small sigma.
        difference = -2 * self.sigma**2 / (self.a + h)
        v = difference * u / (2 * h)
        b = u / (h * (1 + v))
        log_a = (
            2
            * self.a
            * self.theta
            / self.sigma**2
            * (difference * tau / 2 - np.log1p(v))
        )
        return log_a, b

    def _base_df(self, t):
        log_a, b = self.coefficients(t)
        return np.exp(log_a - b * self.x0)

    def shift_integral(self, t, end):
        if not self.shifted:
            return 0.0
        return np.log(
            self.get_df(t) * self._base_df(end) / (self.get_df(end) * self._base_df(t))
        )

    def bond_price(self, t, maturity, state):
        tau = np.asarray(maturity) - t
        if t < 0 or np.any(tau < 0):
            raise ValueError("Invalid bond times")
        log_a, b = self.coefficients(tau)
        return np.exp(log_a - b * np.asarray(state) - self.shift_integral(t, maturity))

    def _bond_call(self, expiry, maturity, strike):
        p, q = self.get_df(expiry), self.get_df(maturity)
        if not self.sigma:
            return max(q - strike * p, 0)
        log_a, b = self.coefficients(maturity - expiry)
        boundary = (log_a - self.shift_integral(expiry, maturity) - np.log(strike)) / b
        if boundary <= 0:
            return 0.0
        h = np.hypot(self.a, np.sqrt(2) * self.sigma)
        phi = 2 * h / (self.sigma**2 * (-np.expm1(-h * expiry)))
        psi = -2 / (self.a + h)
        df = 4 * self.a * self.theta / self.sigma**2

        def prob(loading):
            rate = phi + psi + loading
            nc = 2 * phi**2 * self.x0 * np.exp(-h * expiry) / rate
            return ncx2.cdf(2 * rate * boundary, df, nc)

        return q * prob(b) - strike * p * prob(0)


@dataclass(frozen=True)
class CIRPlusPlus(CIR):
    curve: Curve | None = None
    shifted = True
