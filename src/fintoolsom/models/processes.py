"""Transitions under constant or piecewise-constant volatility.

Time is in years and rates in decimals.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PiecewiseVol:
    """Piecewise-constant volatility schedule ``sigma(t)``.

    ``times`` holds strictly increasing positive knot times ``(T_1, ..., T_m)``.
    ``values`` holds non-negative volatilities of length ``m`` (where ``values[k]``
    applies on ``[T_{k-1}, T_k)`` and ``values[-1]`` extrapolates flat for
    ``t >= T_m``) or length ``m + 1`` (where ``values[-1]`` is an explicit tail
    volatility on ``[T_m, +inf)``).
    """

    times: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        times = tuple(float(t) for t in self.times)
        values = tuple(float(v) for v in self.values)
        if not values:
            raise ValueError("PiecewiseVol requires at least one value.")
        if len(values) not in (len(times), len(times) + 1):
            raise ValueError(
                f"PiecewiseVol values length ({len(values)}) must equal len(times) "
                f"({len(times)}) or len(times) + 1."
            )
        if any(not np.isfinite(t) or t <= 0 for t in times):
            raise ValueError("PiecewiseVol times must be finite and strictly positive.")
        if any(t1 <= t0 for t0, t1 in zip(times, times[1:])):
            raise ValueError("PiecewiseVol times must be strictly increasing.")
        if any(not np.isfinite(v) or v < 0 for v in values):
            raise ValueError("PiecewiseVol values must be finite and non-negative.")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "values", values)

    def at(self, t: float) -> float:
        """Right-continuous volatility value at time ``t >= 0``."""
        t = float(t)
        for knot, val in zip(self.times, self.values):
            if t < knot:
                return val
        return self.values[-1]

    def integrated_variance(self, t0: float, t1: float) -> float:
        """Exact integral of ``sigma(u)^2 du`` over ``[t0, t1]``."""
        if t1 < t0:
            raise ValueError("Negative time interval")
        if t1 == t0:
            return 0.0
        total = 0.0
        for u0, u1, vals in vol_segments((self,), t0, t1):
            total += (vals[0] ** 2) * (u1 - u0)
        return float(total)

    def rms(self, t: float) -> float:
        """Root-mean-square volatility on ``[0, t]``."""
        if t <= 0:
            return self.at(0.0)
        return float(np.sqrt(self.integrated_variance(0.0, t) / t))

    def __float__(self) -> float:
        return float(self.values[0])


VolParam = float | PiecewiseVol


def is_piecewise_vol(vol: VolParam) -> bool:
    return isinstance(vol, PiecewiseVol)


def vol_value(vol: VolParam, t: float) -> float:
    return vol.at(t) if isinstance(vol, PiecewiseVol) else float(vol)


def vol_segments(
    vols: Sequence[VolParam], t0: float, t1: float
) -> list[tuple[float, float, np.ndarray]]:
    """Split ``[t0, t1]`` at all interior volatility knots.

    Returns ``[(u0, u1, sigma_vec), ...]`` where ``sigma_vec[i]`` is constant
    on ``[u0, u1)``.
    """
    t0, t1 = float(t0), float(t1)
    if t1 < t0:
        raise ValueError("Negative time interval")
    if t1 == t0:
        return []
    knots = sorted(
        {k for v in vols if isinstance(v, PiecewiseVol) for k in v.times if t0 < k < t1}
    )
    points = [t0, *knots, t1]
    out: list[tuple[float, float, np.ndarray]] = []
    for u0, u1 in zip(points[:-1], points[1:]):
        mid = 0.5 * (u0 + u1)
        sig = np.array([vol_value(v, mid) for v in vols], dtype=float)
        out.append((u0, u1, sig))
    return out


def check_parameters(**parameters):
    for name, value in parameters.items():
        if isinstance(value, PiecewiseVol):
            if name not in ("sigma", "eta"):
                raise ValueError(f"{name} does not support PiecewiseVol")
            continue
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if name in ("a", "b", "sigma", "eta", "x0") and value < 0:
            raise ValueError(f"{name} must be non-negative")
        if name == "rho" and abs(value) > 1:
            raise ValueError("rho must be between -1 and 1")


def B(a, t):
    """Integral of exp(-a s) from 0 to t, including the zero-speed limit."""
    if isinstance(a, (int, float, np.floating)) and isinstance(
        t, (int, float, np.floating)
    ):
        af, tf = float(a), float(t)
        return tf if af == 0.0 else -math.expm1(-af * tf) / af
    a, t = np.broadcast_arrays(np.asarray(a, float), np.asarray(t, float))
    return np.divide(-np.expm1(-a * t), a, out=t.copy(), where=a != 0)


def _B_integral(a: float, t: float) -> float:
    """Integral of B(a, s) ds from 0 to t, cancellation-safe near zero."""
    a, t = float(a), float(t)
    if a == 0.0:
        return 0.5 * t * t
    if abs(a * t) < 1e-3:
        return t * t * (0.5 - a * t / 6.0 + (a * t) ** 2 / 24.0)
    return (t - (-math.expm1(-a * t) / a)) / a


def _B_integral_vec(a: float, t: np.ndarray) -> np.ndarray:
    """Vectorized integral of B(a, s) ds from 0 to t."""
    a = float(a)
    t = np.asarray(t, float)
    if a == 0.0:
        return 0.5 * t * t
    series = t * t * (0.5 - a * t / 6.0 + (a * t) ** 2 / 24.0)
    exact = (t + np.expm1(-a * t) / a) / a
    return np.where(np.abs(a * t) < 1e-3, series, exact)


def _xi_kernel(a: float, b: float, dt: float) -> float:
    """Integral of exp(-a s) B(b, s) ds from 0 to dt."""
    a, b, dt = float(a), float(b), float(dt)
    if b != 0.0:
        if abs((a + b) * dt) < 1e-3:
            return (
                dt
                * dt
                * (
                    0.5
                    - (2.0 * a + b) * dt / 6.0
                    + (3.0 * a * a + 3.0 * a * b + b * b) * dt * dt / 24.0
                )
            )
        return float((B(a, dt) - B(a + b, dt)) / b)
    if a != 0.0:
        if abs(a * dt) < 1e-3:
            return dt * dt * (0.5 - a * dt / 3.0 + (a * dt) ** 2 / 8.0)
        return float((B(a, dt) - dt * np.exp(-a * dt)) / a)
    return 0.5 * dt * dt


def factor_covariance(speeds, covariance, dt):
    speeds = np.asarray(speeds)
    return covariance * B(speeds[:, None] + speeds, dt)


def factor_covariance_interval(
    speeds,
    vols: Sequence[VolParam],
    correlation,
    t0: float,
    t1: float,
) -> np.ndarray:
    """Exact covariance of OU innovations over ``[t0, t1]`` with piecewise ``vols``."""
    speeds = np.asarray(speeds, float)
    corr = np.asarray(correlation, float)
    n = len(speeds)
    if n == 0 or t1 == t0:
        return np.zeros((n, n), dtype=float)
    segs = vol_segments(vols, t0, t1)
    if len(segs) == 1:
        _, _, sig = segs[0]
        return factor_covariance(speeds, corr * np.outer(sig, sig), t1 - t0)
    s_sum = speeds[:, None] + speeds[None, :]
    out = np.zeros((n, n), dtype=float)
    for u0, u1, sig in segs:
        dt = u1 - u0
        rem = t1 - u1
        cov = corr * np.outer(sig, sig)
        out += cov * np.exp(-s_sum * rem) * B(s_sum, dt)
    return out


def integral_covariance(a, b, t):
    """Integral of B(a,s) B(b,s) ds, evaluated by a series near zero."""
    a, b = sorted((float(a), float(b)))
    if isinstance(t, (int, float, np.floating)):
        tf = float(t)
        if b == 0.0:
            return tf**3 / 3.0
        if b * tf < 1e-3:
            return tf**3 * (
                1.0 / 3.0
                - (a + b) * tf / 8.0
                + ((a * a + b * b) / 30.0 + a * b / 20.0) * tf * tf
            )
        if a == 0.0:
            bb = -math.expm1(-b * tf) / b
            return tf * tf / (2.0 * b) - (bb - tf * math.exp(-b * tf)) / (b * b)
        ba = -math.expm1(-a * tf) / a
        bb = -math.expm1(-b * tf) / b
        bab = -math.expm1(-(a + b) * tf) / (a + b)
        return (tf - ba - bb + bab) / (a * b)
    t = np.asarray(t, float)
    if b == 0:
        return t**3 / 3
    if a == 0:
        result = t**2 / (2 * b) - (B(b, t) - t * np.exp(-b * t)) / b**2
    else:
        result = (t - B(a, t) - B(b, t) + B(a + b, t)) / (a * b)
    # Common cancellation at short tenors (in particular daily calibration grids).
    series = t**3 * (
        1 / 3 - (a + b) * t / 8 + ((a * a + b * b) / 30 + a * b / 20) * t**2
    )
    return np.where(b * t < 1e-3, series, result)


def integral_covariance_interval(
    a: float,
    b: float,
    vol_a: VolParam,
    vol_b: VolParam,
    t0: float,
    t1: float,
) -> float:
    """Exact integral of ``sigma_a(u) sigma_b(u) B(a, t1-u) B(b, t1-u) du`` on ``[t0, t1]``."""
    a, b = float(a), float(b)
    segs = vol_segments((vol_a, vol_b), t0, t1)
    if not segs:
        return 0.0
    if len(segs) == 1:
        _, _, sig = segs[0]
        return float(sig[0] * sig[1] * integral_covariance(a, b, t1 - t0))
    total = 0.0
    for u0, u1, sig in segs:
        dt = u1 - u0
        sk = t1 - u1
        ba_s = float(B(a, sk))
        bb_s = float(B(b, sk))
        ea_s = float(np.exp(-a * sk))
        eb_s = float(np.exp(-b * sk))
        part = (
            ba_s * bb_s * dt
            + ba_s * eb_s * _B_integral(b, dt)
            + bb_s * ea_s * _B_integral(a, dt)
            + ea_s * eb_s * float(integral_covariance(a, b, dt))
        )
        total += sig[0] * sig[1] * part
    return float(total)


def integral_variance(speeds, covariance, t):
    n = len(speeds)
    if n == 0:
        return (
            0.0
            if isinstance(t, (int, float, np.floating))
            else np.zeros_like(np.asarray(t, float))
        )
    if n == 1:
        a0 = float(speeds[0])
        return covariance[0, 0] * integral_covariance(a0, a0, t)
    total = 0.0
    for i in range(n):
        ai = float(speeds[i])
        total = total + covariance[i, i] * integral_covariance(ai, ai, t)
        for j in range(i + 1, n):
            aj = float(speeds[j])
            c = covariance[i, j]
            if c != 0.0:
                total = total + (2.0 * c) * integral_covariance(ai, aj, t)
    return total


def integral_variance_interval(
    speeds,
    vols: Sequence[VolParam],
    correlation,
    t0: float,
    t1: float,
) -> float:
    """Exact variance of ``sum_i int_{t0}^{t1} x_i(u) du`` conditional on ``F_{t0}``."""
    speeds = np.asarray(speeds, float)
    corr = np.asarray(correlation, float)
    n = len(speeds)
    if n == 0 or t1 == t0:
        return 0.0
    segs = vol_segments(vols, t0, t1)
    if len(segs) == 1:
        _, _, sig = segs[0]
        return float(integral_variance(speeds, corr * np.outer(sig, sig), t1 - t0))
    total = 0.0
    for u0, u1, sig in segs:
        dt = u1 - u0
        sk = t1 - u1
        cov = corr * np.outer(sig, sig)
        b_s = [B(float(a), sk) for a in speeds]
        e_s = [math.exp(-float(a) * sk) for a in speeds]
        j1 = [_B_integral(float(a), dt) for a in speeds]
        for i in range(n):
            ai = float(speeds[i])
            for j in range(i, n):
                aj = float(speeds[j])
                part = (
                    b_s[i] * b_s[j] * dt
                    + b_s[i] * e_s[j] * j1[j]
                    + b_s[j] * e_s[i] * j1[i]
                    + e_s[i] * e_s[j] * integral_covariance(ai, aj, dt)
                )
                w = cov[i, j] if i == j else 2.0 * cov[i, j]
                total += w * part
    return float(total)


def integral_variance_interval_vec(
    speeds,
    vols: Sequence[VolParam],
    correlation,
    t0: float,
    t1: np.ndarray,
) -> np.ndarray:
    """Vectorized exact variance of ``sum_i int_{t0}^{T} x_i(u) du`` for array ``T``."""
    speeds = np.asarray(speeds, float)
    corr = np.asarray(correlation, float)
    t1_arr = np.asarray(t1, float)
    out = np.zeros_like(t1_arr, dtype=float)
    n = len(speeds)
    if n == 0 or t1_arr.size == 0:
        return out
    t0 = float(t0)
    t_max = float(np.max(t1_arr))
    if t_max <= t0:
        return out
    segs = vol_segments(vols, t0, t_max)
    if len(segs) == 1:
        _, _, sig = segs[0]
        return np.asarray(
            integral_variance(
                speeds, corr * np.outer(sig, sig), np.maximum(t1_arr - t0, 0.0)
            ),
            dtype=float,
        )
    for u0, u1, sig in segs:
        du = np.clip(t1_arr - u0, 0.0, u1 - u0)
        if not np.any(du > 0.0):
            continue
        sk = np.maximum(t1_arr - u1, 0.0)
        cov = corr * np.outer(sig, sig)
        b_s = [B(float(a), sk) for a in speeds]
        e_s = [np.exp(-float(a) * sk) for a in speeds]
        j1 = [_B_integral_vec(float(a), du) for a in speeds]
        for i in range(n):
            ai = float(speeds[i])
            for j in range(i, n):
                aj = float(speeds[j])
                part = (
                    b_s[i] * b_s[j] * du
                    + b_s[i] * e_s[j] * j1[j]
                    + b_s[j] * e_s[i] * j1[i]
                    + e_s[i] * e_s[j] * integral_covariance(ai, aj, du)
                )
                w = cov[i, j] if i == j else 2.0 * cov[i, j]
                out += w * part
    return out


def joint_covariance(speeds, covariance, dt):
    """Exact joint covariance of OU innovations and their integrals.

    A zero speed and unit volatility gives the Brownian increments used by FX.
    """
    speeds = np.asarray(speeds, float)
    xx = factor_covariance(speeds, covariance, dt)
    xi = np.empty_like(xx)
    ii = np.empty_like(xx)
    for i, a in enumerate(speeds):
        for j, b in enumerate(speeds):
            xi[i, j] = covariance[i, j] * _xi_kernel(a, b, dt)
            ii[i, j] = covariance[i, j] * integral_covariance(a, b, dt)
    return np.block([[xx, xi], [xi.T, ii]])


def joint_covariance_interval(
    speeds,
    vols: Sequence[VolParam],
    correlation,
    t0: float,
    t1: float,
) -> np.ndarray:
    """Exact joint covariance of OU innovations ``(xi, zeta)`` over ``[t0, t1]``.

    Unlike :func:`joint_covariance`, ``vols`` enters directly inside each
    sub-interval integral so piecewise-constant volatilities remain exact with
    zero discretization error.
    """
    speeds = np.asarray(speeds, float)
    corr = np.asarray(correlation, float)
    n = len(speeds)
    if n == 0 or t1 == t0:
        return np.zeros((2 * n, 2 * n), dtype=float)
    segs = vol_segments(vols, t0, t1)
    if len(segs) == 1:
        _, _, sig = segs[0]
        return joint_covariance(speeds, corr * np.outer(sig, sig), t1 - t0)
    xx = np.zeros((n, n), dtype=float)
    xi = np.zeros((n, n), dtype=float)
    ii = np.zeros((n, n), dtype=float)
    s_sum = speeds[:, None] + speeds[None, :]
    for u0, u1, sig in segs:
        dt = u1 - u0
        sk = t1 - u1
        cov = corr * np.outer(sig, sig)
        e_s = np.exp(-speeds * sk)
        b_s = B(speeds, sk)
        b_dt = B(speeds, dt)
        j1 = np.array([_B_integral(a, dt) for a in speeds], dtype=float)
        xx += cov * np.exp(-s_sum * sk) * B(s_sum, dt)
        for i, a in enumerate(speeds):
            for j, b in enumerate(speeds):
                xi[i, j] += (
                    cov[i, j]
                    * e_s[i]
                    * (b_s[j] * b_dt[i] + e_s[j] * _xi_kernel(a, b, dt))
                )
                ii[i, j] += cov[i, j] * (
                    b_s[i] * b_s[j] * dt
                    + b_s[i] * e_s[j] * j1[j]
                    + b_s[j] * e_s[i] * j1[i]
                    + e_s[i] * e_s[j] * float(integral_covariance(a, b, dt))
                )
    return np.block([[xx, xi], [xi.T, ii]])


def covariance_root(matrix):
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
        raise ValueError("Covariance must be finite and symmetric")
    values, vectors = np.linalg.eigh(matrix)
    if values.min() < -1e-11 * max(1, values.max()):
        raise ValueError("Covariance must be positive semidefinite")
    return vectors * np.sqrt(np.maximum(values, 0))


@dataclass(frozen=True)
class OrnsteinUhlenbeck:
    a: float = 0.1
    theta: float = 0.0
    sigma: float = 0.01

    def __post_init__(self):
        check_parameters(a=self.a, theta=self.theta, sigma=self.sigma)

    def moments(self, x, dt):
        if np.any(np.asarray(dt) < 0):
            raise ValueError("Negative time step")
        return self.theta + (np.asarray(x) - self.theta) * np.exp(
            -self.a * dt
        ), self.sigma**2 * B(2 * self.a, dt)

    def transition(self, x, dt, rng):
        mean, var = self.moments(x, dt)
        return rng.normal(mean, np.sqrt(var))


@dataclass(frozen=True)
class SquareRoot:
    a: float = 0.5
    theta: float = 0.04
    sigma: float = 0.1

    def __post_init__(self):
        check_parameters(a=self.a, theta=self.theta, sigma=self.sigma)
        if self.a <= 0 or self.theta <= 0:
            raise ValueError("Square-root speed and mean must be positive")

    def moments(self, x, dt):
        if np.any(np.asarray(x) < 0) or np.any(np.asarray(dt) < 0):
            raise ValueError("Non-negative state and time required")
        e = np.exp(-self.a * dt)
        return self.theta + (np.asarray(x) - self.theta) * e, self.sigma**2 * B(
            self.a, dt
        ) * (np.asarray(x) * e + self.theta * (1 - e) / 2)

    def transition_parameters(self, x, dt):
        scale = self.sigma**2 * B(self.a, dt) / 4
        return (
            scale,
            4 * self.a * self.theta / self.sigma**2,
            np.asarray(x) * np.exp(-self.a * dt) / scale,
        )

    def transition(self, x, dt, rng):
        mean, _ = self.moments(x, dt)
        if not self.sigma or dt == 0:
            return mean
        scale, df, nc = self.transition_parameters(x, dt)
        return scale * rng.noncentral_chisquare(df, nc)


@dataclass(frozen=True)
class GBM:
    mu: float = 0.0
    sigma: VolParam = 0.1

    def __post_init__(self):
        check_parameters(mu=self.mu, sigma=self.sigma)

    def integrated_variance(self, t0: float, t1: float) -> float:
        """Exact integrated variance ``int_{t0}^{t1} sigma(u)^2 du``."""
        if t1 < t0:
            raise ValueError("Negative time interval")
        if isinstance(self.sigma, PiecewiseVol):
            return self.sigma.integrated_variance(t0, t1)
        return float((self.sigma**2) * (t1 - t0))

    def moments(self, x, dt, t0: float = 0.0):
        if np.any(np.asarray(x) <= 0) or np.any(np.asarray(dt) < 0):
            raise ValueError("Positive spot and non-negative time required")
        mean = np.asarray(x) * np.exp(self.mu * dt)
        if isinstance(self.sigma, PiecewiseVol):
            dt_arr = np.asarray(dt, float)
            var = np.vectorize(
                lambda d: self.sigma.integrated_variance(t0, t0 + float(d))
            )(dt_arr)
            if dt_arr.ndim == 0:
                var = float(var)
        else:
            var = self.sigma**2 * dt
        return mean, mean**2 * np.expm1(var)

    def transition(self, x, dt, rng, t0: float = 0.0):
        mean, _ = self.moments(x, dt, t0=t0)
        var = self.integrated_variance(t0, t0 + float(dt))
        return mean * np.exp(
            np.sqrt(var) * rng.standard_normal(np.shape(mean)) - 0.5 * var
        )
