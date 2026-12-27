"""Transitions under constant parameters. Time is in years and rates in decimals."""

from dataclasses import dataclass
import numpy as np


def check_parameters(**parameters):
    for name, value in parameters.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if name in ("a", "b", "sigma", "eta", "x0") and value < 0:
            raise ValueError(f"{name} must be non-negative")
        if name == "rho" and abs(value) > 1:
            raise ValueError("rho must be between -1 and 1")


def B(a, t):
    """Integral of exp(-a s) from 0 to t, including the zero-speed limit."""
    a, t = np.broadcast_arrays(np.asarray(a, float), np.asarray(t, float))
    return np.divide(-np.expm1(-a * t), a, out=t.copy(), where=a != 0)


def factor_covariance(speeds, covariance, dt):
    speeds = np.asarray(speeds)
    return covariance * B(speeds[:, None] + speeds, dt)


def integral_covariance(a, b, t):
    """Integral of B(a,s) B(b,s) ds, evaluated by a series near zero."""
    a, b = sorted((float(a), float(b)))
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


def integral_variance(speeds, covariance, t):
    return sum(
        covariance[i, j] * integral_covariance(a, b, t)
        for i, a in enumerate(speeds)
        for j, b in enumerate(speeds)
    )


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
            if b:
                kernel = (B(a, dt) - B(a + b, dt)) / b
            elif a:
                kernel = (B(a, dt) - dt * np.exp(-a * dt)) / a
            else:
                kernel = dt**2 / 2
            xi[i, j] = covariance[i, j] * kernel
            ii[i, j] = covariance[i, j] * integral_covariance(a, b, dt)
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
    sigma: float = 0.1

    def __post_init__(self):
        check_parameters(mu=self.mu, sigma=self.sigma)

    def moments(self, x, dt):
        if np.any(np.asarray(x) <= 0) or np.any(np.asarray(dt) < 0):
            raise ValueError("Positive spot and non-negative time required")
        mean = np.asarray(x) * np.exp(self.mu * dt)
        return mean, mean**2 * np.expm1(self.sigma**2 * dt)

    def transition(self, x, dt, rng):
        mean, _ = self.moments(x, dt)
        return mean * np.exp(
            self.sigma * np.sqrt(dt) * rng.standard_normal(np.shape(mean))
            - self.sigma**2 * dt / 2
        )
