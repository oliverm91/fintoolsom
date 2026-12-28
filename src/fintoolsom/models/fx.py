"""FX dynamics. Vanilla prices use deterministic rates or independent Gaussian carry."""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson
from .processes import GBM, B
from .short_rate import black_price


@dataclass(frozen=True)
class MertonJumpDiffusion(GBM):
    """Independent compound Poisson lognormal jumps. mu is arithmetic P drift."""

    lam: float = 0.5
    mu_j: float = -0.04
    sigma_j: float = 0.08

    def __post_init__(self):
        super().__post_init__()
        if (
            min(self.lam, self.sigma_j) < 0
            or not np.isfinite([self.lam, self.mu_j, self.sigma_j]).all()
        ):
            raise ValueError("Invalid jump parameters")

    @property
    def compensator(self):
        return self.lam * np.expm1(self.mu_j + 0.5 * self.sigma_j**2)

    def jump_step(self, dt, rng, size):
        count = rng.poisson(self.lam * dt, size)
        return (
            count * self.mu_j
            + np.sqrt(count) * self.sigma_j * rng.standard_normal(size)
            - self.compensator * dt
        )

    def moments(self, x, dt, t0=0.0):
        mean, _ = super().moments(x, dt, t0)
        second = (
            np.exp(2 * self.mu_j + 2 * self.sigma_j**2)
            - 2 * np.exp(self.mu_j + self.sigma_j**2 / 2)
            + 1
        )
        return mean, mean**2 * np.expm1(
            self.integrated_variance(t0, t0 + dt) + dt * self.lam * second
        )

    def transition(self, x, dt, rng, t0=0.0):
        return super().transition(x, dt, rng, t0) * np.exp(
            self.jump_step(dt, rng, np.shape(x))
        )

    def option_price(
        self, expiry, forward, strike, df=1.0, is_call=True, *, diffusion_variance=None
    ):
        """Poisson mixture. Override diffusion variance for correlated Gaussian rates."""
        var = (
            self.integrated_variance(0, expiry)
            if diffusion_variance is None
            else diffusion_variance
        )
        if expiry < 0 or var < 0 or min(df, forward, strike) <= 0:
            raise ValueError("Invalid option inputs")
        if not self.lam * expiry:
            return df * black_price(forward, strike, np.sqrt(var), is_call)
        h = self.mu_j + 0.5 * self.sigma_j**2
        # Bound both cash and stock-weighted tails. The two Poisson laws
        # avoid products of tiny probabilities and huge conditional forwards.
        a = self.lam * expiry
        b = a * np.exp(h)
        n = np.arange(int(poisson.isf(1e-14, max(a, b))) + 1)
        std = np.sqrt(var + n * self.sigma_j**2)
        logfk = np.log(forward / strike) + n * h - (b - a)
        d2 = (
            np.divide(
                logfk, std, out=np.where(logfk >= 0, np.inf, -np.inf), where=std > 0
            )
            - std / 2
        )
        s = 1 if is_call else -1
        return float(
            df
            * s
            * (
                forward * (poisson.pmf(n, b) @ ndtr(s * (d2 + std)))
                - strike * (poisson.pmf(n, a) @ ndtr(s * d2))
            )
        )


@dataclass(frozen=True)
class HestonFX:
    """Square-root variance. mu is used only under the physical measure."""

    v0: float = 0.0225
    kappa: float = 2.0
    theta: float = 0.0225
    xi: float = 0.35
    rho: float = -0.5
    mu: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.v0, self.kappa, self.theta, self.xi, self.rho, self.mu]
            ).all()
            or min(self.kappa, self.theta) <= 0
            or min(self.v0, self.xi) < 0
            or abs(self.rho) >= 1
        ):
            raise ValueError("Invalid Heston parameters")

    @property
    def feller_margin(self):
        return 2 * self.kappa * self.theta - self.xi**2

    def characteristic_function(self, u, t):
        """CF of the log forward return for deterministic interest rates."""
        if t < 0:
            raise ValueError("Negative expiry")
        u = np.asarray(u, dtype=complex)
        q = u * u + 1j * u
        if self.xi < 1e-6:
            return np.exp(
                -0.5 * q * (self.theta * t + (self.v0 - self.theta) * B(self.kappa, t))
            )
        b = self.kappa - self.rho * self.xi * 1j * u
        d = np.sqrt(b * b + self.xi**2 * q)
        # Stable Riccati solution, rationalizing (b-d)/xi^2.
        f = -np.expm1(-d * t)
        den = 2 * d + (b - d) * f
        c = (
            self.kappa
            * self.theta
            * (-q * t / (b + d) - 2 * np.log1p((b - d) * f / (2 * d)) / self.xi**2)
        )
        return np.where(q == 0, 1.0, np.exp(c - self.v0 * q * f / den))

    def option_price(
        self, expiry, forward, strike, df=1.0, is_call=True, *, rate_variance=0.0
    ):
        """Lewis inversion with Black control variate and independent Gaussian rates."""
        if expiry < 0 or rate_variance < 0 or min(df, forward, strike) <= 0:
            raise ValueError("Invalid option inputs")
        var = (
            self.theta * expiry
            + (self.v0 - self.theta) * B(self.kappa, expiry)
            + rate_variance
        )
        vanilla = black_price(forward, strike, np.sqrt(var), is_call)
        if expiry == 0 or self.xi < 1e-6:
            return df * vanilla
        from .fourier import lewis_correction

        return df * (
            vanilla
            + lewis_correction(
                self.characteristic_function,
                expiry,
                forward,
                strike,
                var,
                rate_variance,
            )
        )

    def qe_step(self, v, dt, zs, zv):
        """Andersen QE-M. Inputs are standard normals with correlation rho.

        Return end variance and martingale-corrected log spot innovation.
        """
        if dt <= 0:
            raise ValueError("Expected a positive step")
        k, theta, xi, rho = self.kappa, self.theta, self.xi, self.rho
        decay = np.exp(-k * dt)
        b = float(B(k, dt))
        mean = theta * (1 - decay) + v * decay
        if xi < 1e-6:
            iv = theta * dt + (v - theta) * b
            return mean, np.sqrt(iv) * zs - iv / 2
        var = xi**2 * b * (v * decay + theta * (1 - decay) / 2)
        psi = var / mean**2
        quad = psi <= 1.5
        end = np.empty_like(mean)
        logmgf = np.empty_like(mean)
        k3 = (1 - rho**2) * dt / 2
        h = dt / 2 * (rho * k / xi - 0.5)
        k1, k2 = h - rho / xi, h + rho / xi
        A = k2 + k3 / 2
        r = 2 / psi[quad]
        b2 = r - 1 + np.sqrt(r * (r - 1))
        a = mean[quad] / (1 + b2)
        if np.any(2 * A * a >= 1):
            raise ValueError("QE moment diverges, decrease the step")
        end[quad] = a * (np.sqrt(b2) + zv[quad]) ** 2
        logmgf[quad] = -0.5 * np.log1p(-2 * A * a) + A * a * b2 / (1 - 2 * A * a)
        p = (psi[~quad] - 1) / (psi[~quad] + 1)
        beta = (1 - p) / mean[~quad]
        if np.any(beta <= A):
            raise ValueError("QE moment diverges, decrease the step")
        u = np.minimum(ndtr(zv[~quad]), 1 - 1e-16)
        end[~quad] = np.maximum(0, np.log((1 - p) / (1 - u)) / beta)
        logmgf[~quad] = np.log(p + (1 - p) * beta / (beta - A))
        independent = (zs - rho * zv) / np.sqrt(1 - rho * rho)
        k0 = -logmgf - (k1 + k3 / 2) * v
        return end, k0 + k1 * v + k2 * end + np.sqrt(k3 * (v + end)) * independent
