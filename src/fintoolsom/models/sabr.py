"""Bachelier (Normal), Shifted-Black and Shifted/Normal SABR models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

_SQRT_2PI = math.sqrt(2.0 * math.pi)


class RateVolType(StrEnum):
    NORMAL = "normal"
    SHIFTED_BLACK = "shifted_black"


def _norm_pdf(x: float | np.ndarray) -> float | np.ndarray:
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / _SQRT_2PI


# ── Bachelier (Normal) primitives ────────────────────────────────────────────


def bachelier_price(
    forward: float,
    strike: float,
    expiry: float,
    normal_vol: float,
    is_call: bool = True,
) -> float:
    """Undiscounted Bachelier (Normal) option price."""
    if expiry < 0 or normal_vol < 0:
        raise ValueError("Expiry and volatility must be non-negative")
    sign = 1.0 if is_call else -1.0
    intrinsic = max(sign * (forward - strike), 0.0)
    if expiry == 0 or normal_vol == 0:
        return float(intrinsic)
    std = normal_vol * math.sqrt(expiry)
    d = (forward - strike) / std
    return float(sign * (forward - strike) * ndtr(sign * d) + std * float(_norm_pdf(d)))


def bachelier_greeks(
    forward: float,
    strike: float,
    expiry: float,
    normal_vol: float,
    is_call: bool = True,
) -> tuple[float, float, float, float, float]:
    """Undiscounted (price, delta, gamma, vega, theta) under Bachelier."""
    if expiry < 0 or normal_vol < 0:
        raise ValueError("Expiry and volatility must be non-negative")
    sign = 1.0 if is_call else -1.0
    if expiry == 0 or normal_vol == 0:
        diff = sign * (forward - strike)
        price = max(diff, 0.0)
        delta = sign if diff > 0 else 0.0
        return float(price), float(delta), 0.0, 0.0, 0.0
    sqrt_t = math.sqrt(expiry)
    std = normal_vol * sqrt_t
    d = (forward - strike) / std
    pdf = float(_norm_pdf(d))
    cdf = float(ndtr(sign * d))
    price = sign * (forward - strike) * cdf + std * pdf
    delta = sign * cdf
    gamma = pdf / std
    vega = sqrt_t * pdf
    theta = -0.5 * normal_vol * pdf / sqrt_t
    return float(price), float(delta), float(gamma), float(vega), float(theta)


def bachelier_implied_vol(
    price: float,
    forward: float,
    strike: float,
    expiry: float,
    is_call: bool = True,
) -> float:
    """Invert undiscounted Bachelier option price for normal volatility."""
    if expiry <= 0:
        raise ValueError("Positive expiry required to imply volatility")
    sign = 1.0 if is_call else -1.0
    intrinsic = max(sign * (forward - strike), 0.0)
    if price < intrinsic - 1e-12:
        raise ValueError("Option price below intrinsic value")
    if price <= intrinsic + 1e-14:
        return 0.0

    def err(vol: float) -> float:
        return bachelier_price(forward, strike, expiry, vol, is_call) - price

    hi = max(0.01, (price - intrinsic) / math.sqrt(expiry) * 4.0)
    while err(hi) < 0:
        hi *= 2.0
        if hi > 100.0:
            raise ValueError("Failed to bracket Bachelier implied volatility")
    return float(brentq(err, 1e-12, hi, xtol=1e-12, rtol=1e-12))


# ── Shifted Black-76 primitives ──────────────────────────────────────────────


def shifted_black_price(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    is_call: bool = True,
    shift: float = 0.0,
) -> float:
    """Undiscounted Shifted Black-76 option price."""
    if expiry < 0 or vol < 0:
        raise ValueError("Expiry and volatility must be non-negative")
    f_s, k_s = forward + shift, strike + shift
    if f_s <= 0 or k_s <= 0:
        raise ValueError("Shifted forward and strike must be strictly positive")
    sign = 1.0 if is_call else -1.0
    if expiry == 0 or vol == 0:
        return float(max(sign * (f_s - k_s), 0.0))
    std = vol * math.sqrt(expiry)
    d1 = math.log(f_s / k_s) / std + 0.5 * std
    d2 = d1 - std
    return float(sign * (f_s * ndtr(sign * d1) - k_s * ndtr(sign * d2)))


def shifted_black_greeks(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    is_call: bool = True,
    shift: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Undiscounted (price, delta, gamma, vega, theta) under Shifted Black-76."""
    if expiry < 0 or vol < 0:
        raise ValueError("Expiry and volatility must be non-negative")
    f_s, k_s = forward + shift, strike + shift
    if f_s <= 0 or k_s <= 0:
        raise ValueError("Shifted forward and strike must be strictly positive")
    sign = 1.0 if is_call else -1.0
    if expiry == 0 or vol == 0:
        diff = sign * (f_s - k_s)
        return float(max(diff, 0.0)), float(sign if diff > 0 else 0.0), 0.0, 0.0, 0.0
    sqrt_t = math.sqrt(expiry)
    std = vol * sqrt_t
    d1 = math.log(f_s / k_s) / std + 0.5 * std
    d2 = d1 - std
    pdf1 = float(_norm_pdf(d1))
    cdf1 = float(ndtr(sign * d1))
    cdf2 = float(ndtr(sign * d2))
    price = sign * (f_s * cdf1 - k_s * cdf2)
    delta = sign * cdf1
    gamma = pdf1 / (f_s * std)
    vega = f_s * sqrt_t * pdf1
    theta = -0.5 * f_s * vol * pdf1 / sqrt_t
    return float(price), float(delta), float(gamma), float(vega), float(theta)


def shifted_black_implied_vol(
    price: float,
    forward: float,
    strike: float,
    expiry: float,
    is_call: bool = True,
    shift: float = 0.0,
) -> float:
    """Invert undiscounted Shifted Black-76 price for log-normal volatility."""
    if expiry <= 0:
        raise ValueError("Positive expiry required to imply volatility")
    f_s, k_s = forward + shift, strike + shift
    if f_s <= 0 or k_s <= 0:
        raise ValueError("Shifted forward and strike must be strictly positive")
    sign = 1.0 if is_call else -1.0
    intrinsic = max(sign * (f_s - k_s), 0.0)
    if price < intrinsic - 1e-12:
        raise ValueError("Option price below intrinsic value")
    if price <= intrinsic + 1e-14:
        return 0.0
    upper_bound = f_s if is_call else k_s
    if price >= upper_bound - 1e-14:
        raise ValueError("Option price exceeds no-arbitrage upper bound")

    def err(v: float) -> float:
        return shifted_black_price(forward, strike, expiry, v, is_call, shift) - price

    hi = 0.5
    while err(hi) < 0:
        hi *= 2.0
        if hi > 50.0:
            raise ValueError("Failed to bracket Shifted Black implied volatility")
    return float(brentq(err, 1e-10, hi, xtol=1e-12, rtol=1e-12))


# ── Shifted / Normal SABR model ──────────────────────────────────────────────


def _x_of_z(z: float, rho: float) -> float:
    if abs(z) < 1e-7:
        return 1.0
    rad = math.sqrt(max(1.0 - 2.0 * rho * z + z * z, 1e-16))
    arg = (rad + z - rho) / (1.0 - rho)
    if arg <= 0:
        return 1.0
    return z / math.log(arg)


def _x_of_z_vec(z: np.ndarray, rho: float) -> np.ndarray:
    rad = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z * z, 1e-16))
    arg = (rad + z - rho) / (1.0 - rho)
    valid = (np.abs(z) >= 1e-7) & (arg > 0.0)
    out = np.ones_like(z, dtype=float)
    out[valid] = z[valid] / np.log(arg[valid])
    return out


@dataclass(frozen=True)
class SABRGreeks:
    price: float
    implied_vol: float
    vol_type: RateVolType
    delta: float
    black_delta: float
    backbone_delta: float
    gamma: float
    vega: float
    vanna: float
    volga: float


@dataclass(frozen=True)
class SABRModel:
    """Shifted / Normal SABR smile model (Hagan 2002 + Obloj 2008).

    dF = sigma * (F + shift)^beta dW_F
    dsigma = nu * sigma dW_sigma,  <dW_F, dW_sigma> = rho dt
    """

    alpha: float
    beta: float = 0.5
    rho: float = 0.0
    nu: float = 0.3
    shift: float = 0.0

    def __post_init__(self):
        if not np.isfinite(
            [self.alpha, self.beta, self.rho, self.nu, self.shift]
        ).all():
            raise ValueError("SABR parameters must be finite")
        if self.alpha <= 0:
            raise ValueError("SABR alpha must be strictly positive")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("SABR beta must lie in [0, 1]")
        if not -0.9999 <= self.rho <= 0.9999:
            raise ValueError("SABR rho must lie in (-1, 1)")
        if self.nu < 0:
            raise ValueError("SABR nu must be non-negative")

    def _raw_black_vol(self, forward: float, strike: float, expiry: float) -> float:
        f = forward + self.shift
        k = strike + self.shift
        if f <= 0 or k <= 0:
            raise ValueError("Shifted forward and strike must be strictly positive")
        if expiry < 0:
            raise ValueError("Expiry must be non-negative")
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu
        one_minus_b = 1.0 - b
        fk = f * k
        fk_pow = fk ** (0.5 * one_minus_b)

        if abs(f - k) < 1e-12 * max(1.0, abs(f)):
            f_pow = f**one_minus_b
            term1 = (one_minus_b**2 / 24.0) * (a**2) / (f_pow**2)
            term2 = 0.25 * r * b * v * a / f_pow
            term3 = ((2.0 - 3.0 * r * r) / 24.0) * v * v
            return float(
                max((a / f_pow) * (1.0 + (term1 + term2 + term3) * expiry), 1e-10)
            )

        log_fk = math.log(f / k)
        # Obloj (2008) z-factor matches Hagan at ATM and improves wing stability.
        if abs(one_minus_b) < 1e-10:
            z = (v / a) * log_fk
        else:
            z = (v / a) * (f**one_minus_b - k**one_minus_b) / one_minus_b
        z_over_x = _x_of_z(z, r)
        denom_log = (
            1.0
            + (one_minus_b**2 / 24.0) * (log_fk**2)
            + (one_minus_b**4 / 1920.0) * (log_fk**4)
        )
        prefix = a / (fk_pow * denom_log)
        corr1 = (one_minus_b**2 / 24.0) * (a**2) / (fk**one_minus_b)
        corr2 = 0.25 * r * b * v * a / fk_pow
        corr3 = ((2.0 - 3.0 * r * r) / 24.0) * v * v
        return float(
            max(prefix * z_over_x * (1.0 + (corr1 + corr2 + corr3) * expiry), 1e-10)
        )

    def _raw_normal_vol(self, forward: float, strike: float, expiry: float) -> float:
        if expiry < 0:
            raise ValueError("Expiry must be non-negative")
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu
        f = forward + self.shift
        k = strike + self.shift

        # Exact Normal SABR (beta == 0): allows negative forwards & strikes natively.
        if b == 0.0:
            if abs(f - k) < 1e-12 * max(1.0, abs(f)):
                corr = ((2.0 - 3.0 * r * r) / 24.0) * v * v
                return float(max(a * (1.0 + corr * expiry), 1e-10))
            zeta = (v / a) * (f - k)
            z_over_x = _x_of_z(zeta, r)
            corr = ((2.0 - 3.0 * r * r) / 24.0) * v * v
            return float(max(a * z_over_x * (1.0 + corr * expiry), 1e-10))

        if f <= 0 or k <= 0:
            raise ValueError(
                "Shifted forward and strike must be strictly positive for beta > 0"
            )
        one_minus_b = 1.0 - b
        if abs(f - k) < 1e-12 * max(1.0, abs(f)):
            f_b = f**b
            corr1 = (-b * (2.0 - b) / 24.0) * (a**2) / (f ** (2.0 * one_minus_b))
            corr2 = 0.25 * r * b * v * a / (f**one_minus_b)
            corr3 = ((2.0 - 3.0 * r * r) / 24.0) * v * v
            return float(max(a * f_b * (1.0 + (corr1 + corr2 + corr3) * expiry), 1e-10))

        # Hagan / Obloj direct Normal SABR approximation for 0 < beta <= 1.
        f_mid = 0.5 * (f + k)
        if abs(one_minus_b) < 1e-10:
            zeta = (v / a) * math.log(f / k)
            base_vol = a * (f - k) / math.log(f / k)
        else:
            zeta = (v / a) * (f**one_minus_b - k**one_minus_b) / one_minus_b
            base_vol = a * one_minus_b * (f - k) / (f**one_minus_b - k**one_minus_b)
        z_over_x = _x_of_z(zeta, r)
        corr1 = (-b * (2.0 - b) / 24.0) * (a**2) / (f_mid ** (2.0 * one_minus_b))
        corr2 = 0.25 * r * b * v * a / (f_mid**one_minus_b)
        corr3 = ((2.0 - 3.0 * r * r) / 24.0) * v * v
        return float(
            max(base_vol * z_over_x * (1.0 + (corr1 + corr2 + corr3) * expiry), 1e-10)
        )

    def _safe_strike(
        self, forward: float, strike: float, expiry: float, vol_type: RateVolType
    ) -> float:
        """Clamp deep-wing strikes smoothly to avoid negative Hagan implied density."""
        if expiry <= 0:
            return strike
        atm_n = self._raw_normal_vol(forward, forward, expiry)
        max_dev = 6.0 * atm_n * math.sqrt(max(expiry, 1e-4))
        lo = forward - max_dev
        if vol_type == RateVolType.SHIFTED_BLACK or self.beta > 0.0:
            lo = max(lo, -self.shift + 1e-5)
        hi = forward + max_dev
        return float(np.clip(strike, lo, hi))

    def normal_vol(
        self,
        forward: float,
        strike: float | np.ndarray,
        expiry: float,
        *,
        safe_wings: bool = True,
    ) -> float | np.ndarray:
        """Bachelier (Normal) implied volatility at `strike`."""
        arr = np.asarray(strike, float)
        if arr.ndim == 0:
            k = (
                self._safe_strike(forward, float(arr), expiry, RateVolType.NORMAL)
                if safe_wings
                else float(arr)
            )
            return self._raw_normal_vol(forward, k, expiry)
        if expiry < 0:
            raise ValueError("Expiry must be non-negative")
        ks = arr
        if safe_wings and expiry > 0:
            atm_n = self._raw_normal_vol(forward, forward, expiry)
            max_dev = 6.0 * atm_n * math.sqrt(max(expiry, 1e-4))
            lo = forward - max_dev
            if self.beta > 0.0:
                lo = max(lo, -self.shift + 1e-5)
            ks = np.clip(ks, lo, forward + max_dev)
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu
        f = forward + self.shift
        k = ks + self.shift
        corr3 = ((2.0 - 3.0 * r * r) / 24.0) * v * v
        if b == 0.0:
            zeta = (v / a) * (f - k)
            z_over_x = _x_of_z_vec(zeta, r)
            return np.maximum(a * z_over_x * (1.0 + corr3 * expiry), 1e-10)
        if f <= 0 or np.any(k <= 0):
            raise ValueError(
                "Shifted forward and strike must be strictly positive for beta > 0"
            )
        one_minus_b = 1.0 - b
        atm_mask = np.abs(f - k) < 1e-12 * max(1.0, abs(f))
        f_mid = 0.5 * (f + k)
        if abs(one_minus_b) < 1e-10:
            log_fk = np.log(f / np.where(atm_mask, f, k))
            zeta = (v / a) * log_fk
            base_vol = np.where(
                atm_mask, a * f, a * (f - k) / np.where(atm_mask, 1.0, log_fk)
            )
        else:
            diff_pow = f**one_minus_b - k**one_minus_b
            zeta = (v / a) * diff_pow / one_minus_b
            base_vol = np.where(
                atm_mask,
                a * (f**b),
                a * one_minus_b * (f - k) / np.where(atm_mask, 1.0, diff_pow),
            )
        z_over_x = _x_of_z_vec(zeta, r)
        corr1 = (-b * (2.0 - b) / 24.0) * (a**2) / (f_mid ** (2.0 * one_minus_b))
        corr2 = 0.25 * r * b * v * a / (f_mid**one_minus_b)
        return np.maximum(
            base_vol * z_over_x * (1.0 + (corr1 + corr2 + corr3) * expiry), 1e-10
        )

    def black_vol(
        self,
        forward: float,
        strike: float | np.ndarray,
        expiry: float,
        *,
        safe_wings: bool = True,
    ) -> float | np.ndarray:
        """Shifted Black-76 implied volatility at `strike`."""
        arr = np.asarray(strike, float)
        if arr.ndim == 0:
            k = (
                self._safe_strike(
                    forward, float(arr), expiry, RateVolType.SHIFTED_BLACK
                )
                if safe_wings
                else float(arr)
            )
            return self._raw_black_vol(forward, k, expiry)
        if expiry < 0:
            raise ValueError("Expiry must be non-negative")
        ks = arr
        if safe_wings and expiry > 0:
            atm_n = self._raw_normal_vol(forward, forward, expiry)
            max_dev = 6.0 * atm_n * math.sqrt(max(expiry, 1e-4))
            lo = max(forward - max_dev, -self.shift + 1e-5)
            ks = np.clip(ks, lo, forward + max_dev)
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu
        f = forward + self.shift
        k = ks + self.shift
        if f <= 0 or np.any(k <= 0):
            raise ValueError("Shifted forward and strike must be strictly positive")
        one_minus_b = 1.0 - b
        fk = f * k
        fk_pow = fk ** (0.5 * one_minus_b)
        log_fk = np.log(f / k)
        if abs(one_minus_b) < 1e-10:
            z = (v / a) * log_fk
        else:
            z = (v / a) * (f**one_minus_b - k**one_minus_b) / one_minus_b
        z_over_x = _x_of_z_vec(z, r)
        denom_log = (
            1.0
            + (one_minus_b**2 / 24.0) * (log_fk**2)
            + (one_minus_b**4 / 1920.0) * (log_fk**4)
        )
        prefix = a / (fk_pow * denom_log)
        corr1 = (one_minus_b**2 / 24.0) * (a**2) / (fk**one_minus_b)
        corr2 = 0.25 * r * b * v * a / fk_pow
        corr3 = ((2.0 - 3.0 * r * r) / 24.0) * v * v
        return np.maximum(
            prefix * z_over_x * (1.0 + (corr1 + corr2 + corr3) * expiry), 1e-10
        )

    def implied_vol(
        self,
        forward: float,
        strike: float | np.ndarray,
        expiry: float,
        vol_type: RateVolType | str = RateVolType.NORMAL,
    ) -> float | np.ndarray:
        vt = RateVolType(vol_type)
        if vt == RateVolType.NORMAL:
            return self.normal_vol(forward, strike, expiry)
        return self.black_vol(forward, strike, expiry)

    def price(
        self,
        forward: float,
        strike: float,
        expiry: float,
        is_call: bool = True,
        vol_type: RateVolType | str = RateVolType.NORMAL,
    ) -> float:
        vt = RateVolType(vol_type)
        vol = float(self.implied_vol(forward, strike, expiry, vt))
        if vt == RateVolType.NORMAL:
            return bachelier_price(forward, strike, expiry, vol, is_call)
        return shifted_black_price(forward, strike, expiry, vol, is_call, self.shift)

    def is_arbitrage_free(
        self,
        forward: float,
        strikes: np.ndarray | list[float],
        expiry: float,
        vol_type: RateVolType | str = RateVolType.NORMAL,
    ) -> bool:
        """Check non-negative call butterfly density across sorted `strikes`."""
        ks = np.sort(np.asarray(strikes, float))
        if ks.size < 3:
            return True
        prices = np.array(
            [self.price(forward, float(k), expiry, True, vol_type) for k in ks]
        )
        slopes = np.diff(prices) / np.diff(ks)
        return bool(np.all(np.diff(slopes) >= -1e-10))

    def greeks(
        self,
        forward: float,
        strike: float,
        expiry: float,
        is_call: bool = True,
        vol_type: RateVolType | str = RateVolType.NORMAL,
    ) -> SABRGreeks:
        """Undiscounted SABR price and market-consistent Greeks (including backbone delta)."""
        vt = RateVolType(vol_type)
        vol = float(self.implied_vol(forward, strike, expiry, vt))
        if vt == RateVolType.NORMAL:
            px, b_delta, b_gamma, b_vega, _ = bachelier_greeks(
                forward, strike, expiry, vol, is_call
            )
        else:
            px, b_delta, b_gamma, b_vega, _ = shifted_black_greeks(
                forward, strike, expiry, vol, is_call, self.shift
            )
        eps_f = 1e-5
        vol_up = float(self.implied_vol(forward + eps_f, strike, expiry, vt))
        vol_dn = float(self.implied_vol(forward - eps_f, strike, expiry, vt))
        dsigma_df = (vol_up - vol_dn) / (2.0 * eps_f)
        backbone_delta = b_vega * dsigma_df
        sabr_delta = b_delta + backbone_delta

        # Gamma, vanna, volga by central finite differences on SABR price.
        px_fu = self.price(forward + eps_f, strike, expiry, is_call, vt)
        px_fd = self.price(forward - eps_f, strike, expiry, is_call, vt)
        sabr_gamma = (px_fu - 2.0 * px + px_fd) / (eps_f**2)

        eps_a = max(self.alpha * 1e-3, 1e-6)
        m_up = SABRModel(self.alpha + eps_a, self.beta, self.rho, self.nu, self.shift)
        m_dn = SABRModel(
            max(self.alpha - eps_a, 1e-8), self.beta, self.rho, self.nu, self.shift
        )
        da = m_up.alpha - m_dn.alpha
        px_au = m_up.price(forward, strike, expiry, is_call, vt)
        px_ad = m_dn.price(forward, strike, expiry, is_call, vt)
        # Vanna: d^2 V / (dF dalpha), Volga: d^2 V / dalpha^2
        d_au = (
            m_up.price(forward + eps_f, strike, expiry, is_call, vt)
            - m_up.price(forward - eps_f, strike, expiry, is_call, vt)
        ) / (2.0 * eps_f)
        d_ad = (
            m_dn.price(forward + eps_f, strike, expiry, is_call, vt)
            - m_dn.price(forward - eps_f, strike, expiry, is_call, vt)
        ) / (2.0 * eps_f)
        vanna = (d_au - d_ad) / da
        volga = (px_au - 2.0 * px + px_ad) / ((0.5 * da) ** 2)
        return SABRGreeks(
            price=px,
            implied_vol=vol,
            vol_type=vt,
            delta=float(sabr_delta),
            black_delta=float(b_delta),
            backbone_delta=float(backbone_delta),
            gamma=float(sabr_gamma),
            vega=float(b_vega),
            vanna=float(vanna),
            volga=float(volga),
        )

    @classmethod
    def alpha_from_atm(
        cls,
        forward: float,
        expiry: float,
        atm_vol: float,
        *,
        beta: float = 0.5,
        rho: float = 0.0,
        nu: float = 0.3,
        shift: float = 0.0,
        vol_type: RateVolType | str = RateVolType.NORMAL,
    ) -> float:
        """Solve SABR `alpha` exactly from an ATM implied volatility."""
        vt = RateVolType(vol_type)
        if atm_vol <= 0:
            raise ValueError("ATM volatility must be positive")
        f = forward + shift
        if beta > 0.0 and f <= 0:
            raise ValueError("Shifted forward must be positive for beta > 0")
        guess = (
            atm_vol
            if (vt == RateVolType.NORMAL and beta == 0.0)
            else (
                atm_vol / (f**beta)
                if vt == RateVolType.NORMAL
                else atm_vol * (f ** (1.0 - beta))
            )
        )
        guess = max(guess, 1e-6)

        def err(a: float) -> float:
            m = cls(a, beta, rho, nu, shift)
            return float(m.implied_vol(forward, forward, expiry, vt)) - atm_vol

        lo, hi = guess * 0.1, guess * 3.0
        while err(lo) > 0 and lo > 1e-9:
            lo *= 0.2
        while err(hi) < 0 and hi < 1e3:
            hi *= 2.0
        return float(brentq(err, lo, hi, xtol=1e-12, rtol=1e-12))

    @classmethod
    def calibrate(
        cls,
        forward: float,
        expiry: float,
        strikes: list[float] | np.ndarray,
        vols: list[float] | np.ndarray,
        *,
        beta: float = 0.5,
        shift: float = 0.0,
        vol_type: RateVolType | str = RateVolType.NORMAL,
        anchor_atm: bool = True,
        atm_vol: float | None = None,
        weights: list[float] | np.ndarray | None = None,
    ) -> "SABRModel":
        """Calibrate `(alpha, rho, nu)` for fixed `beta` and `shift` to a smile slice."""
        vt = RateVolType(vol_type)
        ks = np.asarray(strikes, float)
        vs = np.asarray(vols, float)
        if ks.size == 0 or ks.shape != vs.shape or np.any(vs <= 0):
            raise ValueError("Provide matching non-empty strikes and positive vols")
        w = np.ones_like(vs) if weights is None else np.asarray(weights, float)

        if atm_vol is None and anchor_atm:
            # Interpolate ATM vol linearly if forward lies inside the strike span,
            # otherwise anchor only when an exact ATM quote is provided.
            if ks.min() <= forward <= ks.max():
                order = np.argsort(ks)
                atm_vol = float(np.interp(forward, ks[order], vs[order]))
            else:
                anchor_atm = False

        if ks.size == 1:
            a0 = cls.alpha_from_atm(
                forward,
                expiry,
                float(vs[0]),
                beta=beta,
                rho=0.0,
                nu=0.0,
                shift=shift,
                vol_type=vt,
            )
            return cls(a0, beta, 0.0, 0.0, shift)

        if anchor_atm and atm_vol is not None:

            def build(p):
                rho, nu = float(p[0]), float(p[1])
                a = cls.alpha_from_atm(
                    forward,
                    expiry,
                    atm_vol,
                    beta=beta,
                    rho=rho,
                    nu=nu,
                    shift=shift,
                    vol_type=vt,
                )
                return cls(a, beta, rho, nu, shift)

            def res(p):
                m = build(p)
                return (np.asarray(m.implied_vol(forward, ks, expiry, vt)) - vs) * w

            fit = least_squares(
                res,
                x0=np.array([0.0, 0.3]),
                bounds=(np.array([-0.995, 1e-6]), np.array([0.995, 5.0])),
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
            return build(fit.x)

        f = forward + shift
        a_init = (
            float(np.median(vs))
            if (vt == RateVolType.NORMAL and beta == 0.0)
            else float(np.median(vs)) / max(f**beta, 1e-4)
            if vt == RateVolType.NORMAL
            else float(np.median(vs)) * max(f ** (1.0 - beta), 1e-4)
        )

        def build_full(p):
            return cls(float(p[0]), beta, float(p[1]), float(p[2]), shift)

        def res_full(p):
            m = build_full(p)
            return (np.asarray(m.implied_vol(forward, ks, expiry, vt)) - vs) * w

        fit = least_squares(
            res_full,
            x0=np.array([max(a_init, 1e-5), 0.0, 0.3]),
            bounds=(np.array([1e-8, -0.995, 1e-6]), np.array([10.0, 0.995, 5.0])),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        return build_full(fit.x)
