"""Calibration instruments use prices per unit notional and Act/365 times."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm

from ..models.processes import B, factor_covariance
from ..models.short_rate import CIR, black_price
from ..rates import DAY_BASE


@dataclass(frozen=True)
class BondOption:
    expiry: float
    maturity: float
    strike: float
    price: float
    is_call: bool = True
    weight: float = 1.0

    def value(self, model):
        return model.bond_option(self.expiry, self.maturity, self.strike, self.is_call)


@dataclass(frozen=True)
class FXOption:
    """European option with funding and cash spot already encoded in forward and df."""

    expiry: float
    strike: float
    forward: float
    df: float
    price: float
    is_call: bool = True
    weight: float = 1.0

    @classmethod
    def from_market(
        cls, market, pair, expiry, strike=None, *, is_call=True, weight=1.0
    ):
        """Same-day expiry and delivery, using the market smile and funding curves."""
        days = (expiry - market.t).days
        if days <= 0:
            raise ValueError("Option must expire after the market date")
        forward = market.get_future_fx_rate(expiry, pair).value
        strike = forward if strike is None else strike
        if strike <= 0:
            raise ValueError("Positive FX strike required")
        df = market.get_df(pair.quote_currency, expiry)
        vol = market.get_volatility_surface(pair).get_volatility(
            np.log(strike / forward), days
        )
        time = days / DAY_BASE
        price = df * black_price(forward, strike, float(vol) * np.sqrt(time), is_call)
        return cls(time, strike, forward, df, price, is_call, weight)

    def value(self, model):
        if self.df <= 0 or self.expiry < 0:
            raise ValueError("Invalid FX discount factor or expiry")
        return self.df * black_price(
            self.forward, self.strike, model.sigma * np.sqrt(self.expiry), self.is_call
        )


def _schedule(times, accruals):
    times = np.asarray(times, float)
    gaps = np.diff(times)
    accruals = gaps if accruals is None else np.asarray(accruals, float)
    if (
        not len(gaps)
        or times[0] < 0
        or np.any(gaps <= 0)
        or accruals.shape != gaps.shape
        or np.any(accruals <= 0)
    ):
        raise ValueError(
            "Expected increasing reset/payment times and positive accruals"
        )
    return times, accruals


@dataclass(frozen=True)
class CapFloor:
    """Times start at the first fixing. Two times specify a single caplet/floorlet."""

    times: tuple[float, ...]
    strike: float
    price: float
    is_cap: bool = True
    accruals: tuple[float, ...] | None = None
    weight: float = 1.0

    def value(self, model):
        ts, accruals = _schedule(self.times, self.accruals)
        return sum(
            model.caplet(t, u, self.strike, alpha, self.is_cap)
            for t, u, alpha in zip(ts, ts[1:], accruals)
        )


@dataclass(frozen=True)
class Swaption:
    """European single-curve swaption. Exercise at the first time."""

    times: tuple[float, ...]
    strike: float
    price: float
    payer: bool = True
    accruals: tuple[float, ...] | None = None
    weight: float = 1.0

    def value(self, model):
        ts, accruals = _schedule(self.times, self.accruals)
        if self.strike < 0:
            raise ValueError("Coupon decomposition requires non-negative strike")
        t, ends = ts[0], ts[1:]
        cash = self.strike * accruals
        cash[-1] += 1.0
        df = model.get_df(t)
        parity = df - cash @ model.get_df(ends)
        if isinstance(model, CIR):
            # Jamshidian decomposition at the unique par state.
            def excess(x):
                return cash @ model.bond_price(t, ends, x) - 1

            if excess(0) <= 0:
                put = parity
            else:
                limit = 1.0
                while excess(limit) > 0:
                    limit *= 2
                x = brentq(excess, 0, limit)
                strikes = model.bond_price(t, ends, x)
                put = sum(
                    c * model.bond_option(t, u, k, False)
                    for c, u, k in zip(cash, ends, strikes)
                )
        else:
            put = df * self._gaussian_put(model, t, ends, cash)
        return float(put if self.payer else put - parity)

    @staticmethod
    def _gaussian_put(model, t, ends, cash):
        # Under the expiry-forward measure each bond has known lognormal mean.
        cov = factor_covariance(model.speeds, model.covariance, t)
        loads = B(model.speeds, (ends - t)[:, None])
        means = cash * model.get_df(ends) / model.get_df(t)
        if not np.any(cov):
            return max(1 - means.sum(), 0.0)
        # Condition on the second factor, integrate the first analytically.
        if len(cov) == 2 and cov[0, 0] == 0:
            loads = loads[:, 1:]
            cov = cov[1:, 1:]
        if len(cov) == 2 and cov[1, 1] > 0:
            conditional = max(0.0, cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1])
            beta = loads @ cov[:, 1] / np.sqrt(cov[1, 1])
            nodes, weights = roots_hermitenorm(40)
            weights /= np.sqrt(2 * np.pi)
        else:
            conditional = cov[0, 0]
            beta = 0.0
            nodes, weights = [0.0], [1.0]
        alpha = loads[:, 0] * np.sqrt(conditional)
        result = 0.0
        for z, w in zip(nodes, weights):
            prices = means * np.exp(-beta * z - 0.5 * beta**2)

            def excess(x):
                return prices @ np.exp(-alpha * x - 0.5 * alpha**2) - 1

            if excess(-12) <= 0:
                value = 1 - prices.sum()
            elif excess(12) >= 0:
                value = 0.0
            else:
                boundary = brentq(excess, -12, 12)
                value = ndtr(-boundary) - prices @ ndtr(-boundary - alpha)
            result += w * value
        return result
