"""Quote-date smile policies used when materialising a pricing scenario."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
from scipy.special import ndtri

from ..models import GBM, HestonFX, MertonJumpDiffusion, shifted_black_implied_vol
from ..models.short_rate import GaussianModel
from ..market import VolatilitySurface


def _conditional_smile(sim, market, pair, path, expiry):
    """Return log-strike -> implied vol for the current state and remaining term."""
    from ..calibration.market import fx_total_log_variance

    dynamics = sim._dynamics
    domestic = dynamics.curves[dynamics.funding]
    foreign = dynamics.curves[pair.base_currency]
    if not all(isinstance(node.model, GaussianModel) for node in (domestic, foreign)):
        raise ValueError("Model smiles require Gaussian rates")
    model = dynamics.pricing_fx[pair]
    k = dynamics.fx_indices[pair]
    rates = domestic.indices + foreign.indices
    ix = rates + [k]
    signs = np.r_[domestic.signs, foreign.signs, 1.0]
    corr = dynamics.correlation[np.ix_(ix, ix)] * np.outer(signs, signs)
    t = (market.t - sim.initial_market.t).days / 365
    if isinstance(model, HestonFX):
        if np.any(dynamics.correlation[np.ix_(rates, [k, k + 1])]):
            raise ValueError("Model Heston smiles require independence from rates")
        model = replace(model, v0=sim.states[market.t][path, k + 1])
        gaussian = GBM(sigma=0.0)
    else:
        gaussian = model
    variance = fx_total_log_variance(
        gaussian, domestic.model, foreign.model, corr, t + expiry, start=t
    )

    def smile(log_strike):
        args = (expiry, 1.0, float(np.exp(log_strike)), 1.0, log_strike >= 0)
        if isinstance(model, HestonFX):
            pv = model.option_price(*args, rate_variance=variance)
        elif isinstance(model, MertonJumpDiffusion):
            pv = model.option_price(*args, diffusion_variance=variance)
        else:
            return np.sqrt(variance / expiry)
        return shifted_black_implied_vol(pv, 1.0, args[2], expiry, args[-1])

    return smile


def scenario_surface(sim, market, pair, path, policy):
    """Sample the smile at the same rolling tenors and spot deltas as the input."""
    source = sim.initial_market
    surface = source.volatility_surfaces[pair]
    foreign = market.get_discount_curve(pair.base_currency)
    quotes = surface.vols.copy()
    for i, days in enumerate(surface.days):
        tau = days / 365.0
        maturity = market.t + timedelta(days=int(days))
        df = foreign.get_df(maturity)
        if policy == "sticky_strike":
            now = market.get_future_fx_rate(maturity, pair).value
            original = source.get_future_fx_rate(
                source.t + timedelta(days=int(days)), pair
            ).value
            shift = np.log(now / original)

            def smile(k):
                return surface.get_volatility(k + shift, days)
        else:
            smile = _conditional_smile(sim, market, pair, path, tau)
        for j, delta in enumerate(surface.deltas):
            if delta == "atm":
                quotes[i, j] = smile(0.0)
                continue
            if delta >= 100 * df:
                raise ValueError("Unreachable spot delta")
            z = ndtri(delta / (100 * df))
            vol = quotes[i, j]
            for _ in range(40):
                std = vol * np.sqrt(tau)
                next_vol = smile(z * std + std**2 / 2)
                if abs(next_vol - vol) < 1e-9:
                    break
                vol = next_vol
            else:
                raise ValueError("FX spot-delta smile solver failed to converge")
            quotes[i, j] = next_vol
    return VolatilitySurface(
        surface.days,
        surface.deltas,
        quotes,
        foreign,
        surface.interpolation_method,
        **surface._interpolation_kwargs,
    )
