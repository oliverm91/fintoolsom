"""Gaussian cash basis under domestic Q, anchored to clean collateral curves."""

import numpy as np

from ..models import HestonFX
from ..models.processes import (
    B,
    _B_integral_vec,
    integral_variance_interval_vec,
    vol_segments,
)
from ..models.short_rate import GaussianModel


def _loadings(dynamics, key):
    curve = dynamics.curves.get(key)
    if (
        curve is None
        or not isinstance(curve.model, GaussianModel)
        or not curve.model.shifted
    ):
        raise ValueError(
            f"Cash basis requires a shifted Gaussian or deterministic curve for {key}"
        )
    weights = np.zeros(len(dynamics.speeds))
    weights[curve.indices] = curve.signs
    return weights


def _variance(dynamics, weights, times):
    idx = np.flatnonzero(weights)
    return integral_variance_interval_vec(
        dynamics.speeds[idx],
        [dynamics.vols[i] for i in idx],
        dynamics.correlation[np.ix_(idx, idx)] * np.outer(weights[idx], weights[idx]),
        0.0,
        times,
    )


def _quanto_means(dynamics, idx, times):
    """Unconditional means of each OU state and its integral under domestic Q."""
    states = np.zeros((len(times), len(idx)))
    integrals = np.zeros_like(states)
    for pair, fx in dynamics.fx.items():
        k = dynamics.fx_indices[pair]
        for j, i in enumerate(idx):
            if i not in dynamics.curves[pair.base_currency].indices:
                continue
            rho = dynamics.correlation[i, k]
            if not rho:
                continue
            if isinstance(fx, HestonFX):
                raise ValueError("Correlated Heston quanto drift is not Gaussian")
            a = dynamics.speeds[i]
            vols = (dynamics.vols[i], dynamics.vols[k])
            for left, right, sigma in vol_segments(vols, 0.0, times[-1]):
                start = np.maximum(times - left, 0.0)
                end = np.maximum(times - right, 0.0)
                drift = -rho * sigma[0] * sigma[1]
                states[:, j] += drift * (B(a, start) - B(a, end))
                integrals[:, j] += drift * (
                    _B_integral_vec(a, start) - _B_integral_vec(a, end)
                )
    return states, integrals


def _conditional_integrals(simulation, weights, times, decision, start, end, shift):
    """Project carry over [start, end] from the state on the decision date."""
    idx = np.flatnonzero(weights)
    states, integrals = _quanto_means(simulation._dynamics, idx, times)
    expected = np.broadcast_to(
        (shift[end] - shift[start])[:, None], (len(start), simulation.n_paths)
    ).copy()
    if idx.size:
        loading = (
            B(
                simulation._dynamics.speeds[idx],
                (times[end] - times[start])[:, None],
            )
            * weights[idx]
        )
        loading *= np.exp(
            -(times[start] - times[decision])[:, None]
            * simulation._dynamics.speeds[idx]
        )
        for j, i in enumerate(decision):
            if i:
                x = simulation.states[simulation.dates[i - 1]][:, idx]
                expected[j] += (x - states[i]) @ loading[j]
    return expected, integrals @ weights[idx]


def cash_basis(
    simulation, index, times, decision, start, end, *, project_interest=False
):
    """Realized interval q integrals and opening projections over decision periods.

    Refit the deterministic shift of r_domestic + c_index - f_currency.
    The simulator fits c and f separately. Their ratio of realized accounts
    otherwise includes a different convexity and possibly a quanto drift.
    No fitted term depends on the simulated sample or future observations.
    """
    dyn = simulation._dynamics
    domestic = dyn.funding
    funding = domestic if index.currency == domestic.currency else index.currency
    dates = (simulation.initial_market.t, *simulation.dates)
    if index == funding:
        realized = np.zeros((len(times) - 1, simulation.n_paths))
        projected = np.zeros((len(start), simulation.n_paths))
    else:
        d = _loadings(dyn, domestic)
        c = _loadings(dyn, index)
        f = _loadings(dyn, funding)
        change = _variance(dyn, d + c - f, times) - dyn.curves[domestic].model.variance(
            times
        )
        ratio = dyn.market.curves[index].get_dfs(dates) / dyn.market.curves[
            funding
        ].get_dfs(dates)
        projected, mean = _conditional_integrals(
            simulation,
            c - f,
            times,
            decision,
            start,
            end,
            -np.log(ratio) + 0.5 * change,
        )
        raw = dyn.curves[index].model.variance(times) - dyn.curves[
            funding
        ].model.variance(times)
        correction = 0.5 * (change - raw) - mean
        accounts = simulation.discounts
        cumulative = np.vstack(
            [np.zeros(simulation.n_paths)]
            + [
                np.log(accounts[funding][day] / accounts[index][day])
                for day in simulation.dates
            ]
        )
        realized = np.diff(cumulative + correction[:, None], axis=0)

    interest = None
    if project_interest:
        c = _loadings(dyn, index)
        model = dyn.curves[index].model
        shift = -np.log(dyn.market.curves[index].get_dfs(dates)) + 0.5 * model.variance(
            times
        )
        interest, mean = _conditional_integrals(
            simulation, c, times, decision, start, end, shift
        )
        interest += (mean[end] - mean[start])[:, None]
    return realized, projected, interest
