"""Empirical cross-driver correlation from common historical closes."""

import numpy as np

from ..market.curve_history import maturity
from ..models import HestonFX
from ..models.processes import B
from ..models.short_rate import GaussianModel
from ..rates import DAY_BASE


def estimate_correlation(models, history, tenors, *, collateral=None):
    """Estimate in ModelSet.drivers order from a MarketHistory or as-of view.

    Project zero changes onto the fitted Gaussian loadings, then normalize
    each block to retain its calibrated internal correlation. Use log spot
    changes for FX. The common-date Gram matrix is positive semidefinite.
    This estimates short-step diffusion correlations, ignoring carry.
    """
    factors = models.extract_history(history, collateral)
    common = [set(factors[k].dates) for k in models.curves]
    for pair in models.fx:
        common.append(set(factors[pair].historic_data))
    if not common:
        raise ValueError("No drivers")
    days = sorted(set.intersection(*common))
    if len(days) < 4:
        raise ValueError("Need at least four common closes")
    dt = np.diff([d.toordinal() for d in days]) / DAY_BASE
    terms = np.array(
        [(maturity(days[-1], t) - days[-1]).days / DAY_BASE for t in tenors]
    )
    if np.any(terms <= 0):
        raise ValueError("Tenors must be positive")
    blocks = []

    def append(changes, target):
        centered = changes - dt[:, None] * changes.sum(axis=0) / dt.sum()
        standardized = centered / np.sqrt(dt[:, None])
        gram = standardized.T @ standardized
        if np.linalg.matrix_rank(gram) != len(gram):
            raise ValueError("Insufficient variation to identify driver correlations")
        whitened = np.linalg.solve(np.linalg.cholesky(gram), standardized.T).T
        blocks.append(whitened @ target.T)

    for k, node in models.curves.items():
        model = node.model
        if not isinstance(model, GaussianModel):
            raise ValueError("Use Gaussian curve drivers to estimate correlations")
        loads = B(model.speeds, terms[:, None]) / terms[:, None]
        if np.linalg.matrix_rank(loads) < len(model.speeds):
            raise ValueError("Tenors cannot separate model factors")
        panel = factors[k]
        indices = np.searchsorted(panel.dates, days)
        changes = np.diff(panel.get_zero_rates(tenors)[indices], axis=0)
        shocks = np.linalg.lstsq(loads, changes.T, rcond=None)[0].T
        target = np.eye(len(model.speeds))
        if len(target) == 2:
            target[1] = [model.rho, np.sqrt(1 - model.rho**2)]
        append(shocks, target)
    for pair in models.fx:
        quotes = factors[pair].historic_data
        values = np.array([quotes[d].value for d in days])
        returns = np.diff(np.log(values))
        model = models.fx[pair]
        if isinstance(model, HestonFX):
            # Backward-looking variance innovations are a noisy observable proxy.
            if len(returns) < 10:
                raise ValueError("Need at least ten returns for Heston correlation")
            lagged = np.r_[0.0, returns[:-1] ** 2 / dt[:-1]]
            proxy = returns**2 / dt - lagged
            append(
                np.column_stack([returns, proxy]),
                np.array([[1.0, 0.0], [model.rho, np.sqrt(1 - model.rho**2)]]),
            )
        else:
            append(returns[:, None], np.eye(1))
    shocks = np.column_stack(blocks)
    return shocks.T @ shocks
