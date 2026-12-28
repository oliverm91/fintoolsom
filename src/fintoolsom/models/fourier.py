"""Fourier pricing of normalized martingale log-returns."""

import numpy as np
from scipy.special import roots_legendre

_nodes, _weights = roots_legendre(192)


def lewis_correction(cf, t, forward, strike, variance, rate_variance=0.0):
    """Lewis integral minus its Black control, with u mapped to (0,infinity)."""
    scale = 1 / np.sqrt(max(variance, 1e-10))
    u = scale * (1 + _nodes) / (1 - _nodes)
    jac = 2 * scale / (1 - _nodes) ** 2
    q = u * u + 0.25
    diff = cf(u - 0.5j, t) * np.exp(-0.5 * q * rate_variance) - np.exp(
        -0.5 * q * variance
    )
    integrand = np.real(np.exp(1j * u * np.log(forward / strike)) * diff) / q
    return float(-np.sqrt(forward * strike) / np.pi * (_weights @ (jac * integrand)))
