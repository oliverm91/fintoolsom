from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import date
from enum import StrEnum

import numpy as np

from ..models.processes import PiecewiseVol


class CalibrationMethod(StrEnum):
    OLS = "ols"
    MLE = "mle"
    KALMAN = "kalman"
    COVARIANCE = "covariance"
    REALIZED = "realized"


class ParameterSource(StrEnum):
    HISTORICAL = "historical"
    FIXED = "fixed"
    MARKET = "market"
    REGULARIZED = "regularized"


@dataclass
class CalibrationResult:
    model: object
    measure: str
    method: str
    parameter_sources: dict[str, ParameterSource]
    calibration_date: date | None = None
    historical_period: tuple[date, date] | None = None
    errors: np.ndarray = field(default_factory=lambda: np.empty(0))
    diagnostics: dict = field(default_factory=dict)
    converged: bool = True

    @property
    def parameters(self):
        return parameters(self.model)


def parameters(model):
    out = {}
    for f in fields(model):
        if f.name == "curve":
            continue
        val = getattr(model, f.name)
        out[f.name] = val if isinstance(val, PiecewiseVol) else float(val)
    return out


def check_fixed(model, fixed):
    unknown = set(fixed) - parameters(model).keys()
    if unknown:
        raise ValueError(f"Unknown model parameters: {sorted(unknown)}")


def bounds(names, custom_bounds=None):
    ranges = {
        "a": (1e-5, 50.0),
        "b": (1e-5, 50.0),
        "sigma": (1e-8, 5.0),
        "eta": (1e-8, 5.0),
        "rho": (-0.99999, 0.99999),
        "x0": (1e-9, 3.0),
        "lam": (0.0, 100.0),
        "sigma_j": (1e-6, 2.0),
        "mu_j": (-2.0, 2.0),
        "v0": (1e-7, 3.0),
        "kappa": (1e-5, 50.0),
        "xi": (1e-5, 5.0),
    }
    if custom_bounds:
        for k, pair in custom_bounds.items():
            lo, hi = float(pair[0]), float(pair[1])
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(f"Invalid bounds for {k}: ({lo}, {hi})")
            ranges[k] = (lo, hi)
    return np.array([ranges.get(k, (-5.0, 5.0)) for k in names], dtype=float).T
