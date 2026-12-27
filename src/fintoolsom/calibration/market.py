"""Curve anchoring and constrained price fits under the pricing measure."""

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from ..models import GBM, CIR
from ..models.short_rate import curve_df
from ..rates import DAY_BASE
from .historical import HistoricalCalibrator
from .results import (
    CalibrationMethod,
    CalibrationResult,
    ParameterSource,
    bounds,
    parameters,
    check_fixed,
)


class MarketCalibrator:
    def calibrate(
        self,
        model,
        curve=None,
        instruments=(),
        *,
        fixed=None,
        regularization=None,
        market_parameters=None,
        tenors=None,
    ):
        """Fit option PVs, with optional parameter -> (target, penalty weight).

        For unshifted rates also fit initial discount factors. For FX, supply
        forwards and discount factors in the options. FX carry is determined at
        simulation time from the two funding curves.
        """
        fixed = dict(fixed or {})
        regularization = dict(regularization or {})
        check_fixed(model, fixed)
        check_fixed(model, regularization)
        instruments = tuple(instruments)
        if any(
            not np.isfinite(q.weight)
            or q.weight <= 0
            or not np.isfinite(q.price)
            or q.price < 0
            for q in instruments
        ):
            raise ValueError("Need non-negative target prices and positive weights")
        if isinstance(model, GBM):
            fixed.setdefault("mu", model.mu)
        elif model.shifted:
            if curve is not None:
                model = model.fit_curve(curve)
            if model.curve is None:
                raise ValueError("Provide an initial curve to anchor the model")
            curve = model.curve
        fit_discounts = (
            curve is not None and not isinstance(model, GBM) and not model.shifted
        )
        if fit_discounts:
            if tenors is None:
                tenors = getattr(curve, "knot_dates", [])
                tenors = [
                    (t - curve.curve_date).days / DAY_BASE
                    for t in tenors
                    if t > curve.curve_date
                ]
            tenors = np.asarray(tenors, float)
            if not tenors.size or np.any(tenors <= 0):
                raise ValueError("Provide positive year fractions for the curve fit")
            dfs = curve_df(curve, tenors)
        if not isinstance(model, GBM) and curve is None and not instruments:
            raise ValueError("Provide a curve or option prices to calibrate rates")
        params = parameters(model)
        if market_parameters is None:
            names = (
                [k for k in params if k not in fixed]
                if instruments or fit_discounts
                else []
            )
        else:
            names = list(market_parameters)
        if (
            len(set(names)) != len(names)
            or not set(names) <= params.keys() - fixed.keys()
        ):
            raise ValueError(
                "Expected distinct free parameters, disjoint from fixed parameters"
            )
        if not regularization.keys() <= set(names) or any(
            w <= 0 for _, w in regularization.values()
        ):
            raise ValueError(
                "Regularization requires positive weights on free parameters"
            )
        if names and not (instruments or fit_discounts):
            raise ValueError("No market targets for free parameters")

        def candidate(v):
            return replace(model, **(fixed | dict(zip(names, v))))

        def residual(v):
            m = candidate(v)
            prices = [(q.value(m) - q.price) * q.weight for q in instruments]
            if fit_discounts:
                prices.extend(m.get_df(tenors) - dfs)
            prices.extend(
                (getattr(m, k) - target) * weight
                for k, (target, weight) in regularization.items()
            )
            return np.array(prices)

        info = {}
        values = []
        if names:
            lo, hi = bounds(names)
            if isinstance(model, CIR) and "theta" in names:
                lo[names.index("theta")] = 1e-8
            start = np.clip([params[k] for k in names], lo, hi)
            if len(residual(start)) < len(names):
                raise ValueError("Too few targets. Fix or regularize some parameters")
            fit = least_squares(
                residual,
                start,
                bounds=(lo, hi),
                x_scale="jac",
                gtol=1e-12,
                xtol=1e-12,
                ftol=1e-12,
                max_nfev=1500,
            )
            if not fit.success:
                raise ValueError(fit.message)
            values = fit.x
            info.update(
                jacobian_rank=np.linalg.matrix_rank(fit.jac),
                at_bounds=[
                    name
                    for name, x, lower, upper in zip(names, values, lo, hi)
                    if np.isclose(x, lower) or np.isclose(x, upper)
                ],
                cost=fit.cost,
                evaluations=fit.nfev,
            )
        fitted = candidate(values)
        sources = {k: ParameterSource.FIXED for k in params}
        for k in names:
            sources[k] = (
                ParameterSource.REGULARIZED
                if k in regularization
                else ParameterSource.MARKET
            )
        if getattr(fitted, "shifted", False):
            sources["shift"] = ParameterSource.MARKET
        if isinstance(model, GBM):
            sources["carry"] = ParameterSource.MARKET
        errors = residual(values)
        if not np.all(np.isfinite(errors)):
            raise ValueError("Non-finite market errors")
        return CalibrationResult(
            fitted,
            "Q",
            "market",
            sources,
            getattr(curve, "curve_date", None),
            errors=errors,
            diagnostics=info,
        )


class HybridCalibrator:
    def __init__(self, historical_method=None, *, measurement_noise=0.0001):
        self.method = historical_method
        self.measurement_noise = measurement_noise

    def calibrate(
        self,
        model,
        history,
        curve=None,
        *,
        tenors=None,
        fixed=None,
        instruments=(),
        market_parameters=None,
        regularization=None,
        as_of=None,
    ):
        """Estimate dynamics first, then fit only selected Q parameters to option PVs.

        regularization maps a market parameter to its penalty weight relative to
        the historical fit. Unselected mean reversions are carried from history.
        """
        from ..market import CurveHistory

        method = self.method or (
            CalibrationMethod.COVARIANCE
            if isinstance(history, CurveHistory) and not isinstance(model, CIR)
            else CalibrationMethod.MLE
        )
        if curve is None:
            curve = getattr(model, "curve", None)
        if curve is not None:
            if as_of is not None and as_of != curve.curve_date:
                raise ValueError("Curve date and calibration date disagree")
            as_of = curve.curve_date
        kwargs = {} if as_of is None else {"as_of": as_of}
        estimate = HistoricalCalibrator(
            method, measurement_noise=self.measurement_noise
        ).calibrate(model, history, tenors=tenors, fixed=fixed, **kwargs)
        if market_parameters is None:
            # Models with no deterministic shift can only approximate the
            # initial discount curve. Refit the level and long-run mean.
            market_parameters = ()
            if curve is not None and not isinstance(model, GBM) and not model.shifted:
                market_parameters = tuple(
                    name
                    for name in ("r0", "x0", "theta")
                    if name in estimate.parameters and name not in (fixed or {})
                )
        market_parameters = tuple(market_parameters)
        check_fixed(model, regularization or {})
        penalty = {
            k: (estimate.parameters[k], w) for k, w in (regularization or {}).items()
        }
        result = MarketCalibrator().calibrate(
            estimate.model,
            curve,
            instruments,
            fixed=fixed,
            market_parameters=market_parameters,
            regularization=penalty,
        )
        for k, origin in estimate.parameter_sources.items():
            if k not in market_parameters:
                result.parameter_sources[k] = origin
        result.calibration_date = as_of or estimate.calibration_date
        result.method = "hybrid"
        result.historical_period = estimate.historical_period
        result.diagnostics.update(
            historical=estimate,
            historical_at_bounds=estimate.diagnostics.get("at_bounds", []),
            transferred_reversions=[
                k
                for k in ("a", "b")
                if result.parameter_sources.get(k) == ParameterSource.HISTORICAL
            ],
        )
        return result
