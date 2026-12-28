"""Curve anchoring, constrained market fits, piecewise-vol bootstrap, and FX-rate consistency."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
from scipy.optimize import brentq, least_squares

from ..models import CIR, G2PlusPlus, GBM, HullWhite1F, HestonFX, MertonJumpDiffusion
from ..models.processes import (
    B,
    PiecewiseVol,
    _B_integral,
    integral_covariance_interval,
    vol_segments,
)
from ..models.sabr import RateVolType
from ..models.short_rate import GaussianModel, black_price, curve_df
from ..rates import DAY_BASE
from .historical import HistoricalCalibrator
from .options import FXOption
from .results import (
    CalibrationMethod,
    CalibrationResult,
    ParameterSource,
    bounds as default_bounds,
    check_fixed,
    parameters,
)


def _instrument_diagnostics(model, instruments) -> dict:
    """Compute PV, normal-vol (bps), Black-vol, and vega-weighted RMSE diagnostics."""
    if not instruments:
        return {}
    pv_errors = []
    normal_bps = []
    black_errs = []
    vega_errs_bps = []
    for q in instruments:
        model_pv = float(q.value(model))
        err = model_pv - float(q.price)
        pv_errors.append(err)
        vega = getattr(q, "vega", None)
        vtype = getattr(q, "vol_type", None)
        if vega is not None and vega > 0:
            scale = 1e4 if (vtype is None or vtype == RateVolType.NORMAL) else 1e4
            vega_errs_bps.append((err / vega) * scale)
        if hasattr(q, "implied_vol_from_price"):
            mkt_vol = getattr(q, "market_vol", None) or getattr(q, "implied_vol", None)
            if isinstance(q, FXOption) and mkt_vol is not None:
                try:
                    mv = q.implied_vol_from_price(model_pv)
                    black_errs.append(mv - mkt_vol)
                except ValueError:
                    black_errs.append(np.nan)
            elif mkt_vol is not None:
                try:
                    mv_n = q.implied_vol_from_price(model_pv, RateVolType.NORMAL)
                    if mv_n is not None and vtype == RateVolType.NORMAL:
                        normal_bps.append((mv_n - mkt_vol) * 1e4)
                    elif vtype == RateVolType.SHIFTED_BLACK:
                        mv_b = q.implied_vol_from_price(
                            model_pv, RateVolType.SHIFTED_BLACK
                        )
                        if mv_b is not None:
                            black_errs.append(mv_b - mkt_vol)
                except ValueError:
                    if vtype == RateVolType.NORMAL:
                        normal_bps.append(np.nan)
                    else:
                        black_errs.append(np.nan)
    diag: dict = {"pv_errors": np.asarray(pv_errors, dtype=float)}
    if normal_bps:
        arr = np.asarray(normal_bps, dtype=float)
        diag["normal_vol_errors_bps"] = arr
        finite = arr[np.isfinite(arr)]
        if finite.size:
            diag["normal_vol_rmse_bps"] = float(np.sqrt(np.mean(finite**2)))
    if black_errs:
        arr = np.asarray(black_errs, dtype=float)
        diag["black_vol_errors"] = arr
        finite = arr[np.isfinite(arr)]
        if finite.size:
            diag["black_vol_rmse"] = float(np.sqrt(np.mean(finite**2)))
    if vega_errs_bps:
        arr = np.asarray(vega_errs_bps, dtype=float)
        diag["vega_errors_bps"] = arr
        diag["vega_rmse_bps"] = float(np.sqrt(np.mean(arr**2)))
    return diag


def _fx_rate_components(
    domestic: GaussianModel,
    foreign: GaussianModel,
    correlation: np.ndarray,
    t0: float,
    t1: float,
    T: float,
) -> tuple[float, float]:
    """Return ``(rate_var_on_interval, cross_coeff_for_constant_fx_vol)``.

    Under the domestic ``T``-forward measure:
      d(ln F(t, T)) = sigma_FX(t) dW_FX
                      + sum_{j in dom} B(a_j, T-t) sigma_j(t) dW_j
                      - sum_{i in for} B(a_i, T-t) sigma_i(t) dW_i.

    ``correlation`` has order ``[*domestic_factors, *foreign_factors, fx_factor]``.
    """
    n_d = len(domestic.speeds)
    n_f = len(foreign.speeds)
    n_tot = n_d + n_f + 1
    corr = np.asarray(correlation, dtype=float)
    if corr.shape != (n_tot, n_tot):
        raise ValueError(
            f"Expected correlation shape ({n_tot}, {n_tot}) for "
            f"{n_d} domestic + {n_f} foreign + 1 FX factors, got {corr.shape}."
        )
    rate_speeds = np.concatenate([domestic.speeds, foreign.speeds])
    rate_vols = (*domestic.vol_schedules, *foreign.vol_schedules)
    rate_signs = np.concatenate([np.ones(n_d), -np.ones(n_f)])
    fx_idx = n_d + n_f

    # Rate-rate variance over [t0, t1] with kernel B(a, T - u).
    # Note B(a, T - u) = B(a, T - t1) + exp(-a (T - t1)) B(a, t1 - u).
    rate_var = 0.0
    cross_linear = 0.0
    for u0, u1, sig in vol_segments(rate_vols, t0, t1):
        du = u1 - u0
        sk = T - u1
        b_s = B(rate_speeds, sk)
        e_s = np.exp(-rate_speeds * sk)
        j1 = np.array([_B_integral(float(a), du) for a in rate_speeds], dtype=float)
        for i in range(n_d + n_f):
            # Integral of B(a_i, T - u) du on [u0, u1]
            int_bi = b_s[i] * du + e_s[i] * j1[i]
            cross_linear += rate_signs[i] * corr[fx_idx, i] * sig[i] * int_bi
            for j in range(n_d + n_f):
                # Integral of B(a_i, T - u) B(a_j, T - u) du on [u0, u1]
                int_bibj = (
                    b_s[i] * b_s[j] * du
                    + b_s[i] * e_s[j] * j1[j]
                    + b_s[j] * e_s[i] * j1[i]
                    + e_s[i]
                    * e_s[j]
                    * integral_covariance_interval(
                        float(rate_speeds[i]),
                        float(rate_speeds[j]),
                        1.0,
                        1.0,
                        0.0,
                        du,
                    )
                )
                rate_var += (
                    rate_signs[i]
                    * rate_signs[j]
                    * corr[i, j]
                    * sig[i]
                    * sig[j]
                    * int_bibj
                )
    return float(rate_var), float(cross_linear)


def fx_total_log_variance(
    fx_model: GBM,
    domestic: GaussianModel,
    foreign: GaussianModel,
    correlation: np.ndarray,
    expiry: float,
    *,
    start: float = 0.0,
) -> float:
    """Gaussian part of log-variance under domestic T-forward measure, excluding jumps."""
    if expiry <= start:
        return 0.0
    all_vols = (fx_model.sigma, *domestic.vol_schedules, *foreign.vol_schedules)
    total = 0.0
    for u0, u1, sig in vol_segments(all_vols, start, expiry):
        sig_fx = float(sig[0])
        rate_var, cross = _fx_rate_components(
            domestic, foreign, correlation, u0, u1, expiry
        )
        total += sig_fx * sig_fx * (u1 - u0) + 2.0 * sig_fx * cross + rate_var
    return float(max(total, 0.0))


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
        bounds=None,
        residual_type: str = "price",
        curve_residual: str = "df",
    ):
        """Fit option PVs (or implied vols), with optional prior regularization.

        For unshifted rates also fit initial discount factors (or zero rates when
        ``curve_residual="zero"``). For FX, supply forwards and discount factors
        in the options. ``bounds`` overrides default ``(lo, hi)`` bounds
        per parameter name.
        """
        if residual_type not in ("price", "implied_vol"):
            raise ValueError("residual_type must be 'price' or 'implied_vol'")
        if curve_residual not in ("df", "zero"):
            raise ValueError("curve_residual must be 'df' or 'zero'")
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
        if isinstance(model, (GBM, HestonFX)):
            fixed.setdefault("mu", model.mu)
        elif model.shifted:
            if curve is not None:
                model = model.fit_curve(curve)
            if model.curve is None:
                raise ValueError("Provide an initial curve to anchor the model")
            curve = model.curve
        fit_discounts = (
            curve is not None
            and not isinstance(model, (GBM, HestonFX))
            and not model.shifted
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
            zeros = -np.log(dfs) / tenors
        if not isinstance(model, (GBM, HestonFX)) and curve is None and not instruments:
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

        def inst_residual(q, m):
            pv = float(q.value(m))
            if residual_type == "implied_vol" and hasattr(q, "implied_vol_from_price"):
                mkt_vol = getattr(q, "market_vol", None) or getattr(
                    q, "implied_vol", None
                )
                if mkt_vol is not None:
                    try:
                        mv = q.implied_vol_from_price(pv)
                        if mv is not None:
                            return (mv - mkt_vol) * q.weight
                    except ValueError:
                        pass
            return (pv - q.price) * q.weight

        def residual(v):
            m = candidate(v)
            prices = [inst_residual(q, m) for q in instruments]
            if fit_discounts:
                if curve_residual == "zero":
                    m_zeros = -np.log(np.maximum(m.get_df(tenors), 1e-15)) / tenors
                    prices.extend(m_zeros - zeros)
                else:
                    prices.extend(m.get_df(tenors) - dfs)
            prices.extend(
                (getattr(m, k) - target) * weight
                for k, (target, weight) in regularization.items()
            )
            return np.array(prices, dtype=float)

        info = {}
        values = []
        if names:
            lo, hi = default_bounds(names, custom_bounds=bounds)
            if (
                isinstance(model, HestonFX)
                and "theta" in names
                and not (bounds and "theta" in bounds)
            ):
                lo[names.index("theta")] = 1e-7
            if isinstance(model, CIR) and "theta" in names:
                idx = names.index("theta")
                if not (bounds and "theta" in bounds):
                    lo[idx] = 1e-8
            start = np.clip([float(params[k]) for k in names], lo, hi)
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
            svals = np.linalg.svd(fit.jac, compute_uv=False)
            info.update(
                jacobian_rank=int(np.linalg.matrix_rank(fit.jac)),
                singular_values=svals,
                at_bounds=[
                    name
                    for name, x, lower, upper in zip(names, values, lo, hi)
                    if np.isclose(x, lower) or np.isclose(x, upper)
                ],
                cost=float(fit.cost),
                evaluations=int(fit.nfev),
            )
        fitted = candidate(values)
        if isinstance(fitted, HestonFX):
            info["feller_margin"] = fitted.feller_margin
        info.update(_instrument_diagnostics(fitted, instruments))
        sources = {k: ParameterSource.FIXED for k in params}
        for k in names:
            sources[k] = (
                ParameterSource.REGULARIZED
                if k in regularization
                else ParameterSource.MARKET
            )
        if getattr(fitted, "shifted", False):
            sources["shift"] = ParameterSource.MARKET
        if isinstance(model, (GBM, HestonFX)):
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

    def bootstrap_piecewise_sigma(
        self,
        model: HullWhite1F | G2PlusPlus,
        curve,
        instruments: Sequence,
        *,
        min_sigma: float = 1e-6,
        max_sigma: float = 0.5,
    ) -> CalibrationResult:
        """Sequentially bootstrap piecewise-constant ``sigma(t)`` on expiry buckets.

        Each instrument in ``instruments`` must have a strictly increasing
        ``.expiry`` (e.g. co-terminal swaptions or a caplet strip). For
        ``G2PlusPlus``, ``eta(t)`` is scaled proportionally by ``model.eta / model.sigma``.
        """
        if not isinstance(model, (HullWhite1F, G2PlusPlus)):
            raise TypeError(
                "bootstrap_piecewise_sigma supports HullWhite1F and G2PlusPlus"
            )
        if not instruments:
            raise ValueError("Provide at least one instrument to bootstrap")
        anchored = model.fit_curve(curve) if curve is not None else model
        if anchored.curve is None:
            raise ValueError("Provide an initial curve to anchor the model")

        ordered = sorted(instruments, key=lambda q: q.expiry)
        knots = tuple(float(q.expiry) for q in ordered)
        if any(t1 <= t0 for t0, t1 in zip(knots, knots[1:])):
            raise ValueError(
                "bootstrap_piecewise_sigma requires strictly increasing instrument expiries"
            )

        ratio = (
            float(anchored.eta) / max(float(anchored.sigma), 1e-12)
            if isinstance(anchored, G2PlusPlus)
            else None
        )
        solved: list[float] = []

        for idx, q in enumerate(ordered):
            cur_knots = knots[: idx + 1]

            def build_candidate(sig_k: float):
                vals = tuple([*solved, sig_k])
                pw_sig = PiecewiseVol(cur_knots, vals)
                if isinstance(anchored, G2PlusPlus):
                    pw_eta = PiecewiseVol(cur_knots, tuple(v * ratio for v in vals))
                    return replace(anchored, sigma=pw_sig, eta=pw_eta)
                return replace(anchored, sigma=pw_sig)

            def obj(sig_k: float) -> float:
                cand = build_candidate(sig_k)
                return float(q.value(cand)) - float(q.price)

            f_lo = obj(min_sigma)
            f_hi = obj(max_sigma)
            if f_lo >= 0.0:
                sig_star = min_sigma
            elif f_hi <= 0.0:
                sig_star = max_sigma
            else:
                sig_star = float(
                    brentq(obj, min_sigma, max_sigma, xtol=1e-11, maxiter=120)
                )
            solved.append(sig_star)

        pw_sig = PiecewiseVol(knots, tuple(solved))
        if isinstance(anchored, G2PlusPlus):
            pw_eta = PiecewiseVol(knots, tuple(v * ratio for v in solved))
            fitted = replace(anchored, sigma=pw_sig, eta=pw_eta)
            sources = {
                "a": ParameterSource.FIXED,
                "b": ParameterSource.FIXED,
                "rho": ParameterSource.FIXED,
                "sigma": ParameterSource.MARKET,
                "eta": ParameterSource.MARKET,
                "shift": ParameterSource.MARKET,
            }
        else:
            fitted = replace(anchored, sigma=pw_sig)
            sources = {
                "a": ParameterSource.FIXED,
                "sigma": ParameterSource.MARKET,
                "shift": ParameterSource.MARKET,
            }
        diag = _instrument_diagnostics(fitted, ordered)
        diag["knots"] = knots
        errors = np.array(
            [(float(q.value(fitted)) - float(q.price)) * q.weight for q in ordered],
            dtype=float,
        )
        return CalibrationResult(
            fitted,
            "Q",
            "market_bootstrap",
            sources,
            getattr(anchored.curve, "curve_date", None),
            errors=errors,
            diagnostics=diag,
        )

    def calibrate_piecewise(
        self,
        model: HullWhite1F | G2PlusPlus,
        curve,
        instruments: Sequence,
        knots: Sequence[float],
        *,
        fixed=None,
        regularization=None,
        smoothness_weight: float = 0.0,
        bounds=None,
        fit_eta_piecewise: bool = True,
    ) -> CalibrationResult:
        """Jointly fit scalar rate parameters and piecewise-constant ``sigma(t)`` (and ``eta(t)``).

        Applies a Tikhonov smoothness penalty ``smoothness_weight * (sigma_k - sigma_{k-1})``
        across consecutive buckets and optional prior ``regularization`` on scalar parameters.
        """
        if not isinstance(model, (HullWhite1F, G2PlusPlus)):
            raise TypeError("calibrate_piecewise supports HullWhite1F and G2PlusPlus")
        knots = tuple(float(k) for k in knots)
        if (
            not knots
            or any(k <= 0 for k in knots)
            or any(k1 <= k0 for k0, k1 in zip(knots, knots[1:]))
        ):
            raise ValueError("knots must be strictly increasing positive times")
        instruments = tuple(instruments)
        if not instruments:
            raise ValueError("Provide at least one calibration instrument")
        if smoothness_weight < 0:
            raise ValueError("smoothness_weight must be non-negative")

        anchored = model.fit_curve(curve) if curve is not None else model
        if anchored.curve is None:
            raise ValueError("Provide an initial curve to anchor the model")

        fixed = dict(fixed or {})
        regularization = dict(regularization or {})
        m = len(knots)
        is_g2 = isinstance(anchored, G2PlusPlus)

        scalar_all = ("a", "b", "rho") if is_g2 else ("a",)
        scalar_free = [k for k in scalar_all if k not in fixed]
        unknown_reg = set(regularization) - set(scalar_free)
        if unknown_reg:
            raise ValueError(
                f"Regularization targets must be free scalar parameters: {sorted(unknown_reg)}"
            )

        sig_init = (
            list(anchored.sigma.values[:m])
            if isinstance(anchored.sigma, PiecewiseVol)
            and len(anchored.sigma.values) >= m
            else [float(anchored.sigma)] * m
        )
        eta_free = is_g2 and ("eta" not in fixed)
        if eta_free:
            if fit_eta_piecewise:
                eta_init = (
                    list(anchored.eta.values[:m])
                    if isinstance(anchored.eta, PiecewiseVol)
                    and len(anchored.eta.values) >= m
                    else [float(anchored.eta)] * m
                )
            else:
                eta_init = [float(anchored.eta)]
        else:
            eta_init = []

        n_scalar = len(scalar_free)
        n_sig = 0 if "sigma" in fixed else m
        n_eta = len(eta_init)

        lo_list, hi_list, start_list = [], [], []
        if scalar_free:
            s_lo, s_hi = default_bounds(scalar_free, custom_bounds=bounds)
            lo_list.extend(s_lo.tolist())
            hi_list.extend(s_hi.tolist())
            start_list.extend(float(getattr(anchored, k)) for k in scalar_free)

        sig_lo, sig_hi = default_bounds(["sigma"], custom_bounds=bounds)[:, 0]
        if n_sig:
            lo_list.extend([float(sig_lo)] * n_sig)
            hi_list.extend([float(sig_hi)] * n_sig)
            start_list.extend(sig_init)

        eta_lo, eta_hi = default_bounds(["eta"], custom_bounds=bounds)[:, 0]
        if n_eta:
            lo_list.extend([float(eta_lo)] * n_eta)
            hi_list.extend([float(eta_hi)] * n_eta)
            start_list.extend(eta_init)

        lo = np.asarray(lo_list, dtype=float)
        hi = np.asarray(hi_list, dtype=float)
        start = np.clip(np.asarray(start_list, dtype=float), lo, hi)

        def build(x: np.ndarray):
            kwargs = dict(fixed)
            pos = 0
            for k in scalar_free:
                kwargs[k] = float(x[pos])
                pos += 1
            if n_sig:
                kwargs["sigma"] = PiecewiseVol(
                    knots, tuple(float(v) for v in x[pos : pos + n_sig])
                )
                pos += n_sig
            if n_eta:
                if fit_eta_piecewise:
                    kwargs["eta"] = PiecewiseVol(
                        knots, tuple(float(v) for v in x[pos : pos + n_eta])
                    )
                else:
                    kwargs["eta"] = float(x[pos])
            return replace(anchored, **kwargs)

        def residual(x: np.ndarray) -> np.ndarray:
            cand = build(x)
            res = [
                (float(q.value(cand)) - float(q.price)) * q.weight for q in instruments
            ]
            if smoothness_weight > 0.0:
                if n_sig > 1:
                    s_vec = x[n_scalar : n_scalar + n_sig]
                    res.extend((smoothness_weight * np.diff(s_vec)).tolist())
                if n_eta > 1:
                    e_vec = x[n_scalar + n_sig : n_scalar + n_sig + n_eta]
                    res.extend((smoothness_weight * np.diff(e_vec)).tolist())
            for k, (target, w) in regularization.items():
                res.append((float(getattr(cand, k)) - float(target)) * float(w))
            return np.asarray(res, dtype=float)

        fit = least_squares(
            residual,
            start,
            bounds=(lo, hi),
            x_scale="jac",
            gtol=1e-11,
            xtol=1e-11,
            ftol=1e-11,
            max_nfev=2000,
        )
        if not fit.success:
            raise ValueError(fit.message)

        fitted = build(fit.x)
        svals = np.linalg.svd(fit.jac, compute_uv=False)
        param_labels = (
            list(scalar_free)
            + [f"sigma_{i}" for i in range(n_sig)]
            + (
                [f"eta_{i}" for i in range(n_eta)]
                if fit_eta_piecewise
                else (["eta"] if n_eta else [])
            )
        )
        diag = {
            "knots": knots,
            "jacobian_rank": int(np.linalg.matrix_rank(fit.jac)),
            "singular_values": svals,
            "at_bounds": [
                lbl
                for lbl, val, l_b, u_b in zip(param_labels, fit.x, lo, hi)
                if np.isclose(val, l_b) or np.isclose(val, u_b)
            ],
            "cost": float(fit.cost),
            "evaluations": int(fit.nfev),
        }
        diag.update(_instrument_diagnostics(fitted, instruments))

        sources: dict[str, ParameterSource] = {}
        for k in scalar_all:
            if k in fixed:
                sources[k] = ParameterSource.FIXED
            elif k in regularization:
                sources[k] = ParameterSource.REGULARIZED
            else:
                sources[k] = ParameterSource.MARKET
        sources["sigma"] = (
            ParameterSource.FIXED if "sigma" in fixed else ParameterSource.MARKET
        )
        if is_g2:
            sources["eta"] = (
                ParameterSource.FIXED if "eta" in fixed else ParameterSource.MARKET
            )
        sources["shift"] = ParameterSource.MARKET

        return CalibrationResult(
            fitted,
            "Q",
            "market_piecewise",
            sources,
            getattr(anchored.curve, "curve_date", None),
            errors=residual(fit.x),
            diagnostics=diag,
        )

    def calibrate_fx_with_rates(
        self,
        fx_model: GBM,
        fx_options: Sequence[FXOption],
        domestic_model: GaussianModel,
        foreign_model: GaussianModel,
        correlation: np.ndarray,
        *,
        piecewise: bool = True,
        min_sigma: float = 1e-4,
        max_sigma: float = 3.0,
    ) -> CalibrationResult:
        """Calibrate constant or piecewise-constant ``GBM.sigma`` net of stochastic rates.

        Solves for the instantaneous FX diffusion ``sigma_FX(t)`` such that the
        joint domestic-rate + foreign-rate + FX simulation reproduces market FX
        option prices across all quoted expiries.
        """
        if isinstance(fx_model, (HestonFX, MertonJumpDiffusion)):
            raise TypeError("Use smile calibration for non-Gaussian FX")
        options = sorted(fx_options, key=lambda o: o.expiry)
        if not options:
            raise ValueError("Provide at least one FXOption")

        if not piecewise:

            def res_scalar(v):
                cand = replace(fx_model, sigma=float(v[0]))
                out = []
                for opt in options:
                    var = fx_total_log_variance(
                        cand, domestic_model, foreign_model, correlation, opt.expiry
                    )
                    pv = float(
                        opt.df
                        * black_price(
                            opt.forward, opt.strike, np.sqrt(max(var, 0.0)), opt.is_call
                        )
                    )
                    out.append((pv - opt.price) * opt.weight)
                return np.asarray(out, dtype=float)

            fit = least_squares(
                res_scalar,
                [float(fx_model.sigma)],
                bounds=([min_sigma], [max_sigma]),
                gtol=1e-12,
                xtol=1e-12,
                ftol=1e-12,
            )
            fitted = replace(fx_model, sigma=float(fit.x[0]))
            pv_errs = []
            iv_errs = []
            for opt in options:
                var = fx_total_log_variance(
                    fitted, domestic_model, foreign_model, correlation, opt.expiry
                )
                pv = float(
                    opt.df
                    * black_price(opt.forward, opt.strike, np.sqrt(var), opt.is_call)
                )
                pv_errs.append(pv - opt.price)
                if opt.implied_vol is not None:
                    iv_errs.append(float(np.sqrt(var / opt.expiry)) - opt.implied_vol)
            return CalibrationResult(
                fitted,
                "Q",
                "market_fx_rate_adjusted",
                {
                    "mu": ParameterSource.FIXED,
                    "sigma": ParameterSource.MARKET,
                    "carry": ParameterSource.MARKET,
                },
                errors=res_scalar(fit.x),
                diagnostics={
                    "pv_errors": np.asarray(pv_errs, dtype=float),
                    "black_vol_errors": np.asarray(iv_errs, dtype=float),
                },
            )

        # Piecewise-constant bootstrap across strictly increasing expiries.
        knots = tuple(float(o.expiry) for o in options)
        if any(t1 <= t0 for t0, t1 in zip(knots, knots[1:])):
            raise ValueError(
                "Piecewise FX calibration requires one target per strictly increasing expiry"
            )
        solved: list[float] = []
        for idx, opt in enumerate(options):
            cur_knots = knots[: idx + 1]

            def obj(sig_k: float) -> float:
                cand = replace(
                    fx_model, sigma=PiecewiseVol(cur_knots, tuple([*solved, sig_k]))
                )
                var = fx_total_log_variance(
                    cand, domestic_model, foreign_model, correlation, opt.expiry
                )
                pv = float(
                    opt.df
                    * black_price(
                        opt.forward, opt.strike, np.sqrt(max(var, 0.0)), opt.is_call
                    )
                )
                return pv - opt.price

            f_lo, f_hi = obj(min_sigma), obj(max_sigma)
            if f_lo >= 0.0:
                sig_star = min_sigma
            elif f_hi <= 0.0:
                sig_star = max_sigma
            else:
                sig_star = float(
                    brentq(obj, min_sigma, max_sigma, xtol=1e-11, maxiter=120)
                )
            solved.append(sig_star)

        fitted = replace(fx_model, sigma=PiecewiseVol(knots, tuple(solved)))
        pv_errs, iv_errs = [], []
        for opt in options:
            var = fx_total_log_variance(
                fitted, domestic_model, foreign_model, correlation, opt.expiry
            )
            pv = float(
                opt.df * black_price(opt.forward, opt.strike, np.sqrt(var), opt.is_call)
            )
            pv_errs.append(pv - opt.price)
            if opt.implied_vol is not None:
                iv_errs.append(float(np.sqrt(var / opt.expiry)) - opt.implied_vol)
        return CalibrationResult(
            fitted,
            "Q",
            "market_fx_rate_adjusted",
            {
                "mu": ParameterSource.FIXED,
                "sigma": ParameterSource.MARKET,
                "carry": ParameterSource.MARKET,
            },
            errors=np.asarray(pv_errs, dtype=float),
            diagnostics={
                "knots": knots,
                "pv_errors": np.asarray(pv_errs, dtype=float),
                "black_vol_errors": np.asarray(iv_errs, dtype=float),
            },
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
        bounds=None,
        residual_type: str = "price",
        curve_residual: str = "df",
    ):
        """Estimate dynamics first, then fit only selected Q parameters to option PVs.

        ``regularization`` maps a market parameter to its penalty weight relative to
        the historical fit. Unselected mean reversions are carried from history.
        ``tenors`` and ``bounds`` are propagated to :class:`MarketCalibrator`.
        """
        from ..market import CurveHistory

        method = self.method or (
            CalibrationMethod.REALIZED
            if isinstance(model, HestonFX)
            else CalibrationMethod.COVARIANCE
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
            if (
                curve is not None
                and not isinstance(model, (GBM, HestonFX))
                and not model.shifted
            ):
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
            tenors=tenors,
            bounds=bounds,
            residual_type=residual_type,
            curve_residual=curve_residual,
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
