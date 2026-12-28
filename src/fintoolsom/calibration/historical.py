"""Physical estimation from fixings or constant-tenor yield panels."""

from dataclasses import replace
from datetime import date
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import ncx2

from ..market import CurveHistory, OvernightInterestPriceHistory
from ..market.currencies import FX_RateData
from ..market.index_history import RateHistory, PriceHistory
from ..rates import DAY_BASE, Rate
from ..models import (
    MertonJumpDiffusion,
    HestonFX,
    GBM,
    CIR,
    Vasicek,
    OrnsteinUhlenbeck,
    SquareRoot,
    HullWhite1F,
)
from ..models.short_rate import GaussianModel
from ..models.processes import B, factor_covariance
from ..market.curve_history import maturity
from .results import (
    CalibrationMethod,
    CalibrationResult,
    ParameterSource,
    bounds,
    parameters,
    check_fixed,
)


def _observations(history, tenors, cutoff):
    if isinstance(history, CurveHistory):
        history = history.between(end=cutoff)
        if tenors is None:
            tenors = (0.25, 0.5, 1, 2, 3, 5, 7, 10)
        dates = history.dates
        values = history.get_zero_rates(tenors)
    else:
        filled = getattr(history, "_filled_dates", ())
        if isinstance(history, FX_RateData):
            history = {d: r.value for d, r in history.historic_data.items()}
        elif isinstance(history, RateHistory):
            history = {d: r.rate for d, r in history.rates.items()}
        elif isinstance(history, OvernightInterestPriceHistory):
            # ICP is an accumulated level. Date each return when it became observable.
            dates = sorted(d for d in history.values if d <= cutoff and d not in filled)
            levels = history.values
            history = {
                end: Rate.from_wealth_factor(
                    history.index.rate_convention,
                    levels[end] / levels[start],
                    start,
                    end,
                ).rate
                for start, end in zip(dates, dates[1:])
            }
        elif isinstance(history, PriceHistory):
            history = history.values
        dates = sorted(d for d in history if d <= cutoff and d not in filled)
        values = np.asarray(
            [
                history[d].rate if isinstance(history[d], Rate) else history[d]
                for d in dates
            ],
            float,
        )
    if len(dates) < 3 or not np.all(np.isfinite(values)):
        raise ValueError("Need at least three finite observations")
    dt = np.diff([d.toordinal() for d in dates]) / DAY_BASE
    return dates, values, dt, tenors


def _realized_heston(model, values, dt, fixed, window=21):
    """Moment estimates from trailing realized variance. Overlap biases persistence.

    Use as indicative priors when a variance history is unavailable. The
    method deliberately carries a diagnostic distinguishing it from MLE.
    """
    if values.ndim != 1 or (values <= 0).any() or len(dt) < 3 * window:
        raise ValueError("Need at least 64 positive FX observations")
    returns = np.diff(np.log(values))
    log_drift = returns.sum() / dt.sum()
    shocks = returns - log_drift * dt
    kernel = np.ones(window)
    variance = np.convolve(shocks**2, kernel, "valid") / np.convolve(
        dt, kernel, "valid"
    )
    if np.ptp(variance) < 1e-12:
        raise ValueError("Insufficient variance history")
    step = dt[window:]
    v = variance[:-1]
    theta = fixed.get("theta", float(variance.mean()))

    def errors(k):
        return variance[1:] - theta - (v - theta) * np.exp(-float(k[0]) * step)

    kappa = fixed.get("kappa")
    if kappa is None:
        kappa = least_squares(errors, [model.kappa], bounds=(1e-5, 50.0)).x[0]
    err = errors([kappa])
    scale = np.sqrt(np.maximum(v, 1e-12) * step)
    zvar = err / scale
    zspot = shocks[window:] / scale
    if np.std(zvar) == 0 or np.std(zspot) == 0:
        raise ValueError("Constant FX innovations")
    rho = float(np.clip(np.corrcoef(zvar, zspot)[0, 1], -0.999, 0.999))
    params = dict(
        kappa=kappa,
        theta=theta,
        xi=float(np.sqrt(np.mean(zvar**2))),
        v0=variance[-1],
        rho=rho,
        mu=log_drift + theta / 2,
    )
    fit = replace(model, **(params | fixed))
    return (
        fit,
        err,
        {
            "variance_proxy": "trailing_realized",
            "window": window,
            "feller_margin": fit.feller_margin,
        },
    )


def _merton_fit(model, values, dt, fixed):
    """Irregular-step Gaussian mixture likelihood, truncating the Poisson tail."""
    from scipy.special import logsumexp
    from scipy.stats import poisson

    names = [k for k in parameters(model) if k not in fixed]
    if np.any(values <= 0) or len(dt) <= len(names):
        raise ValueError(
            "Need positive FX observations and more returns than parameters"
        )
    growth = np.diff(np.log(values))
    n = np.arange(1 + int(poisson.isf(1e-13, max(100, fixed.get("lam", 0)) * dt.max())))

    def evaluate(x):
        m = replace(model, **(fixed | dict(zip(names, x))))
        drift = (m.mu - m.compensator - m.sigma**2 / 2) * dt
        variance = (dt[:, None] * m.sigma**2 + n * m.sigma_j**2).clip(min=1e-18)
        error = growth[:, None] - drift[:, None] - n * m.mu_j
        logs = poisson.logpmf(n, m.lam * dt[:, None]) - 0.5 * (
            np.log(2 * np.pi * variance) + error**2 / variance
        )
        return m, growth - drift - m.lam * dt * m.mu_j, -logsumexp(logs, axis=1).mean()

    x = []
    if names:
        fit = minimize(
            lambda v: evaluate(v)[2],
            [getattr(model, k) for k in names],
            method="L-BFGS-B",
            bounds=bounds(names).T,
        )
        if not fit.success:
            raise ValueError(fit.message)
        x = fit.x
    m, errors, loss = evaluate(x)
    return m, errors, {"negative_log_likelihood": float(loss)}


def _series_fit(model, values, dt, method, fixed):
    if values.ndim != 1:
        if values.shape[1] != 1:
            raise ValueError("Choose a single tenor for scalar estimation")
        values = values[:, 0]
    x, y = values[:-1], values[1:]
    if isinstance(model, HullWhite1F):
        # An observable rate proxy has its own physical intercept. Only the OU
        # speed and diffusion transfer to the shifted curve.
        proxy = OrnsteinUhlenbeck(model.a, 0.0, model.sigma)
        estimate, errors, info = _series_fit(proxy, values, dt, method, fixed)
        info["proxy_mean"] = estimate.theta
        return replace(model, a=estimate.a, sigma=estimate.sigma), errors, info
    if isinstance(model, MertonJumpDiffusion):
        if method != CalibrationMethod.MLE:
            raise ValueError("Merton requires MLE")
        return _merton_fit(model, values, dt, fixed)
    if isinstance(model, GBM):
        if np.any(values <= 0):
            raise ValueError("FX must be positive")
        growth = np.diff(np.log(values))
        drift = growth.sum() / dt.sum()
        if "mu" in fixed:
            drift = fixed["mu"] - model.sigma**2 / 2
        var = np.mean((growth - drift * dt) ** 2 / dt)
        if "mu" in fixed and "sigma" not in fixed:
            # Profile likelihood in variance with the arithmetic drift constrained.
            c = np.mean((growth - fixed["mu"] * dt) ** 2 / dt)
            var = 2 * c / (1 + np.sqrt(1 + dt.mean() * c))
        sigma = fixed.get("sigma", np.sqrt(var))
        fitted = GBM(fixed.get("mu", drift + sigma**2 / 2), sigma)
        return fitted, growth - (fitted.mu - sigma**2 / 2) * dt, {}
    is_cir = isinstance(model, SquareRoot)
    if not isinstance(model, (OrnsteinUhlenbeck, SquareRoot)):
        raise ValueError(
            "Use covariance or Kalman estimation for latent Gaussian factors"
        )
    if is_cir and np.any(values <= 0):
        raise ValueError("CIR fitting requires strictly positive factor observations")
    if np.ptp(values) == 0:
        raise ValueError("Constant series cannot identify a mean reverting model")
    initial = dict(fixed)
    if isinstance(model, CIR):
        initial.setdefault("x0", values[-1])
    if isinstance(model, Vasicek):
        initial.setdefault("r0", values[-1])
    # Conditional OLS on exact means, also a starting point for likelihood.
    mean_names = [k for k in ("a", "theta") if k not in fixed]
    guesses = {"a": max(0.01, model.a), "theta": values.mean()}

    def build(names, v):
        return replace(model, **(initial | dict(zip(names, v))))

    def residual(v):
        m = build(mean_names, v)
        return y - m.theta - (x - m.theta) * np.exp(-m.a * dt)

    if mean_names:
        lo, hi = bounds(mean_names)
        if is_cir and "theta" in mean_names:
            lo[mean_names.index("theta")] = 1e-9
        fit = least_squares(
            residual, [guesses[k] for k in mean_names], bounds=(lo, hi), gtol=1e-12
        )
        if not fit.success:
            raise ValueError(fit.message)
        initial.update(zip(mean_names, fit.x))
    m = build([], [])
    process = SquareRoot if is_cir else OrnsteinUhlenbeck
    unit = process(m.a, m.theta, 1.0)
    mean, var = unit.moments(x, dt)
    sigma = np.sqrt(np.mean((y - mean) ** 2 / var))
    initial.setdefault("sigma", max(sigma, 1e-7))
    names = [k for k in ("a", "theta", "sigma") if k not in fixed]
    diagnostics = {}
    if method == CalibrationMethod.MLE and names:
        if fixed.get("sigma") == 0:
            raise ValueError("Likelihood estimation requires positive volatility")
        lo, hi = bounds(names)
        if is_cir and "theta" in names:
            lo[names.index("theta")] = 1e-9

        def nll(v):
            m = build(names, v)
            if is_cir:
                scale, df, nc = m.transition_parameters(x, dt)
                likelihood = ncx2.logpdf(y / scale, df, nc) - np.log(scale)
            else:
                mu, var = OrnsteinUhlenbeck(m.a, m.theta, m.sigma).moments(x, dt)
                likelihood = -0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)
            return -likelihood.mean() if np.isfinite(likelihood).all() else 1e30

        opt = minimize(
            nll,
            [initial[k] for k in names],
            bounds=list(zip(lo, hi)),
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-8},
        )
        if not opt.success or opt.fun >= 1e30:
            raise ValueError("Likelihood estimation failed")
        initial.update(zip(names, opt.x))
        diagnostics["log_likelihood"] = -opt.fun * len(dt)
    fitted = build([], [])
    return (
        fitted,
        y - fitted.theta - (x - fitted.theta) * np.exp(-fitted.a * dt),
        diagnostics,
    )


def _kalman(model, centered, dt, loads, noise):
    """Gaussian filter with independent yield measurement errors and stationary prior."""
    speeds = model.speeds
    if np.any(speeds <= 0) or noise <= 0:
        raise ValueError(
            "Stationary Kalman filter needs positive speeds and measurement noise"
        )
    state = np.zeros(len(speeds))
    cov = model.covariance / (speeds[:, None] + speeds)
    states = []
    innovations = []
    nll = 0.0
    transitions = {
        step: (
            np.exp(-step * speeds),
            factor_covariance(speeds, model.covariance, step),
        )
        for step in set(dt)
    }
    measurement = np.eye(len(loads)) * noise**2
    for i, row in enumerate(centered):
        if i:
            decay, q = transitions[dt[i - 1]]
            state = decay * state
            cov = cov * np.outer(decay, decay) + q
        error = row - loads @ state
        cross = cov @ loads.T
        variance = loads @ cross + measurement
        chol = np.linalg.cholesky(variance)
        scaled = np.linalg.solve(chol, error)
        weights = np.linalg.solve(chol, cross.T)
        nll += np.log(chol.diagonal()).sum() + 0.5 * (
            scaled @ scaled + len(row) * np.log(2 * np.pi)
        )
        state = state + weights.T @ scaled
        cov = cov - weights.T @ weights
        states.append(state)
        innovations.append(error)
    return nll, np.array(states), np.array(innovations)


def _panel_fit(model, panel, dt, terms, method, fixed, noise):
    if not isinstance(model, GaussianModel) or panel.ndim != 2:
        raise ValueError("A Gaussian rate model and curve history are required")
    n = len(model.speeds)
    if panel.shape[1] < n or np.any(terms <= 0):
        raise ValueError("Need positive tenors covering every factor")
    names = [
        k for k in parameters(model) if k not in fixed and k not in ("theta", "r0")
    ]

    def candidate(v):
        m = replace(model, **(fixed | dict(zip(names, v))))
        loads = B(m.speeds, terms[:, None]) / terms[:, None]
        return m, loads

    changes = np.diff(panel, axis=0)
    changes -= dt[:, None] * changes.sum(axis=0) / dt.sum()
    sample = changes.T @ changes / dt.sum()
    if not sample.any():
        raise ValueError("No variation in yield changes")
    if (
        names
        and len(terms) * (len(terms) + 1) // 2 < len(names)
        and method == CalibrationMethod.COVARIANCE
    ):
        raise ValueError("Too few distinct tenors for free covariance parameters")

    def objective(v):
        m, loads = candidate(v)
        return (loads @ m.covariance @ loads.T - sample).ravel() * 1e6

    start = np.array([parameters(model)[k] for k in names])
    diagnostics = {"sample_covariance": sample, "tenors": terms}
    if names:
        lo, hi = bounds(names)
        start = np.clip(start, lo, hi)
        fit = least_squares(
            objective, start, bounds=(lo, hi), x_scale="jac", max_nfev=1500
        )
        if not fit.success:
            raise ValueError(fit.message)
        start = fit.x
        diagnostics["jacobian_rank"] = np.linalg.matrix_rank(fit.jac)
    if method == CalibrationMethod.COVARIANCE:
        fitted, loads = candidate(start)
        errors = loads @ fitted.covariance @ loads.T - sample
        diagnostics["model_covariance"] = errors + sample
    else:
        centered = panel - panel.mean(axis=0)

        def filter_at(v):
            m, loads = candidate(v)
            return _kalman(m, centered, dt, loads, noise)

        if names:
            opt = minimize(
                lambda v: filter_at(v)[0] / len(panel),
                start,
                method="L-BFGS-B",
                bounds=list(zip(lo, hi)),
                options={"maxls": 50},
            )
            if not opt.success:
                raise ValueError(opt.message)
            start = opt.x
        fitted, _ = candidate(start)
        loss, states, errors = filter_at(start)
        diagnostics.update(
            log_likelihood=-loss,
            filtered_states=states,
            measurement_noise=noise,
            intercept=panel.mean(axis=0),
        )
    if names:
        diagnostics["at_bounds"] = [
            name
            for name, x, lower, upper in zip(names, start, lo, hi)
            if np.isclose(x, lower) or np.isclose(x, upper)
        ]
    return fitted, errors, diagnostics


class HistoricalCalibrator:
    def __init__(self, method=CalibrationMethod.MLE, *, measurement_noise=0.0001):
        self.method = CalibrationMethod(method)
        self.measurement_noise = measurement_noise

    def calibrate(self, model, history, *, tenors=None, fixed=None, as_of=date.max):
        """Estimate from dated scalars, observed fixings or a CurveHistory.

        Scalar CIR++ observations must be the positive factor after removing its shift.
        """
        fixed = dict(fixed or {})
        check_fixed(model, fixed)
        dates, values, dt, tenors = _observations(history, tenors, as_of)
        if self.method == CalibrationMethod.REALIZED:
            if not isinstance(model, HestonFX):
                raise TypeError("Realized variance estimation requires HestonFX")
            fitted, errors, diagnostics = _realized_heston(model, values, dt, fixed)
        elif self.method in (CalibrationMethod.OLS, CalibrationMethod.MLE):
            fitted, errors, diagnostics = _series_fit(
                model, values, dt, self.method, fixed
            )
        else:
            if not isinstance(history, CurveHistory):
                raise TypeError("Expected CurveHistory")
            terms = np.array(
                [(maturity(dates[-1], t) - dates[-1]).days / DAY_BASE for t in tenors]
            )
            if len(np.unique(terms)) != len(terms):
                raise ValueError("Repeated tenors")
            if isinstance(model, Vasicek):
                fixed.setdefault("theta", model.theta)
                fixed.setdefault("r0", model.r0)
            fitted, errors, diagnostics = _panel_fit(
                model, values, dt, terms, self.method, fixed, self.measurement_noise
            )
        sources = {
            k: ParameterSource.FIXED if k in fixed else ParameterSource.HISTORICAL
            for k in parameters(model)
        }
        diagnostics["observations"] = len(dates)
        return CalibrationResult(
            fitted,
            "P",
            self.method,
            sources,
            dates[-1],
            (dates[0], dates[-1]),
            errors,
            diagnostics,
        )
