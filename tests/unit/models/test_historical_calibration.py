from datetime import date, timedelta
from dataclasses import replace

import numpy as np
import pytest

from fintoolsom.models import (
    CIR,
    GBM,
    OrnsteinUhlenbeck,
    HullWhite1F,
    Vasicek,
    G2PlusPlus,
)
from fintoolsom.models.processes import B
from fintoolsom.calibration import HistoricalCalibrator, HybridCalibrator, BondOption
from fintoolsom.market import (
    CurveHistory,
    OvernightInterestPriceHistory,
    OvernightInterestPriceIndex,
    Currency,
)
from fintoolsom.rates import PillarCurve, InterpolationMethod


T = date(2020, 1, 1)
TENORS = np.array([1.0, 2.0, 3.0, 5.0, 7.0])


def panel():
    rng = np.random.default_rng(17)
    x = 0
    curves = {}
    for i in range(150):
        x = OrnsteinUhlenbeck(a=0.35, sigma=0.015).transition(x, 7 / 365, rng)
        rates = 0.04 + B(0.35, TENORS) / TENORS * x + rng.normal(0, 1e-5, len(TENORS))
        t = T + timedelta(days=i * 7)
        curves[t] = PillarCurve.from_dfs(
            t,
            [t + timedelta(days=365 * int(j)) for j in TENORS],
            np.exp(-rates * TENORS),
            InterpolationMethod.PiecewiseConstant,
            precalculate=False,
        )
    return CurveHistory(curves)


def sample(model, x):
    rng = np.random.default_rng(123)
    history = {}
    for i in range(600):
        t = T + timedelta(days=i * 14)
        x = model.transition(x, 14 / 365, rng)
        history[t] = x
    return history


def test_icp_levels_become_dated_rates_without_interpolated_gaps():
    index = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
    dates = [T + timedelta(days=i * 7) for i in range(31)]
    rates = 0.04 + 0.002 * np.sin(np.arange(30))
    levels = np.r_[100, 100 * np.cumprod(1 + rates * 7 / 360)]
    history = OvernightInterestPriceHistory(index, dict(zip(dates, levels)))
    fitted = HistoricalCalibrator("ols").calibrate(
        HullWhite1F(), history, fixed={"a": 0.5}
    )
    control = HistoricalCalibrator("ols").calibrate(
        HullWhite1F(), dict(zip(dates[1:], rates)), fixed={"a": 0.5}
    )
    assert fitted.diagnostics["observations"] == 30
    assert fitted.model.sigma == pytest.approx(control.model.sigma)
    assert fitted.diagnostics["proxy_mean"] == pytest.approx(
        control.diagnostics["proxy_mean"]
    )


def test_hybrid_refits_unshifted_discount_curve_and_enforces_implicit_cutoff():
    curves = panel()
    d = curves.dates[-4]
    result = HybridCalibrator().calibrate(Vasicek(), curves, curves[d], tenors=TENORS)
    assert result.parameter_sources["r0"] == "market"
    assert result.parameter_sources["theta"] == "market"
    assert result.parameter_sources["sigma"] == "historical"
    assert len(result.errors) == len(TENORS)
    anchored = HybridCalibrator().calibrate(
        HullWhite1F(curve=curves[d]), curves, tenors=TENORS
    )
    assert anchored.historical_period[1] == d


@pytest.mark.parametrize("method", ["ols", "mle"])
@pytest.mark.parametrize(
    "model,process", [(Vasicek(), OrnsteinUhlenbeck(theta=0.04)), (CIR(), CIR())]
)
def test_scalar_fits(method, model, process):
    history = sample(process, 0.04)
    result = HistoricalCalibrator(method).calibrate(
        model, history, fixed={"a": process.a}
    )
    assert result.model.sigma == pytest.approx(process.sigma, rel=0.08)
    assert result.parameter_sources["a"] == "fixed"
    assert result.measure == "P"
    assert result.historical_period == (T, max(history))
    assert result.errors.shape == (599,)


def test_gbm_cutoff_and_drift():
    history = sample(GBM(0.04, 0.15), 900.0)
    t = max(history)
    history[t + timedelta(days=1)] = 0
    result = HybridCalibrator().calibrate(GBM(), history, as_of=t)
    assert result.model.sigma == pytest.approx(0.15, rel=0.06)
    assert result.parameter_sources["carry"] == "market"
    assert result.parameter_sources["sigma"] == "historical"
    with pytest.raises(ValueError, match="positive"):
        HistoricalCalibrator().calibrate(GBM(), history)


@pytest.mark.parametrize("method", ["covariance", "kalman"])
def test_panel_and_hybrid_anchoring(method):
    curves = panel()
    t = curves.dates[-3]
    fitted = HybridCalibrator(method, measurement_noise=0.00001).calibrate(
        HullWhite1F(), curves, curves[t], tenors=TENORS
    )
    assert fitted.calibration_date == fitted.historical_period[1] == t
    assert fitted.model.a == pytest.approx(0.35, abs=0.02)
    assert fitted.model.sigma == pytest.approx(0.015, rel=0.18)
    assert fitted.model.get_df(2) == pytest.approx(
        curves[t].get_df(t + timedelta(days=730))
    )
    assert fitted.parameter_sources == {
        "a": "historical",
        "sigma": "historical",
        "shift": "market",
    }
    history = fitted.diagnostics["historical"]
    if method == "kalman":
        assert history.diagnostics["filtered_states"].shape == (148, 1)
    else:
        assert history.errors.shape == (5, 5)


def test_partial_market_fit_regularization_and_two_factors():
    curves = panel()
    t = curves.dates[-1]
    target = HullWhite1F(a=0.35, sigma=0.02, curve=curves[t])
    option = BondOption(1, 4, 0.9, 0)
    quote = replace(option, price=option.value(target))
    fitted = HybridCalibrator().calibrate(
        HullWhite1F(),
        curves,
        curves[t],
        tenors=TENORS,
        fixed={"a": 0.35},
        market_parameters=["sigma"],
        instruments=[quote],
        regularization={"sigma": 0.1},
    )
    assert 0.015 < fitted.model.sigma < 0.02
    assert fitted.parameter_sources["sigma"] == "regularized"
    result = HistoricalCalibrator("kalman").calibrate(
        G2PlusPlus(),
        curves,
        tenors=TENORS,
        fixed={"a": 0.35, "b": 1.5, "sigma": 0.015, "eta": 0.001, "rho": 0},
    )
    assert result.diagnostics["filtered_states"].shape == (150, 2)
