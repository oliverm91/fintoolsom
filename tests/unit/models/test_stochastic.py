from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from fintoolsom.models import (
    CIR,
    CIRPlusPlus,
    GBM,
    G2PlusPlus,
    HullWhite1F,
    OrnsteinUhlenbeck,
    SquareRoot,
    Vasicek,
)
from fintoolsom.models.processes import B, joint_covariance
from fintoolsom.calibration import (
    BondOption,
    CapFloor,
    FXOption,
    Swaption,
    MarketCalibrator,
)
from fintoolsom.rates import PillarCurve, InterpolationMethod


@pytest.fixture
def curve():
    day = date(2025, 1, 2)
    return PillarCurve.from_dfs(
        day,
        [day + timedelta(days=i * 365) for i in [1, 5, 15]],
        [0.95, 0.81, 0.53],
        InterpolationMethod.PiecewiseConstant,
    )


@pytest.mark.parametrize(
    "process,x",
    [(GBM(0.05, 0.2), 950), (SquareRoot(), 0.05), (OrnsteinUhlenbeck(), -0.02)],
)
def test_transition_moments(process, x):
    expected, var = process.moments(x, 0.75)
    sample = process.transition(np.full(60000, x), 0.75, np.random.default_rng(5))
    assert np.mean(sample) == pytest.approx(
        expected, abs=4 * np.sqrt(var / len(sample))
    )
    assert np.var(sample) == pytest.approx(var, rel=0.025)
    with pytest.raises(ValueError):
        process.transition(x, -1, np.random.default_rng(1))


@pytest.mark.parametrize("model", [HullWhite1F(), G2PlusPlus(), CIRPlusPlus()])
def test_shift_matches_arbitrary_curve_and_state(model, curve):
    fitted = model.fit_curve(curve)
    dates = [curve.curve_date + timedelta(days=k) for k in [0, 1, 91, 365, 1234, 4000]]
    initial = fitted.get_curve(curve.curve_date, fitted.initial_state)
    np.testing.assert_allclose(initial.get_dfs(dates), curve.get_dfs(dates), atol=1e-12)
    next_day = dates[2]
    conditional = fitted.get_curve(next_day, fitted.initial_state)
    assert conditional.get_df(next_day) == pytest.approx(1.0)
    aged = conditional.get_aged_curve(dates[3])
    assert aged.get_df(dates[-1]) == pytest.approx(
        conditional.get_df_fwd(dates[3], dates[-1])
    )
    assert aged.parallel_bump_bps(10).get_df(dates[-1]) < aged.get_df(dates[-1])
    assert model.curve is None
    with pytest.raises(ValueError):
        model.get_df(1)


@pytest.mark.parametrize(
    "model", [Vasicek(), HullWhite1F(a=0), G2PlusPlus(), CIR(), CIRPlusPlus()]
)
def test_options_parity_and_single_payment_decomposition(model, curve):
    if model.shifted:
        model = model.fit_curve(curve)
    p, q = model.get_df(1), model.get_df(2)
    c = model.bond_option(1, 2, 0.95)
    put = model.bond_option(1, 2, 0.95, False)
    assert min(c, put) > 0
    assert c - put == pytest.approx(q - 0.95 * p)
    cap = CapFloor((1, 2), 0.05, 0)
    assert cap.value(model) - replace(cap, is_cap=False).value(model) == pytest.approx(
        p - 1.05 * q
    )
    sw = Swaption((1, 2), 0.05, 0)
    assert sw.value(model) == pytest.approx(cap.value(model), abs=2e-8)
    sw = Swaption((1, 2, 3, 4), 0.04, 0)
    assert sw.value(model) - replace(sw, payer=False).value(model) == pytest.approx(
        p - model.get_df(4) - 0.04 * sum(model.get_df([2, 3, 4]))
    )


def test_joint_gaussian_zero_speed_and_g2_limit(curve):
    np.testing.assert_allclose(
        joint_covariance([0], np.eye(1), 2), [[2, 2], [2, 8 / 3]]
    )
    np.testing.assert_allclose(B(0, [0, 1]), [0, 1])
    one = HullWhite1F(curve=curve)
    two = G2PlusPlus(eta=0, curve=curve)
    assert one.bond_option(2, 6, 0.85) == pytest.approx(two.bond_option(2, 6, 0.85))
    _, integral = two.transition_with_integral(
        np.zeros((60000, 2)), 0, 4, np.random.default_rng(1)
    )
    assert np.mean(np.exp(-integral)) == pytest.approx(two.get_df(4), abs=0.001)


def test_market_fit_recovers_dynamics_and_reports_sources(curve):
    targets = [
        BondOption(1, 3, 0.91, 0),
        CapFloor((1, 2, 3), 0.05, 0),
        Swaption((2, 3, 4, 5), 0.04, 0),
    ]
    actual = HullWhite1F(a=0.36, sigma=0.019, curve=curve)
    instruments = [replace(q, price=q.value(actual)) for q in targets]
    fit = MarketCalibrator().calibrate(HullWhite1F(), curve, instruments)
    assert fit.model.sigma == pytest.approx(0.019)
    assert fit.model.a == pytest.approx(0.36)
    assert fit.parameter_sources == {
        "sigma": "market",
        "a": "market",
        "shift": "market",
    }
    assert np.max(np.abs(fit.errors)) < 1e-10
    with pytest.raises(ValueError, match="Too few"):
        MarketCalibrator().calibrate(HullWhite1F(), curve, instruments[:1])
    anchored = MarketCalibrator().calibrate(HullWhite1F(), curve)
    assert anchored.parameter_sources["a"] == "fixed"


def test_fx_vol_fit():
    instrument = FXOption(1, 980, 985, 0.95, 0)
    quote = replace(instrument, price=instrument.value(GBM(sigma=0.153)))
    fit = MarketCalibrator().calibrate(GBM(), instruments=[quote])
    assert fit.model.sigma == pytest.approx(0.153)
    assert fit.parameter_sources["carry"] == "market"


def test_cir_limits_and_constraints():
    model = CIR(sigma=0, theta=0.05, x0=0.05)
    assert model.get_df(3) == pytest.approx(np.exp(-0.15))
    x = CIR(sigma=0.3).transition(np.full(5000, 0.001), 1, np.random.default_rng(2))
    assert np.all(x >= 0)
    for cls, kwargs in [
        (G2PlusPlus, {"rho": 1.1}),
        (CIR, {"x0": -1}),
        (GBM, {"sigma": -0.1}),
    ]:
        with pytest.raises(ValueError):
            cls(**kwargs)
