from dataclasses import replace
from datetime import timedelta
import numpy as np
import pytest
from fintoolsom.models import GBM, HestonFX, MertonJumpDiffusion, HullWhite1F
from fintoolsom.calibration import (
    FXOption,
    MarketCalibrator,
    HistoricalCalibrator,
    HybridCalibrator,
)
from fintoolsom.market import Currency, VolatilitySurface
from fintoolsom.simulation import MarketSimulator, ModelSet
from tests.integration.test_market_simulation import (
    market as market,
    T,
    END,
    USDCLP,
    ICP,
)


@pytest.mark.parametrize(
    "fx",
    [
        HestonFX(),
        HestonFX(xi=0.75, kappa=0.5),
        MertonJumpDiffusion(),
        MertonJumpDiffusion(lam=0),
    ],
)
def test_option_calibration_and_monte_carlo(market, fx):
    dom, foreign = HullWhite1F(sigma=0.02), HullWhite1F(sigma=0.015)
    spec = (
        ModelSet()
        .add_curve(ICP, dom)
        .add_curve(Currency.USD, foreign)
        .add_fx(USDCLP, fx)
    )
    corr = spec.correlation
    if isinstance(fx, MertonJumpDiffusion):
        corr[0, 2] = corr[2, 0] = 0.4
        corr[1, 2] = corr[2, 1] = -0.25
    spec.set_correlation(corr)
    sim = MarketSimulator(spec).simulate(market, [END], 30000, seed=55)
    if isinstance(fx, HestonFX):
        assert (sim.states[END][:, -1] >= 0).all()
        assert sim.drivers[-1] == (USDCLP, 1)
    f = market.get_future_fx_rate(END, USDCLP).value
    df = market.get_df(Currency.CLP, END)
    targets = []
    for strike in [900, 950, 1000]:
        template = FXOption(1.0, strike, f, df, 0.0).with_rates(dom, foreign, corr)
        pv = template.value(fx)
        put = replace(template, is_call=False).value(fx)
        assert pv - put == pytest.approx(df * (f - strike))
        pay = sim.discounts[ICP][END] * np.maximum(
            sim.cash_fx[USDCLP][END] - strike, 0.0
        )
        assert abs(pv - pay.mean()) < 4.5 * pay.std() / np.sqrt(len(pay))
        targets.append(replace(template, price=pv))
    key = "v0" if isinstance(fx, HestonFX) else "sigma"
    fit = MarketCalibrator().calibrate(
        replace(fx, **{key: getattr(fx, key) * 1.1}),
        instruments=targets,
        market_parameters=[key],
    )
    assert getattr(fit.model, key) == pytest.approx(getattr(fx, key), abs=1e-8)


def test_vol_limit_surface_and_smile(market):
    fx = HestonFX(xi=0.0)
    q = FXOption(0.5, 950, 970, 0.98, 0)
    assert q.value(fx) == pytest.approx(q.value(GBM(sigma=0.15)))
    assert fx.characteristic_function(-1j, 0.5) == 1.0
    assert HestonFX().characteristic_function(0.0, 1.0) == 1.0
    market.volatility_surfaces[USDCLP] = VolatilitySurface(
        [30, 90],
        [25, "atm", 75],
        [[0.16, 0.15, 0.155], [0.17, 0.16, 0.165]],
        market.curves[Currency.USD],
    )
    targets = FXOption.smile_from_market(market, USDCLP, [T + timedelta(days=30)])
    np.testing.assert_allclose([q.implied_vol for q in targets], [0.16, 0.15, 0.155])
    with pytest.raises(ValueError):
        HestonFX(rho=1)
    with pytest.raises(ValueError):
        MertonJumpDiffusion(lam=-1)


def test_correlated_heston(market):
    fx = HestonFX()
    dom, foreign = HullWhite1F(), HullWhite1F()
    spec = (
        ModelSet()
        .add_curve(ICP, dom)
        .add_curve(Currency.USD, foreign)
        .add_fx(USDCLP, fx)
    )
    corr = spec.correlation
    corr[2, 1] = corr[1, 2] = 0.35
    corr[0, 3] = corr[3, 0] = 0.15
    spec.set_correlation(corr)
    sim = MarketSimulator(spec).simulate(market, [END], 10000, seed=4, max_step_days=10)
    payoff = sim.discounts[ICP][END] * sim.cash_fx[USDCLP][END]
    expected = market.get_cash_fx_rate(USDCLP).value * market.get_df(Currency.USD, END)
    assert abs(payoff.mean() - expected) < 4 * payoff.std() / 100
    with pytest.raises(ValueError, match="independent"):
        FXOption(1.0, 950, 970, 0.96, 0.0).with_rates(dom, foreign, corr).value(fx)


def test_merton_physical_and_hybrid():
    model = MertonJumpDiffusion(0.06, 0.12, 6.0, 0.04, 0.07)
    rng = np.random.default_rng(92)
    factors = model.transition(np.ones(1300), 1 / 365, rng)
    series = {T + timedelta(days=i): v for i, v in enumerate(900 * np.cumprod(factors))}
    fixed = {"mu": 0.06, "lam": 6.0, "mu_j": 0.04, "sigma_j": 0.07}
    estimate = HistoricalCalibrator().calibrate(model, series, fixed=fixed)
    assert estimate.model.sigma == pytest.approx(0.12, abs=0.012)
    target = FXOption(1.0, 900, 940, 0.95, 0.0)
    truth = replace(model, sigma=0.15)
    result = HybridCalibrator().calibrate(
        model,
        series,
        fixed=fixed,
        instruments=[replace(target, price=target.value(truth))],
        market_parameters=["sigma"],
    )
    assert result.model.sigma == pytest.approx(0.15)
    assert result.diagnostics["historical"].measure == "P"


@pytest.mark.parametrize("model", [GBM(sigma=0.2), HestonFX(), MertonJumpDiffusion()])
def test_conditional_smiles_and_sticky_strike(market, model):
    market.volatility_surfaces[USDCLP] = VolatilitySurface(
        [30, 90], [25, "atm", 75], [[0.16] * 3, [0.17] * 3], market.curves[Currency.USD]
    )
    day = T + timedelta(days=31)
    spec = ModelSet().add_fx(USDCLP, model)
    sim = MarketSimulator(spec).simulate(market, [day], 3, seed=91)
    strike = sim.get_market(day, fx_policy="sticky_strike").get_volatility_surface(
        USDCLP
    )
    np.testing.assert_allclose(
        strike.vols, market.volatility_surfaces[USDCLP].vols, atol=1e-7
    )
    surface = sim.get_market(day, fx_policy="model").get_volatility_surface(USDCLP)
    assert (surface.vols > 0).all()
    test = (
        replace(model, v0=sim.states[day][0, 1])
        if isinstance(model, HestonFX)
        else model
    )
    q = FXOption(30 / 365, 1.0, 1.0, 1.0, 0.0)
    assert q.implied_vol_from_price(q.value(test)) == pytest.approx(
        surface.get_volatility(0.0, 30)
    )
    if isinstance(model, HestonFX):
        assert (
            surface.vols[0, 1]
            != sim.get_market(day, 1, fx_policy="model")
            .get_volatility_surface(USDCLP)
            .vols[0, 1]
        )


def test_heston_historical_prior_and_measure_override(market):
    growth = np.random.default_rng(193).normal(0, 0.01, 360)
    series = {
        T + timedelta(days=i): v for i, v in enumerate(900 * np.exp(np.cumsum(growth)))
    }
    historical = HistoricalCalibrator("realized").calibrate(
        HestonFX(), series, fixed={"rho": -0.5}
    )
    assert historical.diagnostics["variance_proxy"] == "trailing_realized"
    assert historical.model.v0 > 0 and historical.model.theta > 0
    hybrid = HybridCalibrator().calibrate(HestonFX(), series, fixed={"rho": -0.5})
    assert hybrid.model == historical.model
    q = HestonFX()
    spec = ModelSet().add_fx(USDCLP, q).set_physical_fx(USDCLP, historical.model)
    assert spec.fx[USDCLP] == q
    with pytest.raises(ValueError):
        spec.set_physical_fx(USDCLP, HestonFX(rho=0.2))
    with pytest.raises(TypeError):
        spec.set_physical_fx(USDCLP, GBM())
    sim = MarketSimulator(spec).simulate(market, [END], 8, measure="P", seed=44)
    assert np.isfinite(sim.states[END]).all()
