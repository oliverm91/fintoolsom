from datetime import date, timedelta

from dateutil.relativedelta import relativedelta
import numpy as np
import pytest

from fintoolsom.dates import next_cpi_publication_date, last_known_uf_date
from fintoolsom.calibration import FXOption, MarketCalibrator, estimate_correlation
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    MarketHistory,
    VolatilitySurface,
    OvernightInterestPriceIndex,
    OvernightRateIndex,
    OvernightInterestPriceHistory,
    UFConvention,
)
from fintoolsom.market.uf import extend_with_cpi
from fintoolsom.models import (
    GBM,
    G2PlusPlus,
    CIRPlusPlus,
    HullWhite1F,
    GaussianSpreadModel,
    InflationModel,
)
from fintoolsom.rates import PillarCurve, InterpolationMethod
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import ModelSet, MarketSimulator
from tests.factories.quote_factory import built_market, load_quotes
from fintoolsom.derivatives.calculator import Calculator
from fintoolsom.market import IRSQuote

ICP = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)
USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
UFCLP = CurrencyPair(Currency.CLF, Currency.CLP)
T = date(2025, 1, 2)
END = T + timedelta(days=365)


def flat(rate):
    dates = [T + timedelta(days=365 * i) for i in [1, 2, 5]]
    return PillarCurve.from_dfs(
        T,
        dates,
        np.exp(-np.array([1.0, 2.0, 5.0]) * rate),
        InterpolationMethod.PiecewiseConstant,
    )


@pytest.fixture
def market():
    market = Market(
        T,
        risk_free_index=ICP,
        curves={ICP: flat(0.06), SOFR: flat(0.04), Currency.USD: flat(0.035)},
    )
    market.add_index(OvernightInterestPriceHistory(ICP, {T: 100}))
    market.add_fx_rate(T, FX_Rate(USDCLP, 950))
    return market


def models():
    return (
        ModelSet()
        .add_curve(ICP, G2PlusPlus())
        .add_curve(SOFR, HullWhite1F(sigma=0.03))
        .add_derived_curve(
            Currency.USD, SOFR, AdditiveSpread(), GaussianSpreadModel(sigma=0.02)
        )
        .add_fx(USDCLP, GBM(0.1, 0.15))
    )


def test_model_set_transforms_and_checks(market):
    spec = models()
    spread = spec.extract(market)
    assert spread[Currency.USD].get_df(END) == pytest.approx(np.exp(0.005))
    recovered = spec.reconstruct(spread)
    assert recovered[Currency.USD].get_df(END) == pytest.approx(np.exp(-0.035))
    assert spec.drivers == (
        (ICP, 0),
        (ICP, 1),
        (SOFR, 0),
        (Currency.USD, 0),
        (USDCLP, 0),
    )
    with pytest.raises(ValueError, match="rho"):
        spec.set_correlation(np.eye(5))
    mat = spec.correlation
    mat[2, 3] = mat[3, 2] = 1.1
    with pytest.raises(ValueError, match="positive semidefinite"):
        spec.set_correlation(mat)
    cycle = ModelSet()
    cycle.add_derived_curve(ICP, SOFR, AdditiveSpread(), HullWhite1F())
    cycle.add_derived_curve(SOFR, ICP, AdditiveSpread(), HullWhite1F())
    with pytest.raises(ValueError, match="cycle"):
        cycle.extract(market)


def test_rebootstrap_scenario_quotes_reprices_swap():
    market, quotes = built_market()
    history = MarketHistory.from_markets({market.t: market}, {market.t: quotes})
    assert len(history.as_of(market.t).quotes_history[market.t]) == 73
    day = market.t + timedelta(days=1)
    paths = MarketSimulator(models()).simulate(
        history.get_market(market.t), [day], seed=234
    )
    new_quotes = load_quotes(day)
    scenario = paths.rebootstrap(day, new_quotes)
    swap = next(q.get_instrument() for q in new_quotes if isinstance(q, IRSQuote))
    assert abs(Calculator.valuate(swap, scenario, Currency.CLP)) < 0.001


def test_correlations_align_and_keep_model_blocks(market):
    spec = models()
    dates = [T + timedelta(days=i * 7) for i in range(1, 28)]
    paths = MarketSimulator(spec).simulate(market, dates, seed=5)
    history = MarketHistory.from_markets(paths.get_markets())
    estimated = estimate_correlation(
        spec, history.as_of(dates[-2]), [0.25, 1, 2, 4], collateral=ICP
    )
    assert estimated.shape == (5, 5)
    assert estimated[0, 1] == pytest.approx(-0.5)
    assert np.min(np.linalg.eigvalsh(estimated)) >= -1e-10
    spec.set_correlation(estimated)


def test_fx_surface_to_option_fit(market):
    market.volatility_surfaces[USDCLP] = VolatilitySurface(
        [30, 90],
        [25, "atm", 75],
        [[0.16, 0.15, 0.155], [0.17, 0.16, 0.165]],
        market.curves[Currency.USD],
    )
    history = MarketHistory({T: market})
    smile = history.get_volatility_surface_history(USDCLP)[T]
    assert smile.get_volatility(0.0, 30) == pytest.approx(0.15)
    option = FXOption.from_market(history.get_market(T), USDCLP, T + timedelta(days=30))
    fit = MarketCalibrator().calibrate(GBM(), instruments=[option])
    assert fit.model.sigma == pytest.approx(0.15)


def test_domestic_and_foreign_martingales_and_spot_lag(market):
    spec = models()
    mat = spec.correlation
    mat[2, 3] = mat[3, 2] = 0.55
    mat[2, 4] = mat[4, 2] = 0.65
    mat[3, 4] = mat[4, 3] = 0.60
    spec.set_correlation(mat)
    end = T + timedelta(days=365 * 3)
    simulation = MarketSimulator(spec).simulate(market, [END, end], 60000, seed=7)
    discount = simulation.discounts[ICP][end]
    cash = simulation.cash_fx[USDCLP][end]

    def check(sample, expected):
        assert sample.mean() == pytest.approx(
            expected, abs=4 * sample.std() / np.sqrt(len(sample))
        )

    check(discount, market.get_discount_curve(Currency.CLP).get_df(end))
    check(
        discount * cash,
        market.get_cash_fx_rate(USDCLP).value
        * market.get_discount_curve(Currency.USD).get_df(end),
    )
    scenario = simulation.get_market(end, 5)
    assert scenario.get_cash_fx_rate(USDCLP).value == pytest.approx(cash[5])
    assert scenario.get_index("ICP").get_value(end) == pytest.approx(100 / discount[5])
    assert (
        scenario.get_fx_rate(END, USDCLP).value
        == simulation.get_market(END, 5).get_fx_rate(END, USDCLP).value
    )
    assert market.get_fx_known_until(USDCLP) == T
    assert market.get_index("ICP").values == {T: 100}


def test_unmodeled_curves_roll_and_P_uses_physical_drift(market):
    sim = MarketSimulator(ModelSet().add_fx(USDCLP, GBM(mu=0.1, sigma=0)))
    p = sim.simulate(market, [END], measure="P", seed=4)
    q = sim.simulate(market, [END], seed=4)
    assert p.cash_fx[USDCLP][END][0] == pytest.approx(
        market.get_cash_fx_rate(USDCLP).value * np.exp(0.1)
    )
    assert q.cash_fx[USDCLP][END][0] == pytest.approx(
        market.get_future_fx_rate(END, USDCLP).value
    )
    assert q.get_market(END).curves[ICP].get_df(
        END + timedelta(days=365)
    ) == pytest.approx(np.exp(-0.06))


def test_cir_independent_paths_and_reproducibility(market):
    simulator = MarketSimulator(ModelSet().add_curve(ICP, CIRPlusPlus()))
    a = simulator.simulate(market, [END], 50, seed=123)
    b = simulator.simulate(market, [END], 50, seed=123)
    np.testing.assert_array_equal(a.states[END], b.states[END])
    assert np.all(a.states[END] >= 0)
    assert a.get_market(END).curves[ICP].get_df(END) == pytest.approx(1.0)


def test_cpi_releases_preserve_published_levels_and_future_forwards(market):
    market.set_curve(Currency.CLF, flat(0.02))
    anchor = last_known_uf_date(T)
    base = anchor - relativedelta(months=1)
    levels = extend_with_cpi({base: 40000}, 0.003)
    for d, u in levels.items():
        market.add_fx_rate(d, FX_Rate(UFCLP, u))
    pub = next_cpi_publication_date(T)
    before = pub - timedelta(days=1)
    end = last_known_uf_date(pub)
    later = end + relativedelta(months=1)
    spec = (
        ModelSet()
        .add_curve(ICP, HullWhite1F(sigma=0))
        .add_inflation(ICP, InflationModel())
    )
    paths = MarketSimulator(spec).simulate(market, [before, pub, end, later], seed=1)
    assert paths.get_market(before).get_fx_known_until(UFCLP) == anchor
    at_release = paths.get_market(pub)
    assert at_release.get_fx_known_until(UFCLP) == end
    assert at_release.get_fx_rate(anchor, UFCLP).value == levels[anchor]
    target = market.get_future_fx_rate(end, UFCLP).value
    assert at_release.get_fx_rate(end, UFCLP).value == round(target, 2)
    cpi = round(target, 2) / levels[anchor] - 1
    d = anchor + timedelta(days=8)
    assert at_release.get_fx_rate(d, UFCLP).value == UFConvention.reajuste(
        levels[anchor], cpi, 8, (end - anchor).days
    )
    assert at_release.get_future_fx_rate(later, UFCLP).value == pytest.approx(
        market.get_future_fx_rate(later, UFCLP).value
    )
    assert paths.get_market(later).get_fx_rate(later, UFCLP).value == round(
        market.get_future_fx_rate(later, UFCLP).value, 2
    )
    assert market.get_fx_known_until(UFCLP) == anchor


def test_cpi_trend_is_monthly():
    start = date(2021, 2, 9)
    levels = {start: 30000}
    for i in range(36):
        levels = extend_with_cpi(levels, 0.006 if i % 12 == 0 else 0.002)
    model = InflationModel.from_history(levels)
    assert model.annual_mean == pytest.approx(
        np.log(1.006) + 11 * np.log(1.002), abs=2e-6
    )
    assert model.seasonality[0] > 0.003
    assert model.surprise_sigma < 1e-6
