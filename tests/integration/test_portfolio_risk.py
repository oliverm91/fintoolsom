from datetime import timedelta
import numpy as np
import pytest
from fintoolsom.credit import (
    CDS,
    CDSQuote,
    CreditRating,
    RatingScale,
    SurvivalCurve,
    TransitionMatrix,
    build_survival_curve,
    cds_cs01,
    proxy_curve,
    survival_curve_from_z_spread,
    wrong_way_risk,
)
from fintoolsom.derivatives import Forward, NDF, Calculator, Call
from fintoolsom.fixedIncome import Coupon, Coupons, InternationalBond, CLBond
from fintoolsom.market import (
    CurveKey,
    MarketHistory,
    Currency,
    FX_Rate,
    VolatilitySurface,
)
from fintoolsom.models import GaussianSpreadModel, HullWhite1F, InflationModel
from fintoolsom.portfolio import BondPosition, Portfolio, Position
from fintoolsom.rates import ICP_CONVENTION
from fintoolsom.risk import (
    CSA,
    NettingSet,
    ExposureCalculator,
    Counterparty,
    ExposureProfile,
    CollateralSimulator,
    XVACalculator,
    StressScenario,
    tail_risk,
    stress_test,
    portfolio_risk,
)
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import MarketSimulator, ModelSet, SimulationGrid
from tests.integration.test_market_simulation import (
    market as market,
    flat,
    ICP,
    T,
    END,
    USDCLP,
    UFCLP,
    extend_with_cpi,
    last_known_uf_date,
    relativedelta,
    models,
)

CLP = Currency.CLP
UF = Currency.CLF
D = T + timedelta(days=30)


def bond(currency="clp", cls=InternationalBond):
    return cls(
        Coupons(
            [
                Coupon(0, 3, 100, T, D, ICP_CONVENTION),
                Coupon(100, 5, 100, D, END, ICP_CONVENTION),
            ]
        ),
        currency,
        1000,
    )


def test_named_curves_after_cpi_and_nested_gaussian_spreads(market):
    real, issuer = CurveKey("BTU", UF), CurveKey("Issuer", UF)
    for key, r in [(real, 0.025), (issuer, 0.035), (UF, 0.02)]:
        market.set_curve(key, flat(r))
    base = last_known_uf_date(T) - relativedelta(months=1)
    for d, u in extend_with_cpi({base: 40000}, 0.003).items():
        market.add_fx_rate(d, FX_Rate(UFCLP, u))
    spec = (
        ModelSet()
        .add_curve(ICP, HullWhite1F())
        .add_inflation(
            ICP,
            InflationModel(
                expectations=GaussianSpreadModel(sigma=0.01), surprise_sigma=0.002
            ),
        )
        .add_derived_curve(
            issuer, real, AdditiveSpread(), GaussianSpreadModel(sigma=0.01)
        )
        .add_derived_curve(real, UF, AdditiveSpread(), GaussianSpreadModel(sigma=0))
    )
    h = MarketHistory({T: market})
    assert spec.extract_history(h, ICP)[issuer][T].get_df(END) == pytest.approx(
        np.exp(-0.01)
    )
    assert h.get_market(T).age(D).curves[issuer].get_df(END) == pytest.approx(
        flat(0.035).get_df(END) / flat(0.035).get_df(D)
    )
    p = BondPosition(bond("clf", CLBond), issuer, 15, trade_id="BTU")
    book = Portfolio([p])
    sim = MarketSimulator(spec).simulate(market, [D, END], 3, seed=42)
    val = book.valuate_scenarios(sim)
    for i in range(3):
        m = sim.get_market(D, i)
        assert m.curves[real].get_df(END) / m.curves[UF].get_df(END) == pytest.approx(
            np.exp(-0.005 * (END - D).days / 365)
        )
        assert val.mtm[1, i, 0] == pytest.approx(Calculator.valuate(p, m, CLP))
        assert val.flows[1, i, 0] == pytest.approx(m.get_fx_rate(D, UFCLP).value * 30)
        assert (
            val.mtm[-1, i, 0] == Calculator.valuate(p, sim.get_market(END, i), CLP) == 0
        )


def test_forward_cash_and_netting(market):
    a = Forward(100, 900, END, True, USDCLP)
    b = Forward(100, 900, END, False, USDCLP)
    book = Portfolio([Position(a, 2, "long"), Position(b, 2, "short")])
    grid = SimulationGrid.from_portfolio(book, T, [D, END])
    sim = MarketSimulator(models()).simulate(market, grid, 8, seed=4)
    val = book.valuate_scenarios(sim)
    assert val.mtm.shape == (3, 8, 2)
    np.testing.assert_allclose(val.mtm[1, 3], book.values(sim.get_market(D, 3), CLP))
    np.testing.assert_allclose(
        val.flows[-1, :, 0], 200 * (sim.cash_fx[USDCLP][END] - 900)
    )
    np.testing.assert_allclose(val.wealth, 0)
    assert ExposureCalculator.calculate(val).ee[0] > 0
    ns = NettingSet(book.ids, close_out_netting=True, payment_netting=True)
    cp = Counterparty("bank", (ns,))
    profile = ExposureCalculator.calculate(val, cp)
    assert not profile.ee.any() and not profile.pfe().any()
    receipts, payments = ns.settlements(val.flows[-1])
    assert not receipts.any() and not payments.any()
    with pytest.raises(ValueError):
        ExposureCalculator.calculate(val, [ns, ns])
    with pytest.raises(ValueError):
        Counterparty("xx", (ns, ns))
    with pytest.raises(ValueError):
        Portfolio([Position(a, trade_id="a"), Position(b, trade_id="a")])
    with pytest.raises(ValueError):
        portfolio_risk(val)
    result = book.valuate_scenarios(sim, groups=dict.fromkeys(book.ids, "bank"))
    np.testing.assert_allclose(result.mtm, 0)


def test_spread_bond_and_default(market):
    c = SurvivalCurve.from_flat_hazard(T, 0.05, measure="Q")
    risky = BondPosition(bond(), survival=c, trade_id="X")
    with pytest.raises(ValueError):
        BondPosition(bond(), ICP, survival=c)
    safe = BondPosition(bond(), ICP, 20, 2)
    expected = (
        bond().get_present_value_zc(T, market.curves[ICP].parallel_bump_bps(20)) * 20
    )
    assert Calculator.valuate(safe, market, CLP) == pytest.approx(expected)
    assert risky.valuate(market, CLP) < safe.valuate(market, CLP) / 2
    book = Portfolio([risky, safe])
    sim = MarketSimulator(models()).simulate(market, [D, END], 3, seed=1)
    val = book.valuate_scenarios(sim, defaults={"X": [1, 2, 3]})
    np.testing.assert_allclose(val.flows[1, :, 0], [400, 30, 30])
    np.testing.assert_allclose(val.flows[2, :, 0], [0, 400, 1050])
    np.testing.assert_allclose(
        val.cash[-1],
        val.flows[1].sum(axis=1) * val.discounts[1] / val.discounts[-1]
        + val.flows[-1].sum(axis=1),
    )
    assert val.mtm[1, 0, 0] == 0
    np.testing.assert_allclose(val.mtm[1, 1], book.values(sim.get_market(D, 1), CLP))
    assert not val.open_mtm[-1].any()


def test_fx_ndf_fixing_grid_and_vol_policy(market):
    market.volatility_surfaces[USDCLP] = VolatilitySurface(
        [30, 365], [25, "atm", 75], [[0.15] * 3, [0.18] * 3], flat(0.035)
    )
    ndf = NDF(100, 900, END, True, USDCLP, fixing_date=D)
    book = Portfolio([ndf, Call(100, 955, END, USDCLP)])
    grid = SimulationGrid.from_portfolio(book, T, [END])
    assert D in grid.dates
    engine = MarketSimulator(models())
    with pytest.raises(ValueError, match="Missing events"):
        book.valuate_scenarios(engine.simulate(market, [END]))
    sim = engine.simulate(market, grid, 3, seed=1)
    val = book.valuate_scenarios(sim)
    for path in range(3):
        m = sim.get_market(D, path)
        assert m.get_volatility_surface(USDCLP).days[0] == 335
        assert (
            sim.get_market(D, path, fx_policy="sticky_delta")
            .get_volatility_surface(USDCLP)
            .days[0]
            == 30
        )
        np.testing.assert_allclose(val.mtm[1, path], book.values(m, CLP))
        assert val.flows[2, path, 0] == pytest.approx(
            100 * (m.get_fx_rate(D, USDCLP).value - 900)
        )
        assert val.flows[2, path, 1] == pytest.approx(
            100 * max(0, sim.cash_fx[USDCLP][END][path] - 955)
        )


def test_physical_rates_and_blocks(market):
    engine = MarketSimulator(
        ModelSet()
        .add_curve(ICP, HullWhite1F(a=0.1, sigma=0))
        .set_physical(ICP, mean=0.02, speed=0.6)
    )
    p = engine.simulate(market, [END], measure="P")
    q = engine.simulate(market, [END])
    assert p.states[END][0, 0] == pytest.approx(0.02 * (1 - np.exp(-0.6)))
    assert q.states[END][0, 0] == 0
    assert q.discounts[ICP][END][0] == pytest.approx(np.exp(-0.06))
    assert p.discounts[ICP][END][0] == pytest.approx(
        np.exp(-0.06 - 0.02 * (1 - (1 - np.exp(-0.6)) / 0.6))
    )
    blocks = list(engine.simulate_blocks(market, [D], 7, block_size=3, seed=4))
    assert [b.n_paths for b in blocks] == [3, 3, 1]
    with pytest.raises(ValueError):
        engine.models.set_physical(ICP, mean=0, speed=-1)


def test_transition_and_curves():
    scale = RatingScale(("A", "B", "D"), "A")
    matrix = TransitionMatrix.from_raw_with_nr(
        scale, [[80, 10, 5, 5], [10, 50, 30, 10], [0, 0, 100, 0]]
    )
    a = CreditRating("A", scale)
    assert a.is_investment_grade and CreditRating("B", scale) < a
    c = matrix.survival_curve(T, a, periods=5)
    assert c.measure == "P" and c.get_pd(END) == pytest.approx(5 / 95)
    assert c.get_pd(c.dates[1]) == pytest.approx((matrix.matrix @ matrix.matrix)[0, 2])
    assert c.get_aged_curve(D).get_survival(END) == pytest.approx(
        c.get_survival(END) / c.get_survival(D)
    )
    flat_pd = SurvivalCurve.from_pds(T, [D, END], [0, 0.01], measure="Q")
    assert flat_pd.get_hazard_rate(T, D) == 0
    assert flat_pd.get_aged_curve(END).hazards[0] == flat_pd.hazards[1]
    with pytest.raises(ValueError):
        SurvivalCurve.from_pds(T, [D, END], [0.1, 0.01], measure="Q")
    with pytest.raises(ValueError):
        TransitionMatrix(scale, np.zeros((3, 3)))
    with pytest.raises(ValueError):
        proxy_curve([c, flat_pd])
    peer = SurvivalCurve.from_flat_spread(T, 0.012)
    proxy = proxy_curve([flat_pd, peer], [0.2, 0.8], spread_bps=60)
    assert proxy.get_hazard_rate(T, D) == pytest.approx(0.026)
    with pytest.warns(UserWarning):
        assert (
            survival_curve_from_z_spread(T, 150, liquidity_bps=30).hazards
            == peer.hazards
        )


def test_cds_repricing():
    q = [CDSQuote(END, 0.01), CDSQuote(T + timedelta(days=730), 0.016)]
    disc = flat(0.03)
    c = build_survival_curve(q, disc)
    for k in q:
        trade = CDS(T, k.maturity, k.running_spread, 1e6)
        pv = trade.valuate(disc, c)
        assert abs(pv.mtm) < 1e-5
        assert pv.par_spread == pytest.approx(k.running_spread)
        assert cds_cs01(trade, q, disc) > 0
    with pytest.raises(ValueError):
        build_survival_curve([q[0], CDSQuote(q[1].maturity, 0)], disc)
    with pytest.raises(ValueError):
        trade.valuate(disc, SurvivalCurve.from_flat_hazard(T, 0.01, measure="P"))


def test_first_default_and_wwr():
    dates = (T, D, END)
    net = np.tile([100.0, -40.0], (3, 1))
    p = ExposureProfile(dates, net.clip(min=0), net.clip(max=0), np.ones_like(net), "Q")
    c = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    r = XVACalculator.calculate(p, c, own)
    assert r.unilateral_cva == pytest.approx(30 * (1 - np.exp(-0.03)))
    assert r.cva == pytest.approx(30 * 0.75 * (1 - np.exp(-0.04)))
    assert r.dva == pytest.approx(12 * 0.25 * (1 - np.exp(-0.04)))
    assert r.bcva == r.dva - r.cva
    assert p.eepe[-1] == p.epe[-1] == 50 and p.ene[-1] == -20
    scores = np.tile([1.0, -1.0], (3, 1))
    scores[0] = 0
    dependent = wrong_way_risk(c, dates, scores, 1.5)
    np.testing.assert_allclose(dependent.survival.mean(axis=1), c.get_survival(dates))
    assert dependent.sample(42).shape == (2,)
    assert XVACalculator.calculate(p, dependent, own).cva > r.cva
    historical = SurvivalCurve.from_flat_hazard(T, 0.03, measure="P")
    with pytest.raises(ValueError, match="Mixed"):
        XVACalculator.calculate(p, historical)
    assert not XVACalculator.calculate(
        p, historical, allow_mixed=True
    ).market_consistent_measures


def test_collateral_mta_pending_and_closeout(market):
    csa = CSA(threshold_cpty=5, mta_cpty=3, settlement_days=2, mpor_days=1)
    days = tuple(T + timedelta(days=i) for i in range(5))
    ledger = CollateralSimulator.simulate(
        csa, days, np.array([[10.0], [11.0], [16.0], [16.0], [16.0]]), 1.0
    )
    np.testing.assert_allclose(ledger.calls[:, 0], [5, 0, 6, 0, 0])
    np.testing.assert_allclose(ledger.balance[:, 0], [0, 0, 5, 5, 11])
    np.testing.assert_allclose(ledger.effective[:, 0], [0, 0, 0, 5, 5])
    with pytest.raises(ValueError):
        CollateralSimulator.simulate(csa, [T, D], np.zeros((2, 1)), 1.0)
    with pytest.raises(ValueError):
        NettingSet(("a", "b"), csa=csa)
    book = Portfolio([Forward(1, 900, D, True, USDCLP)])
    agreement = CSA(collateral_currency=Currency.USD, collateral_index=None)
    grid = SimulationGrid.from_portfolio(book, T, [D], agreements=[agreement])
    sim = MarketSimulator(models()).simulate(market, grid, 2, seed=9)
    v = book.valuate_scenarios(sim)
    p = ExposureCalculator.calculate(
        v, NettingSet(book.ids, True, csa=agreement), simulation=sim
    )
    np.testing.assert_allclose(p.ee, 0, atol=1e-10)
    assert len(p.collateral) == 1


def test_market_risk_and_stress(market):
    r = tail_risk([-10, -5, 1, 4], 0.625)
    assert r.var == 5 and r.expected_shortfall == pytest.approx(12.5 / 1.5)
    book = Portfolio([Forward(100, 900, END, True, USDCLP)])
    v = book.valuate_scenarios(
        MarketSimulator(models()).simulate(market, [END], 32, measure="P", seed=42)
    )
    assert portfolio_risk(v).observations == 32
    s = StressScenario("FX up", {ICP: 25}, {USDCLP: 0.1})
    pv = stress_test(book, market, CLP, [s], models=models())
    assert pv["FX up"][0] > 0 and market.get_fx_rate(T, USDCLP).value == 950


def test_collateral_mpor_and_foreign_discounting(market):
    contract = Forward(2.0, 920.0, D, True, USDCLP)
    book = Portfolio([contract])
    grid = SimulationGrid.from_portfolio(book, T, [D], agreements=[CSA(mpor_days=1)])
    sim = MarketSimulator(models()).simulate(market, grid, 4, seed=4)
    v = book.valuate_scenarios(sim, Currency.USD)
    clp = book.valuate_scenarios(sim, CLP)
    fx0 = market.get_cash_fx_rate(USDCLP).value
    np.testing.assert_allclose(
        v.discounts * v.open_mtm, clp.discounts * clp.open_mtm / fx0
    )
    short = v.select([T, D])
    np.testing.assert_allclose(short.wealth[-1], v.wealth[-1])
    p = ExposureCalculator.calculate(v, NettingSet(v.ids, True, csa=CSA(mpor_days=1)))
    assert p.ee[0] == pytest.approx(v.open_mtm[0, 0])
    assert p.ee[-1] + p.nee[-1] == pytest.approx(
        (v.flows[-1, :, 0] - p.collateral[0].effective[-1]).mean()
    )


def test_rate_option_scenarios_and_floating_bond():
    from fintoolsom.models import GBM
    from fintoolsom.derivatives import Swaption, collar
    from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
    from fintoolsom.market import PaymentFrequency
    from tests.unit.derivatives.test_rate_options import _build_multicurve_market

    m, sofr, icp = _build_multicurve_market()
    adj = ModifiedFollowingConvention(sofr.calendar)
    term = Term(1, TermUnit.Y, adj)
    expiry = m.t + timedelta(days=90)
    sw = Swaption.from_terms(
        1000000.0,
        0.001,
        expiry,
        term,
        sofr,
        PaymentFrequency.SEMIANNUAL,
        adj,
        payer=True,
        collateral_index=sofr,
    )
    c = collar(
        1000000.0,
        0.045,
        0.035,
        m.t,
        term,
        PaymentFrequency.QUARTERLY,
        adj,
        sofr,
        collateral_index=sofr,
        skip_first_period=True,
    )
    floater = BondPosition(
        InternationalBond(sw.floating_leg, "usd", 1000000.0), Currency.USD, 10.0
    )
    book = Portfolio([sw, c, sw.swap, floater])
    d = expiry + timedelta(days=67)
    grid = SimulationGrid.from_portfolio(
        book, m.t, [d, sw.swap_maturity], include_cpi=True
    )
    spec = (
        ModelSet()
        .add_curve(icp, HullWhite1F())
        .add_curve(sofr, HullWhite1F())
        .add_fx(USDCLP, GBM())
    )
    sim = MarketSimulator(spec).simulate(m, grid, 2, seed=1)
    scenario = sim.get_market(d)
    assert (
        scenario.get_swaption_vol_cube(sofr).as_of
        == scenario.get_cap_floor_vol_surface(sofr).as_of
        == d
    )
    val = book.valuate_scenarios(sim)
    i = val.dates.index(d)
    np.testing.assert_allclose(
        val.mtm[i, 0, 1:], book.values(scenario, CLP)[1:], rtol=1e-10
    )
    assert val.mtm[i, 0, 0] == pytest.approx(val.mtm[i, 0, 2])
    np.testing.assert_allclose(val.mtm[-1], 0)
    assert (val.flows[-1, :, -1] > 0).all()


def test_bond_curve_bootstrap(market):
    from fintoolsom.credit import survival_curve_from_bonds

    credit = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    p = BondPosition(bond(), survival=credit)
    with pytest.warns(UserWarning, match="liquidity"):
        result = survival_curve_from_bonds(
            market, [(p.bond, p.valuate(market, CLP) / p.scale)]
        )
    assert result.hazards[0] == pytest.approx(0.03)


def test_incremental_credit_including_an_offset(market):
    credit = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    trades = [Forward(100, 900, END, long, USDCLP) for long in (True, False)]
    book = Portfolio(trades)
    paths = MarketSimulator(models()).simulate(market, [D, END], 16, seed=2)
    valuation = book.valuate_scenarios(paths)
    draws = credit.sample(valuation.dates, 20000, seed=42)
    assert np.mean(draws < len(valuation.dates)) == pytest.approx(
        credit.get_pd(END), abs=0.005
    )
    bank = Counterparty("bank", (NettingSet(book.ids, True),), credit)
    standalone = Counterparty("bank", (NettingSet(("0",)),), credit)
    add = XVACalculator.incremental(valuation, standalone, "0")
    hedge = XVACalculator.incremental(valuation, bank, "1")
    assert add.cva > 0 and hedge.cva == pytest.approx(-add.cva)
