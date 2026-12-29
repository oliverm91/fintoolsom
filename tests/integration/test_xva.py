"""Running xVA costs, independent of Bloomberg inputs."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from fintoolsom.credit import DefaultScenarios, SurvivalCurve
from fintoolsom.derivatives import Forward
from fintoolsom.market import Currency, CurveKey
from fintoolsom.models import GaussianSpreadModel
from fintoolsom.portfolio import Portfolio, Position, ScenarioValuation
from fintoolsom.risk import (
    CSA,
    Counterparty,
    ExposureCalculator,
    ExposureProfile,
    NettingSet,
    XVACalculator,
    XVACosts,
)
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import MarketSimulator, SimulationGrid
from tests.integration.test_market_simulation import (
    END,
    ICP,
    T,
    USDCLP,
    flat,
    market as market,
    models,
)


def profile():
    dates = (T, T + timedelta(days=100), END)
    mtm = np.array([[100, -40], [100, -40], [0, 0]], float)
    times = np.array([0, 100 / 365, 1])
    discounts = np.exp(-0.05 * times[:, None]) * np.ones_like(mtm)
    return ExposureProfile(dates, mtm.clip(min=0), mtm.clip(max=0), discounts, "Q")


def test_costs_match_constant_balance_annuity_and_preserve_credit():
    cp = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    exp = profile()
    costs = XVACosts(
        borrowing_spread=0.02,
        lending_spread=0.005,
        initial_margin=10,
        margin_spread=0.015,
        capital=30,
        cost_of_capital=0.1,
    )
    result = XVACalculator.calculate(exp, cp, own, costs=costs)
    annuity = -np.expm1(-0.09) / 0.09
    assert result.fca == pytest.approx(50 * 0.02 * annuity)
    assert result.fba == pytest.approx(20 * 0.005 * annuity)
    assert result.fva == pytest.approx(-0.9 * annuity)
    assert result.mva == pytest.approx(10 * 0.015 * annuity)
    assert result.kva == pytest.approx(30 * 0.1 * annuity)
    assert result.total == pytest.approx(result.dva - result.cva - 4.05 * annuity)
    for name in ("cva", "dva", "fca", "fba", "fva", "mva", "kva", "total"):
        steps = getattr(result, name + "_steps")
        assert steps.shape == (2,)
        assert steps.sum() == pytest.approx(getattr(result, name))
    legacy = XVACalculator.calculate(exp, cp, own)
    assert legacy.total == legacy.bcva == result.bcva
    assert legacy.fva == legacy.kva == legacy.mva == 0


def test_pathwise_credit_spreads_and_balances_are_weighted_before_averaging():
    exp = profile()
    # Only the first interval carries costs. Path zero has elevated credit risk.
    credit = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    cp = DefaultScenarios(credit, exp.dates, [[1, 1], [0.9, 1], [0.8, 0.9]])
    im = np.array([[4, 9], [0, 0], [0, 0]])
    costs = XVACosts(
        borrowing_spread=[[0.01, 0.02], [0, 0]],
        initial_margin=im,
        capital=[10, 0],
        cost_of_capital=[0.05, 0.06, 0.07],
    )
    result = XVACalculator.calculate(exp, cp, costs=costs)
    h = np.array([-np.log(0.9), 0]) + 0.05 * 100 / 365
    weights = 100 / 365 * -np.expm1(-h) / h
    assert result.fca == pytest.approx(weights[0] / 2)
    assert result.fba == pytest.approx(weights[1] * 0.8 / 2)
    assert result.mva == pytest.approx(np.mean(weights * [0.04, 0.18]))
    assert result.kva == pytest.approx(0.5 * weights.mean())
    assert result.fva_steps[1] == result.mva_steps[1] == result.kva_steps[1] == 0


def test_vm_settlement_and_reuse_are_distinct_from_closeout():
    dates = tuple(T + timedelta(days=i) for i in range(4))
    mtm = np.array([[100, -80], [100, -80], [100, -80], [0, 0]], float)
    df = np.ones_like(mtm)
    values = ScenarioValuation(
        dates,
        ("A",),
        Currency.CLP,
        "Q",
        mtm[:, :, None],
        np.zeros((*mtm.shape, 1)),
        np.zeros_like(mtm),
        df,
    )
    csa = CSA(settlement_days=1, mpor_days=1)
    net = NettingSet(values.ids, csa=csa)
    costs = XVACosts(borrowing_spread=0.02, lending_spread=0.01)
    exp = ExposureCalculator.calculate(values, net)
    # The transfer settled on day 1. Closeout still freezes day 0.
    assert exp.positive[1, 0] == 100
    assert exp.funding_positive[1, 0] == 0
    assert exp.funding_negative[1, 1] == 0
    result = XVACalculator.calculate(exp, costs=costs)
    assert result.fca == pytest.approx(1 / 365)
    assert result.fba == pytest.approx(0.4 / 365)
    segregated = replace(net, csa=replace(csa, reuse_received=False))
    other = XVACalculator.calculate(values, sets=segregated, costs=costs)
    assert other.fca == pytest.approx(3 / 365)
    assert other.fba == result.fba


def test_foreign_vm_fully_funds_clean_marks_and_segregated_im_still_costs(market):
    forward = Forward(10, 900, T + timedelta(days=10), True, USDCLP)
    csa = CSA(collateral_currency=Currency.USD)
    grid = SimulationGrid.from_portfolio(Portfolio([forward]), T, agreements=[csa])
    sim = MarketSimulator(models()).simulate(market, grid, 16, seed=5)
    bank = Counterparty("bank", (NettingSet(("forward",), csa=csa),))
    result = XVACalculator.calculate(
        forward,
        bank,
        simulation=sim,
        costs=XVACosts(borrowing_spread=0.02, initial_margin=10),
    )
    assert result.fca == pytest.approx(0)
    assert result.fba == pytest.approx(0)
    assert result.mva > 0


def test_standalone_trade_inherits_only_its_own_csa(market):
    end = T + timedelta(days=10)
    forward = Forward(10, 900, end, True, USDCLP)
    book = Portfolio([forward, forward])
    bank = Counterparty("bank", (NettingSet(("0",), csa=CSA()), NettingSet(("1",))))
    terms = XVACosts(borrowing_spread=0.02)
    paths = MarketSimulator(models()).simulate(
        market, SimulationGrid.from_portfolio(book, T, agreements=[CSA()]), 8, seed=1
    )

    def price(item, trade_id=None):
        return XVACalculator.calculate(
            item, bank, simulation=paths, costs=terms, trade_id=trade_id
        )

    assert price(book, "0").fca == pytest.approx(0)
    assert price(book, "1").fca == pytest.approx(price(book).fca)
    assert price(Position(forward), "1").fca == pytest.approx(price(forward, "1").fca)
    assert price(book, "1").fca > 0
    with pytest.raises(ValueError, match="trade_id"):
        price(forward)
    with pytest.raises(ValueError, match="trade_id"):
        price(Position(forward, trade_id="0"), "1")
    with pytest.raises(KeyError):
        price(book, "missing")


def test_individual_portfolio_and_incremental_netting(market):
    long = Forward(100, 900, END, True, USDCLP)
    short = replace(long, is_buy=False)
    book = Portfolio(
        [Position(long, trade_id="long"), Position(short, trade_id="short")]
    )
    net = NettingSet(book.ids, close_out_netting=True)
    credit = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    bank = Counterparty("bank", (net,), credit)
    paths = MarketSimulator(models()).simulate(
        market, [T + timedelta(days=90), END], 32, seed=4
    )
    terms = XVACosts(
        borrowing_spread=0.02,
        lending_spread=0.0,
        initial_margin=lambda exp: 0.1 * exp.pfe(0.99),
        capital=lambda exp: 0.08 * exp.positive,
        cost_of_capital=0.12,
    )
    single = XVACalculator.calculate(long, credit, simulation=paths, costs=terms)
    assert single.kva > 0 and single.mva > 0 and single.fva < 0 and single.fba == 0
    full = XVACalculator.calculate(book, bank, simulation=paths, costs=terms)
    assert full.total == pytest.approx(0)
    values = book.valuate_scenarios(paths)
    selected = XVACalculator.calculate(values, bank, trade_id="long", costs=terms)
    assert selected.total == pytest.approx(single.total)
    position = XVACalculator.calculate(
        book.positions[0], bank, simulation=paths, costs=terms
    )
    assert position.total == pytest.approx(single.total)
    offset = XVACalculator.incremental(values, bank, "short", costs=terms)
    for name in ("total", "cva", "fva", "mva", "kva"):
        assert getattr(offset, name) == pytest.approx(-getattr(single, name))
    # Fixed margin is a portfolio input. Specify its level before adding the trade.
    fixed = XVACosts(initial_margin=10, margin_spread=0.02)
    add = XVACalculator.incremental(
        values,
        bank,
        "short",
        costs=fixed,
        before_costs=replace(fixed, initial_margin=20),
    )
    assert add.mva == pytest.approx(
        -XVACalculator.calculate(values, bank, costs=fixed).mva
    )
    isolated = replace(bank, netting_sets=(NettingSet(("long",)),))
    only = XVACalculator.incremental(values, isolated, "long", costs=fixed)
    assert only.mva > 0


def test_multi_counterparty_preserves_separate_costs_and_validates_partition(market):
    book = Portfolio([Forward(1, 900, END, buy, USDCLP) for buy in (True, False)])
    sim = MarketSimulator(models()).simulate(market, [END], 4, seed=5)
    a = Counterparty(
        "a", (NettingSet(("0",)),), SurvivalCurve.from_flat_spread(T, 0.01)
    )
    b = Counterparty(
        "b", (NettingSet(("1",)),), SurvivalCurve.from_flat_spread(T, 0.02)
    )
    terms = {
        "a": XVACosts(borrowing_spread=0.04, capital=100, cost_of_capital=0.1),
        "b": XVACosts(borrowing_spread=0.01, initial_margin=10),
    }
    result = XVACalculator.portfolio(book, [a, b], simulation=sim, costs=terms)
    values = book.valuate_scenarios(sim)
    left, right = (
        XVACalculator.calculate(values, cp, costs=terms[cp.counterparty_id])
        for cp in (a, b)
    )
    assert result.fca == left.fca > 0
    assert result.fba == right.fba > 0
    assert result.mva == right.mva > 0
    assert result.kva == left.kva > 0
    assert result.by_counterparty["a"].total == left.total
    assert result.total == pytest.approx(left.total + right.total)
    np.testing.assert_allclose(result.total_steps, left.total_steps + right.total_steps)
    with pytest.raises(ValueError, match="every"):
        XVACalculator.portfolio(values, [a])
    with pytest.raises(ValueError, match="disjoint"):
        XVACalculator.portfolio(values, [a, replace(b, netting_sets=a.netting_sets)])
    with pytest.raises(ValueError, match="exactly"):
        XVACalculator.portfolio(values, [a, b], costs={"a": terms["a"]})


def test_netting_during_valuation_matches_full_trade_cube(market):
    end = T + timedelta(days=10)
    book = Portfolio(Forward(i + 1, 900, end, i % 2 == 0, USDCLP) for i in range(7))
    csa = CSA(threshold_cpty=50, settlement_days=1, mpor_days=2)
    credit = SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q")
    a = Counterparty(
        "a",
        (NettingSet(("0", "1", "2"), True, csa=csa), NettingSet(("3", "4"))),
        credit,
    )
    b = Counterparty("b", (NettingSet(("5", "6"), True),), credit)
    grid = SimulationGrid.from_portfolio(book, T, agreements=[csa])
    sim = MarketSimulator(models()).simulate(market, grid, 12, seed=45)
    values = book.valuate_scenarios(sim)
    costs = XVACosts(
        borrowing_spread=0.01,
        lending_spread=0.002,
        initial_margin=lambda exp: exp.pfe(0.95),
        capital=lambda exp: exp.positive,
        cost_of_capital=0.12,
    )
    for method, args in (
        (XVACalculator.portfolio, ([a, b],)),
        (XVACalculator.calculate, (a,)),
        (XVACalculator.incremental, (a, "0")),
        (XVACalculator.incremental, (a, "2")),
        (XVACalculator.incremental, (a, "4")),
    ):
        grouped = method(book, *args, own=credit, costs=costs, simulation=sim)
        full = method(values, *args, own=credit, costs=costs, simulation=sim)
        for name in ("cva", "dva", "fca", "fba", "mva", "kva", "total"):
            np.testing.assert_allclose(
                getattr(grouped, name + "_steps"),
                getattr(full, name + "_steps"),
                atol=1e-12,
            )


@pytest.mark.parametrize("sigma", [0, 0.008])
def test_simulated_all_in_funding_account_and_spread_curve(market, sigma):
    spread = flat(0.01)
    key = CurveKey("funding", Currency.CLP)
    market.set_curve(key, AdditiveSpread().reconstruct(market.curves[ICP], spread))
    spec = models().add_derived_curve(
        key, ICP, AdditiveSpread(), GaussianSpreadModel(sigma=sigma)
    )
    sim = MarketSimulator(spec).simulate(market, [END], 64, seed=5)
    val = Portfolio([Forward(1, 900, END, True, USDCLP)]).valuate_scenarios(sim)
    result = XVACalculator.calculate(
        val, simulation=sim, costs=XVACosts(borrowing_spread=key)
    )
    base = sim.discounts[ICP][END]
    realized = np.log(base / sim.discounts[key][END])
    expected = val.open_mtm[0] * realized * (base - 1) / np.log(base)
    assert result.fca == pytest.approx(expected.mean())
    if sigma == 0:
        deterministic = XVACalculator.calculate(
            val, costs=XVACosts(borrowing_spread=spread)
        )
        assert result.fca == pytest.approx(deterministic.fca)
    else:
        assert realized.std() > 0.001
    with pytest.raises(ValueError, match="matching simulation"):
        XVACalculator.calculate(val, costs=XVACosts(borrowing_spread=key))


def test_reject_invalid_cost_inputs_and_mixed_measures():
    exp = profile()
    with pytest.raises(ValueError, match="capital"):
        XVACosts(capital=10)
    with pytest.raises(ValueError, match="margin"):
        XVACosts(initial_margin=1)
    for value in (np.nan, -1, np.ones((3, 4)), np.ones(5)):
        with pytest.raises(ValueError, match="capital"):
            XVACalculator.calculate(
                exp, costs=XVACosts(capital=value, cost_of_capital=0.1)
            )
    with pytest.raises(ValueError, match="Unaligned"):
        shifted = flat(0.01).get_aged_curve(T + timedelta(days=1))
        XVACalculator.calculate(exp, costs=XVACosts(borrowing_spread=shifted))
    costs = XVACosts(borrowing_spread=0.01)
    physical = SurvivalCurve.from_flat_hazard(T, 0.02, measure="P")
    with pytest.raises(ValueError, match="Mixed"):
        XVACalculator.calculate(exp, physical, costs=costs)
    mixed = XVACalculator.calculate(exp, physical, costs=costs, allow_mixed=True)
    assert not mixed.market_consistent_measures
