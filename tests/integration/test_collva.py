"""Incremental cash collateral pricing on synthetic CLP/USD markets."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from fintoolsom.cashflows.coupons import FixedCoupon
from fintoolsom.cashflows.legs import FixedLeg
from fintoolsom.credit import SurvivalCurve
from fintoolsom.derivatives import Calculator, Forward
from fintoolsom.derivatives.swaps import Swap
from fintoolsom.market import Currency
from fintoolsom.models import GBM
from fintoolsom.portfolio import Portfolio, Position, ScenarioValuation
from fintoolsom.rates import InterpolationMethod, PillarCurve, Rate, RateConvention
from fintoolsom.risk import (
    CSA,
    Counterparty,
    EligibleCollateral,
    ExposureCalculator,
    NettingSet,
    XVACalculator,
    XVACosts,
    ctd_discount_curve,
    static_collva,
)
from fintoolsom.simulation import MarketSimulator, ModelSet, SimulationGrid
from tests.integration.test_market_simulation import (
    END,
    ICP,
    SOFR,
    T,
    USDCLP,
    market as market,
    models,
)

USD, CLP = Currency.USD, Currency.CLP
PESO = EligibleCollateral(CLP, ICP)
DOLLAR = EligibleCollateral(USD, SOFR)
YEAR2, YEAR3 = (T + timedelta(days=365 * n) for n in (2, 3))


def _fixed_swap(index):
    def leg(principal):
        coupon = FixedCoupon(
            principal, principal, T, END, END, Rate(RateConvention(), 0.0)
        )
        return FixedLeg([coupon], CLP)

    return Swap(receive_leg=leg(200), pay_leg=leg(100), collateral_index=index)


def _paths(market, dates, n=1):
    return MarketSimulator(ModelSet().add_fx(USDCLP, GBM(0, 0))).simulate(
        market, dates, n, seed=11
    )


def _profile(paths, marks, reference=ICP):
    dates = (T, *paths.dates)
    mtm = np.broadcast_to(
        np.asarray(marks, float)[:, None], (len(dates), paths.n_paths)
    )
    df = np.vstack(
        [np.ones(paths.n_paths)] + [paths.discounts[ICP][d] for d in paths.dates]
    )
    return ScenarioValuation(
        dates,
        ("a",),
        CLP,
        "Q",
        mtm[..., None],
        np.zeros_like(mtm[..., None]),
        np.zeros_like(mtm),
        df,
        collateral_indices=(reference,),
    )


def test_sofr_swap_clean_and_legacy_exposure_unchanged(market):
    swap = _fixed_swap(SOFR)
    expected = 100 * market.get_df(CLP, END, collateral=SOFR)
    before = Calculator.valuate(swap, market, CLP)
    assert before == pytest.approx(expected)
    assert static_collva(swap, market, CLP, SOFR) == 0
    legacy = CSA(collateral_currency=USD, collateral_index=SOFR, call_days=10)
    actual = CSA(eligible_collateral=(DOLLAR,), call_days=10)
    book = Portfolio([swap])
    grid = SimulationGrid.from_portfolio(book, T, agreements=[actual])
    paths = MarketSimulator(models()).simulate(market, grid, 48, seed=7)
    costs = XVACosts(borrowing_spread=0.02)
    old, new = [
        XVACalculator.calculate(
            book, simulation=paths, sets=NettingSet(book.ids, csa=csa), costs=costs
        )
        for csa in (legacy, actual)
    ]
    assert old.collva == 0
    assert new.collva == pytest.approx(0, abs=1e-13)
    np.testing.assert_array_equal(old.fca_steps, new.fca_steps)
    np.testing.assert_array_equal(old.fba_steps, new.fba_steps)
    assert Calculator.valuate(swap, market, CLP) == before


def test_deterministic_perfect_margin_reprices_swap(market):
    swap = _fixed_swap(ICP)
    expected = static_collva(swap, market, CLP, SOFR)
    assert expected == pytest.approx(100 * (np.exp(-0.065) - np.exp(-0.06)))
    csa = CSA(eligible_collateral=(DOLLAR,))
    paths = _paths(
        market, SimulationGrid.from_portfolio(Portfolio([swap]), T, agreements=[csa])
    )
    result = XVACalculator.calculate(
        swap, simulation=paths, sets=NettingSet(("a",), csa=csa)
    )
    # Running adjustment uses clean marks and is first order in the basis.
    assert result.collva == pytest.approx(expected, rel=0.003)
    assert result.total == pytest.approx(result.collva)
    assert result.total_steps.sum() == pytest.approx(result.total)
    assert swap.collateral_index == ICP


def _crossing(market):
    # USD q is +100 bp then -100 bp. Each static choice ends at the same PV.
    market.set_curve(
        SOFR,
        PillarCurve.from_dfs(
            T,
            [END, YEAR2, YEAR3],
            np.exp([-0.045, -0.070, -0.095]),
            InterpolationMethod.PiecewiseConstant,
        ),
    )
    return [END, YEAR2]


def test_switching_is_interval_by_interval_and_curve_preserves_projection(market):
    dates = _crossing(market)
    terms = (PESO, DOLLAR)
    ctd = ctd_discount_curve(market, terms, dates)
    assert ctd.get_df(YEAR2) == pytest.approx(np.exp(-0.13))
    assert ctd.get_df(YEAR2) < min(
        market.get_df(CLP, YEAR2, collateral=k) for k in (ICP, SOFR)
    )
    sim = _paths(market, dates)
    mc = ctd_discount_curve(market, terms, dates, simulation=sim)
    np.testing.assert_allclose(mc.get_dfs(dates), ctd.get_dfs(dates))
    fwd = Forward(100, 900, END, True, USDCLP, collateral_index=ICP)
    keys = set(market.curves)
    assert static_collva(fwd, market, CLP, ctd) == pytest.approx(
        static_collva(fwd, market, CLP, SOFR)
    )
    assert set(market.curves) == keys


@pytest.mark.parametrize("correlated", [False, True])
def test_stochastic_basis_reproduces_single_collateral_curve(market, correlated):
    spec = models()
    if correlated:
        corr = spec.correlation
        # domestic/basis, SOFR/basis and FX quanto terms all contribute
        for i, j, rho in [(0, 3, 0.3), (2, 3, 0.55), (2, 4, 0.65), (3, 4, 0.6)]:
            corr[i, j] = corr[j, i] = rho
        spec.set_correlation(corr)
    dates = [END, YEAR3]
    paths = MarketSimulator(spec).simulate(market, dates, 60000, seed=7)
    single = ctd_discount_curve(market, [DOLLAR], dates, simulation=paths)
    assert single.get_df(YEAR3) == pytest.approx(
        market.get_df(CLP, YEAR3, collateral=SOFR), abs=0.00095
    )
    switch = ctd_discount_curve(market, [PESO, DOLLAR], dates, simulation=paths)
    # First decision must be identical on every path, without future information.
    assert switch.get_df(END) == pytest.approx(single.get_df(END), abs=1e-14)
    assert switch.get_df(YEAR3) < single.get_df(YEAR3)


@pytest.mark.parametrize("mode", ["FULL", "INCREMENTAL_ONLY", "NONE"])
def test_cash_substitution_and_frozen_buckets(market, mode):
    sim = _paths(market, _crossing(market))
    values = _profile(sim, [100, 200, 0])
    csa = CSA(
        eligible_collateral=(DOLLAR, PESO),
        substitution_mode=mode,
        call_days=365,
        mpor_days=365,
    )
    exp = ExposureCalculator.calculate(
        values, NettingSet(values.ids, csa=csa), simulation=sim
    )
    ledger = exp.collateral[0]
    assert exp.positive[0, 0] == 100
    np.testing.assert_allclose(exp.funding_positive, 0, atol=1e-12)
    np.testing.assert_allclose(exp.funding_negative, 0, atol=1e-12)
    # The initial USD amount accrues at SOFR and is converted at close-out FX.
    assert ledger.effective[1, 0] == pytest.approx(100 * np.exp(0.045 + 0.06 - 0.035))
    dollar, *peso = ledger.asset_balances[1, 0]
    if mode == "FULL":
        assert dollar == pytest.approx(0)
        assert peso[0] == pytest.approx(200)
    elif mode == "INCREMENTAL_ONLY":
        assert dollar == pytest.approx(ledger.asset_balances[0, 0, 0] * np.exp(0.045))
        assert peso[0] == pytest.approx(200 - ledger.effective[1, 0])
    else:
        assert dollar > 0 and not peso


@pytest.mark.parametrize("sign", [1, -1])
def test_spread_floor_and_survival_weighted_sign(market, sign):
    sim = _paths(market, [END, YEAR2])
    values = _profile(sim, [sign * 100, 0, 0])
    cp = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    terms = replace(PESO, remuneration_spread=0.002, remuneration_floor=0.063)
    csa = CSA(eligible_collateral=(terms,), call_days=365, mpor_days=365)
    net = NettingSet(values.ids, csa=csa)
    exp = ExposureCalculator.calculate(values, net, simulation=sim)
    assert exp.collateral[0].effective[1, 0] == pytest.approx(
        sign * 100 * np.exp(0.063)
    )
    res = XVACalculator.calculate(exp, cp, own, costs=XVACosts(borrowing_spread=0.02))
    assert res.collva == pytest.approx(-sign * 0.3 * (-np.expm1(-0.10)) / 0.10)
    assert res.fva == pytest.approx(0)
    assert res.total == pytest.approx(res.bcva + res.collva)
    assert res.total_steps.sum() == pytest.approx(res.total)


def test_partial_vm_uses_full_clean_reference_and_only_settled_cash(market):
    sim = _paths(market, [END, YEAR2, YEAR3])
    values = _profile(sim, [100, 100, 100, 0], SOFR)
    csa = CSA(
        eligible_collateral=(DOLLAR, PESO),
        call_days=365,
        settlement_days=365,
        threshold_cpty=20,
    )
    net = NettingSet(values.ids, csa=csa)
    exp = ExposureCalculator.calculate(values, net, simulation=sim)
    ledger = exp.collateral[0]
    assert ledger.pending[0, 0] == pytest.approx(80)
    assert ledger.collva_rate[0, 0] == pytest.approx(0.005 * 100)
    assert ledger.balance[1, 0] == pytest.approx(80 * np.exp(0.025))
    assert ledger.collva_rate[1, 0] == pytest.approx(
        0.005 * (100 - ledger.balance[1, 0])
    )
    trapped = ExposureCalculator.calculate(
        values, replace(net, csa=replace(csa, reuse_received=False)), simulation=sim
    )
    assert trapped.funding_positive[1, 0] == 100
    np.testing.assert_allclose(trapped.collateral[0].collva_rate, ledger.collva_rate)


def test_clean_references_survive_netting_and_incremental_portfolio(market):
    sim = _paths(market, [END, YEAR2])
    book = Portfolio(
        [
            Position(_fixed_swap(SOFR), 1, "a"),
            Position(_fixed_swap(ICP), -2, "b"),
            Position(_fixed_swap(SOFR), 3, "c"),
        ]
    )
    csa = CSA(eligible_collateral=(PESO,), call_days=365)
    first = Counterparty("one", (NettingSet(("a", "b"), True, csa=csa),))
    second = Counterparty("two", (NettingSet(("c",), csa=csa),))
    cps = (first, second)
    full = XVACalculator.portfolio(book, cps, simulation=sim)
    assert full.collva > 0
    assert full.collva == pytest.approx(4 * full.by_counterparty["one"].collva)
    values = book.valuate_scenarios(sim)
    assert values.select(values.dates, ("b", "a")).collateral_indices == (ICP, SOFR)
    diff = XVACalculator.incremental(values, cps, "a", simulation=sim)
    assert diff.collva == pytest.approx(full.by_counterparty["one"].collva)
    other = XVACalculator.incremental(book, first, "b", simulation=sim)
    assert other.collva == pytest.approx(0)
    assert np.sum(diff.collva_steps) == pytest.approx(diff.total)


def test_invalid_and_ambiguous_terms(market):
    with pytest.raises(ValueError, match="matching overnight"):
        EligibleCollateral(CLP, SOFR)
    with pytest.raises(ValueError, match="finite"):
        replace(PESO, remuneration_spread=np.nan)
    with pytest.raises(ValueError, match="alone"):
        CSA(collateral_index=ICP, eligible_collateral=(PESO,))
    with pytest.raises(ValueError, match="Duplicate"):
        CSA(eligible_collateral=(PESO, PESO))
    with pytest.raises(ValueError, match="substitution"):
        CSA(substitution_mode="UNKNOWN")
    dates = [END, YEAR2]
    sim = _paths(market, dates)
    csa = CSA(eligible_collateral=(PESO,), call_days=365)
    net = NettingSet(("a",), csa=csa)
    values = _profile(sim, [1, 2, 0])
    with pytest.raises(ValueError, match="collateral_indices"):
        ExposureCalculator.calculate(
            replace(values, collateral_indices=None), net, simulation=sim
        )
    with pytest.raises(ValueError, match="matching Q"):
        ExposureCalculator.calculate(replace(values, measure="P"), net, simulation=sim)
    with pytest.raises(ValueError, match="Q paths"):
        XVACalculator.calculate(
            values,
            SurvivalCurve.from_flat_hazard(T, 0.03, measure="P"),
            sets=net,
            simulation=sim,
            allow_mixed=True,
        )
    with pytest.raises(ValueError, match="matching Q"):
        ctd_discount_curve(market, [PESO], [END, YEAR3], simulation=sim)


def test_lagged_choice_targets_the_period_after_settlement(market):
    _crossing(market)
    # USD is cheaper only during the first year, before any cash settles.
    paths = _paths(market, [END, YEAR2])
    values = _profile(paths, [100, 100, 0])
    csa = CSA(eligible_collateral=(DOLLAR, PESO), call_days=365, settlement_days=365)
    group = NettingSet(values.ids, csa=csa)
    exposure = ExposureCalculator.calculate(values, group, simulation=paths)
    ledger = exposure.collateral[0]
    np.testing.assert_allclose(ledger.asset_balances[1, 0], [0, 100])
    assert ledger.collva_rate[0, 0] == 0


def test_daily_cash_matches_sofr_and_spread_only_changes_increment(market):
    sim = _paths(market, [T + timedelta(days=i) for i in range(1, 6)])
    values = _profile(sim, [1e9, 1e9, -1e9, 1e9, -1e9, 0], SOFR)
    matched = CSA(eligible_collateral=(DOLLAR,))
    plus = CSA(eligible_collateral=(replace(DOLLAR, remuneration_spread=0.002),))
    regular, higher = [
        XVACalculator.calculate(
            values, sets=NettingSet(values.ids, csa=terms), simulation=sim
        )
        for terms in (matched, plus)
    ]
    np.testing.assert_array_equal(regular.collva_steps, 0)
    expected = (
        -values.mtm[:-1, 0, 0] * 0.002 * (-np.diff(values.discounts[:, 0])) / 0.06
    )
    np.testing.assert_allclose(higher.collva_steps, expected, rtol=1e-10)
