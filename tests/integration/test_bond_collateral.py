"""Contract, ownership and settlement checks for cash versus bond VM."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from fintoolsom.derivatives import Forward
from fintoolsom.fixedIncome import CLBond, Coupon, Coupons, InternationalBond
from fintoolsom.market import Currency, FX_Rate
from fintoolsom.models import GaussianSpreadModel, HullWhite1F, InflationModel
from fintoolsom.portfolio import Portfolio
from fintoolsom.rates import ICP_CONVENTION, InterpolationMethod, PillarCurve
from fintoolsom.risk import (
    CSA,
    BondCollateralMethod,
    EligibleBondCollateral,
    ExposureCalculator,
    NettingSet,
    XVACalculator,
    bond_forward_price,
    ctd_discount_curve,
)
from fintoolsom.simulation import MarketSimulator, ModelSet, SimulationGrid
from tests.integration.test_collva import DOLLAR, PESO, _paths, _profile
from tests.integration.test_market_simulation import (
    END,
    ICP,
    SOFR,
    T,
    UFCLP,
    USDCLP,
    extend_with_cpi,
    flat,
    last_known_uf_date,
    market as market,
    models,
    relativedelta,
)
from tests.integration.test_portfolio_risk import D, bond

D2 = D + timedelta(days=30)
D3 = D2 + timedelta(days=30)


def exposure(sim, marks, assets, **terms):
    csa = CSA(eligible_collateral=assets, **terms)
    return ExposureCalculator.calculate(
        _profile(sim, marks), NettingSet(("a",), csa=csa), simulation=sim
    )


@pytest.mark.parametrize("cls", [InternationalBond, CLBond])
def test_dirty_forward_after_amortization_and_coupon(market, cls):
    security = cls(
        Coupons(
            [
                Coupon(40, 3, 100, T, D, ICP_CONVENTION),
                Coupon(60, 5, 60, D, END, ICP_CONVENTION),
            ]
        ),
        "usd",
        2_000_000,
    )
    a = EligibleBondCollateral(security, repo_curve_key=SOFR)
    pv = 43 * np.exp(-0.035 * 30 / 365) + 65 * np.exp(-0.035)
    assert bond_forward_price(a, market, T) == pytest.approx(pv)
    expected = (pv - 43 * np.exp(-0.04 * 30 / 365)) * np.exp(0.04 * 60 / 365)
    assert bond_forward_price(a, market, D2) == pytest.approx(expected)
    assert bond_forward_price(
        replace(a, repo_curve_key=None, repo_rate=0.04), market, D2
    ) == pytest.approx(expected)
    with pytest.raises(ValueError, match="maturity"):
        bond_forward_price(a, market, END)


@pytest.mark.parametrize("mode", ["FULL", "INCREMENTAL_ONLY"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_switch_and_return_by_asset(market, mode, sign):
    # USD repo beats CLP cash for the first 30 days only.
    market.set_curve(
        SOFR,
        PillarCurve.from_dfs(
            T,
            [D, D2, END],
            np.exp(-np.array([0.06 * 30, 0.06 * 30, 0.06 * 30]) / 365),
            InterpolationMethod.PiecewiseConstant,
        ),
    )
    a = EligibleBondCollateral(bond("usd"), haircut=0.1, repo_curve_key=SOFR)
    sim = _paths(market, [D, D2, D3])
    ledger = exposure(
        sim,
        sign * np.array([100, 150, 30, -40]),
        (a, PESO),
        call_days=30,
        substitution_mode=mode,
    ).collateral[0]
    np.testing.assert_allclose(
        ledger.effective[:, 0], sign * np.array([100, 150, 30, -40])
    )
    face = ledger.asset_balances[0, 0, 0]
    assert ledger.balance[0, 0] == pytest.approx(sign * 100 / 0.9)
    assert ledger.asset_balances[0, 0, 1] == 0
    assert ledger.asset_balances[1, 0, 0] == pytest.approx(
        0 if mode == "FULL" else face
    )
    assert ledger.asset_calls[1, 0, 0] == pytest.approx(-face if mode == "FULL" else 0)
    assert ledger.asset_balances[2, 0, 1] == pytest.approx(sign * 30)
    assert ledger.asset_balances[-1, 0, 1] == pytest.approx(-sign * 40)


def test_full_substitution_even_when_net_call_below_mta(market):
    market.set_curve(
        SOFR,
        PillarCurve.from_dfs(
            T,
            [D, END],
            np.exp(-np.array([0.01, 0.1])),
            InterpolationMethod.PiecewiseConstant,
        ),
    )
    a = EligibleBondCollateral(bond("usd"), repo_rate=0.12)
    sim = _paths(market, [D, D2])
    ledger = exposure(
        sim, [100, 100, 0], (DOLLAR, a), call_days=30, mta_own=5
    ).collateral[0]
    assert ledger.calls[1, 0] == 0
    assert ledger.asset_calls[1, 0, 0] < 0 < ledger.asset_calls[1, 0, 1]
    assert ledger.asset_balances[1, 0, 0] == pytest.approx(0)


@pytest.mark.parametrize("reuse", [True, False])
def test_haircuts_credit_and_repo_funding(market, reuse):
    a = EligibleBondCollateral(
        bond(), haircut=0.2, fx_haircut=0.1, repo_haircut=0.4, repo_rate=0.08
    )
    e = exposure(
        _paths(market, [D, END]),
        [100, 100, 0],
        (a,),
        call_days=365,
        haircut=0.05,
        reuse_received=reuse,
    )
    ledger = e.collateral[0]
    gross = 100 / (0.8 * 0.9 * 0.95)
    assert ledger.balance[0, 0] == pytest.approx(gross)
    assert ledger.effective[0, 0] == pytest.approx(100)
    assert e.funding_positive[0, 0] == pytest.approx(100 - gross * 0.6 * reuse)
    assert ledger.collva_rate[0, 0] == pytest.approx(-gross * 0.6 * 0.02 * reuse)
    assert ledger.asset_balances[-1, 0, 0] == 0


def test_poster_funds_full_price_and_ranking_uses_marginal_spread(market):
    a = EligibleBondCollateral(bond(), haircut=0.2, repo_rate=0.065)
    sim = _paths(market, [D, END])
    terms = dict(call_days=365, reuse_received=False)
    e = exposure(sim, [-100, -100, 0], (a, DOLLAR), **terms)
    assert e.collateral[0].balance[0, 0] == pytest.approx(-125)
    assert e.funding_positive[0, 0] == pytest.approx(25)
    assert e.collateral[0].collva_rate[0, 0] == pytest.approx(125 * 0.005)
    expensive = exposure(
        sim, [-100, -100, 0], (a, DOLLAR), ctd_funding_spread=0.02, **terms
    )
    assert expensive.collateral[0].asset_values[0, 0, 1] == pytest.approx(-100)


def test_lag_and_mpor_reprice_same_face_after_coupon(market):
    a = EligibleBondCollateral(bond(), 0.25, repo_rate=0.07)
    lag = T + timedelta(days=10)
    sim = _paths(market, [lag, D, D2])
    ledger = exposure(
        sim, [-75, -75, 0, 0], (a,), call_days=90, settlement_days=10, mpor_days=20
    ).collateral[0]
    assert ledger.balance[0, 0] == 0
    assert ledger.pending[0, 0] == pytest.approx(-75)
    assert ledger.collva_rate[0, 0] == 0
    face = -100 / a.position.valuate(market, Currency.CLP)
    assert ledger.asset_balances[1, 0, 0] == pytest.approx(face)
    assert ledger.effective[1, 0] == 0
    assert ledger.effective[2, 0] == pytest.approx(
        0.75 * face * 1.05 * np.exp(-0.06 * 335 / 365)
    )


@pytest.mark.parametrize("method", list(BondCollateralMethod))
def test_return_methods_coupon_and_maturity(market, method):
    a = EligibleBondCollateral(
        bond("usd"), method=method, z_spread_bps=150, repo_rate=0.045
    )
    sim = _paths(market, [D, END])
    ledger = exposure(sim, [-100, -100, 0], (a,), call_days=365).collateral[0]
    dt = 30 / 365
    expected = {
        "FORWARD_CARRY": 0.01,
        "YIELD_CARRY": 0.015,
        "TOTAL_RETURN": (np.exp(0.05 * dt) - np.exp(0.035 * dt)) / dt,
    }
    assert ledger.collva_rate[0, 0] == pytest.approx(100 * expected[method])
    assert ledger.asset_balances[2, 0, 0] == 0
    assert ledger.effective[2, 0] == 0
    assert np.isfinite(ledger.collva_rate).all()


def test_total_return_decision_precedes_realized_returns(market):
    a = EligibleBondCollateral(
        bond("usd"), method="TOTAL_RETURN", expected_return=0.055
    )
    sim = MarketSimulator(models()).simulate(market, [D, D2], 48, seed=2)
    ledger = exposure(sim, [-100, -100, 0], (a, DOLLAR), call_days=30).collateral[0]
    np.testing.assert_allclose(ledger.asset_values[0, :, 0], -100)
    assert np.ptp(ledger.collva_rate[0]) > 1
    low = replace(a, expected_return=0.0)
    cash = exposure(sim, [-100, -100, 0], (low, DOLLAR), call_days=30).collateral[0]
    np.testing.assert_allclose(cash.asset_values[0, :, 1], -100)
    receiver = exposure(sim, [100, 100, 0], (a,), call_days=30)
    np.testing.assert_allclose(receiver.funding_positive[0], 100)
    np.testing.assert_allclose(receiver.collateral[0].collva_rate, 0)


def test_uf_inflation_and_issuer_curve(market):
    market.set_curve(Currency.CLF, flat(0.02))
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
    )
    sim = MarketSimulator(spec).simulate(market, [D, END], 3, seed=42)
    a = EligibleBondCollateral(
        bond("uf", CLBond), 0.05, method="YIELD_CARRY", z_spread_bps=50
    )
    ledger = exposure(sim, [-95, -100, 0], (a,), call_days=365).collateral[0]
    np.testing.assert_allclose(ledger.collva_rate[0], 0.5, atol=0.001)
    for p in range(3):
        price = a.position.valuate(sim.get_market(D, p), Currency.CLP)
        assert ledger.balance[1, p] == pytest.approx(
            ledger.asset_balances[0, p, 0] * price
        )


def test_contract_grid_maturity_fallback_and_xva(market):
    a = EligibleBondCollateral(bond(), 0.1, repo_rate=0.08)
    long = END + timedelta(days=365)
    csa = CSA(eligible_collateral=(a, PESO), call_days=365)
    book = Portfolio([Forward(1, 1100, long, True, USDCLP)])
    grid = SimulationGrid.from_portfolio(book, T, agreements=(csa,))
    assert D in grid.dates
    paths = _paths(market, grid)
    result = XVACalculator.calculate(
        book, sets=NettingSet(book.ids, csa=csa), simulation=paths
    )
    assert result.collva > 0
    ledger = exposure(
        paths, [-100, -100, -100, 0], (a, PESO), call_days=365
    ).collateral[0]
    assert ledger.asset_values[2, 0, 1] == pytest.approx(-100)
    with pytest.raises(ValueError, match="No eligible"):
        exposure(paths, [-100, -100, -100, 0], (a,), call_days=365)


def test_forward_discount_curve(market):
    a = EligibleBondCollateral(bond("usd"), 0.2, repo_rate=0.045)
    grid = [D, END]
    for sim in (None, _paths(market, grid)):
        curve = ctd_discount_curve(market, (a, DOLLAR), grid, simulation=sim)
        assert curve.get_df(END) == pytest.approx(np.exp(-0.06 - 0.01 / 0.8))
    with pytest.raises(ValueError, match="directional"):
        ctd_discount_curve(market, (replace(a, method="YIELD_CARRY"),), grid)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"method": "TOTAL_RETURN"},
        {"repo_rate": np.nan},
        {"repo_rate": 0.05, "haircut": 1},
        {"repo_rate": 0.05, "repo_haircut": -0.1},
        {"repo_rate": 0, "fx_haircut": np.inf},
        {"repo_curve_key": SOFR},
        {"repo_curve_key": ICP, "repo_rate": 0.05},
        {"repo_rate": 0.05, "expected_return": 0.03},
        {"discount_curve_key": SOFR, "repo_rate": 0.05},
    ],
)
def test_invalid_terms(kwargs):
    with pytest.raises(ValueError):
        EligibleBondCollateral(bond(), **kwargs)


def test_floating_bond_uses_fixings_and_contract_dates(market):
    from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
    from fintoolsom.derivatives.swaps import overnight_leg

    adj = ModifiedFollowingConvention(ICP.calendar)
    leg = overnight_leg(1000, T, Term(1, TermUnit.Y, adj), "QUARTERLY", adj, ICP)
    a = EligibleBondCollateral(
        InternationalBond(leg, "clp", 1000), method="YIELD_CARRY", repo_curve_key=ICP
    )
    csa = CSA(eligible_collateral=(a, PESO), call_days=60)
    book = Portfolio([Forward(1, 1000, END, True, USDCLP)])
    grid = SimulationGrid.from_portfolio(book, T, agreements=(csa,))
    assert leg.payment_dates[0] in grid.dates
    sim = MarketSimulator(models()).simulate(market, grid, 5, seed=4)
    ledger = exposure(
        sim, [-100] * (len(grid.dates)) + [0], (a,), call_days=60
    ).collateral[0]
    assert np.isfinite(ledger.collva_rate).all()
    assert bond_forward_price(a, market, leg.payment_dates[0]) == pytest.approx(100)


@pytest.mark.parametrize("mode", ["FULL", "INCREMENTAL_ONLY"])
def test_redeeming_before_settlement_requires_replacement(market, mode):
    a = EligibleBondCollateral(bond(), repo_rate=0.07)
    lag = timedelta(days=10)
    next_call = END - timedelta(days=5)
    sim = _paths(market, [T + lag, D, next_call, END, next_call + lag, END + lag])
    ledger = exposure(
        sim,
        [100] * 7,
        (a, PESO),
        call_days=360,
        settlement_days=10,
        substitution_mode=mode,
    ).collateral[0]
    assert ledger.asset_balances[1, 0, 0] > 0
    np.testing.assert_allclose(ledger.asset_calls[3, 0], [0, 100])
    assert ledger.effective[4, 0] == 0
    assert ledger.effective[5, 0] == pytest.approx(100)


def test_default_path_loses_coverage_and_owner_receives_recovery(market):
    from fintoolsom.credit import SurvivalCurve

    hazard = SurvivalCurve.from_flat_hazard(T, 0.05, measure="Q", recovery_rate=0.4)
    a = EligibleBondCollateral(
        bond(),
        method="TOTAL_RETURN",
        expected_return=0.10,
        survival=hazard,
        default_rows=(1, 3),
    )
    sim = _paths(market, [D, D2], n=2)
    ledger = exposure(
        sim,
        [-100, -100, 0],
        (a, PESO),
        call_days=30,
        substitution_mode="INCREMENTAL_ONLY",
    ).collateral[0]
    np.testing.assert_allclose(ledger.asset_values[0, :, 0], -100)
    np.testing.assert_allclose(ledger.asset_values[1, 0], [0, -100])
    np.testing.assert_allclose(ledger.asset_values[1, 1], [-100, 0])
    dt = 30 / 365
    initial = a.position.valuate(market, Currency.CLP)
    assert ledger.collva_rate[0, 0] * dt == pytest.approx(
        100 * (0.4 / initial - np.exp(0.06 * dt))
    )
    assert np.isfinite(ledger.collva_rate).all()
    with pytest.raises(ValueError, match="survival"):
        replace(a, survival=None)


def test_cash_and_bond_per_asset_haircuts(market):
    cash = replace(DOLLAR, haircut=0.1, fx_haircut=0.2)
    a = EligibleBondCollateral(bond(), repo_rate=0.01, haircut=0.1)
    sim = _paths(market, [D, END])
    for assets in ((cash,), (a, cash)):
        ledger = exposure(sim, [72, 72, 0], assets, call_days=365).collateral[0]
        assert ledger.asset_values[0, 0, -1] == pytest.approx(100)
        assert ledger.effective[0, 0] == pytest.approx(72)
        for paths in (None, sim):
            curve = ctd_discount_curve(market, assets, [D, END], simulation=paths)
            assert curve.get_df(END) == pytest.approx(np.exp(-0.06 - 0.005 / 0.72))


def test_stochastic_issuer_reprices_posted_face_without_changing_fixed_repo(market):
    from fintoolsom.market import CurveKey
    from fintoolsom.risk_factors import AdditiveSpread

    issuer = CurveKey("CLP issuer", Currency.CLP)
    market.set_curve(issuer, flat(0.08))
    spec = (
        ModelSet()
        .add_curve(ICP, HullWhite1F(sigma=0))
        .add_derived_curve(
            issuer, ICP, AdditiveSpread(), GaussianSpreadModel(sigma=0.02)
        )
    )
    paths = MarketSimulator(spec).simulate(market, [D, D2], 12, seed=55)
    a = EligibleBondCollateral(bond(), discount_curve_key=issuer, repo_rate=0.07)
    ledger = exposure(paths, [-100, -100, 0], (a,), call_days=60).collateral[0]
    np.testing.assert_allclose(ledger.collva_rate[0], 1)
    assert np.ptp(ledger.balance[1]) > 0
    np.testing.assert_array_equal(ledger.asset_balances[0], ledger.asset_balances[1])
    for p in range(paths.n_paths):
        df = paths.get_market(D, p).curves[issuer].get_df(END)
        assert ledger.balance[1, p] == pytest.approx(
            ledger.asset_balances[0, p, 0] * 1.05 * df
        )
