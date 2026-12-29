"""Unit tests for Repo and Pacto secured-financing instruments."""

from datetime import timedelta

import pytest

from fintoolsom.fixedIncome import (
    CLBond,
    CollateralItem,
    Coupon,
    Coupons,
    Deposit,
    InternationalBond,
    Pacto,
    Repo,
    RepoSide,
    agreement_margin_summary,
)
from fintoolsom.derivatives import Calculator
from fintoolsom.market import Currency
from fintoolsom.portfolio import Portfolio, Position
from fintoolsom.rates import (
    CLP_DEPOSIT,
    ICP_CONVENTION,
    USD_DEPOSIT,
    Linear,
    Rate,
    RateConvention,
)
from fintoolsom.dates import Actual365
from fintoolsom.risk import (
    StressScenario,
    portfolio_dv01,
    portfolio_fx_delta,
    stress_test,
)
from tests.integration.test_market_simulation import (
    END,
    ICP,
    T,
    USDCLP,
    market as market,
)

CLP = Currency.CLP
USD = Currency.USD


def _intl_bond(notional=100_000.0, ccy="usd"):
    d1 = T + timedelta(days=180)
    d2 = END
    return InternationalBond(
        Coupons(
            [
                Coupon(0, 2.5, 100, T, d1, ICP_CONVENTION),
                Coupon(100, 2.5, 100, d1, d2, ICP_CONVENTION),
            ]
        ),
        ccy,
        notional,
    )


def _cl_bond(notional=100_000_000.0, ccy="clp"):
    d1 = T + timedelta(days=180)
    d2 = END
    return CLBond(
        Coupons(
            [
                Coupon(0, 3.0, 100, T, d1, ICP_CONVENTION),
                Coupon(100, 3.0, 100, d1, d2, ICP_CONVENTION),
            ]
        ),
        ccy,
        notional,
    )


def test_pacto_clp_monthly_and_usd_annual_conventions():
    start = T - timedelta(days=15)
    end = T + timedelta(days=15)

    pacto_clp = Pacto(
        side=RepoSide.ASSET,
        currency=CLP,
        start_date=start,
        end_date=end,
        purchase_price=1_000_000.0,
        rate=0.005,  # 0.5% monthly (Act/30)
        collateral=(_cl_bond(),),
    )
    assert pacto_clp.resolved_rate.rate_convention == CLP_DEPOSIT
    # 15 days / 30 * 0.005 = 0.0025 -> 2,500 CLP accrued
    assert pacto_clp.accrued_interest(T) == pytest.approx(2_500.0)
    assert pacto_clp.cash_value(T) == pytest.approx(1_002_500.0)
    # Full 30 days -> 5,000 CLP
    assert pacto_clp.computed_repurchase_price == pytest.approx(1_005_000.0)

    pacto_usd = Pacto(
        side=RepoSide.LIABILITY,
        currency=USD,
        start_date=start,
        end_date=end,
        purchase_price=100_000.0,
        rate=0.06,  # 6% annual (Act/360)
        collateral=(Deposit("DAP01", "usd", END, 110_000.0),),
    )
    assert pacto_usd.resolved_rate.rate_convention == USD_DEPOSIT
    # 15 / 360 * 0.06 * 100_000 = 250 USD, signed negative for LIABILITY
    assert pacto_usd.accrued_interest(T) == pytest.approx(250.0)
    assert pacto_usd.cash_value(T) == pytest.approx(-100_250.0)

    # Custom configurable rate convention
    custom_rc = RateConvention(Linear(), Actual365())
    pacto_custom = Pacto(
        side=RepoSide.ASSET,
        currency=CLP,
        start_date=start,
        end_date=end,
        purchase_price=1_000_000.0,
        rate=Rate(custom_rc, 0.073),
    )
    assert pacto_custom.accrued_interest(T) == pytest.approx(
        1_000_000.0 * 0.073 * 15 / 365
    )


def test_repo_and_pacto_collateral_type_validation_and_multi_bond_basket(market):
    b1 = _intl_bond(100_000.0)
    b2 = _intl_bond(50_000.0)
    clb = _cl_bond()
    dep = Deposit("DAP", "clp", END, 50_000_000.0)

    repo = Repo(
        side=RepoSide.ASSET,
        currency=USD,
        start_date=T,
        end_date=T + timedelta(days=30),
        purchase_price=140_000.0,
        rate=0.05,
        collateral=(
            CollateralItem(b1, quantity=1.0, haircut=0.05),
            CollateralItem(b2, quantity=1.0, haircut=0.10),
        ),
    )
    assert len(repo.collateral) == 2
    gross = repo.collateral_value(market, USD, apply_haircuts=False)
    net = repo.collateral_value(market, USD, apply_haircuts=True)
    assert 0.0 < net < gross
    assert repo.coverage_ratio(market) == pytest.approx(net / 140_000.0)
    assert repo.margin_excess(market) == pytest.approx(net - 140_000.0)
    assert repo.encumbrance_summary() == [(b1, 1.0), (b2, 1.0)]

    # Mismatched collateral types are rejected
    with pytest.raises(TypeError, match="InternationalBond"):
        Repo(RepoSide.ASSET, USD, T, T + timedelta(days=7), 100.0, collateral=(clb,))
    with pytest.raises(TypeError, match="InternationalBond"):
        Repo(RepoSide.ASSET, USD, T, T + timedelta(days=7), 100.0, collateral=(dep,))
    with pytest.raises(TypeError, match="CLBond, Deposit"):
        Pacto(RepoSide.ASSET, CLP, T, T + timedelta(days=7), 100.0, collateral=(b1,))

    # Pacto supports mixed CLBond + Deposit basket
    pacto = Pacto(
        side=RepoSide.LIABILITY,
        currency=CLP,
        start_date=T,
        end_date=T + timedelta(days=14),
        purchase_price=100_000_000.0,
        rate=0.004,
        collateral=(
            CollateralItem(clb, quantity=1.0, haircut=0.05),
            CollateralItem(dep, quantity=1.0, haircut=0.02),
        ),
    )
    assert pacto.collateral_value(market, CLP, apply_haircuts=True) > 0.0
    assert pacto.encumbrance_summary() == [(clb, -1.0), (dep, -1.0)]


def test_repo_from_collateral_and_fx_risk_only(market):
    b = _intl_bond(100_000.0)
    start = T - timedelta(days=10)
    end = T + timedelta(days=20)
    repo_asset = Repo.from_collateral(
        side=RepoSide.ASSET,
        currency=USD,
        start_date=start,
        end_date=end,
        collateral=[CollateralItem(b, quantity=1.0, haircut=0.05)],
        market=market,
        rate=0.05,
        fx_mode="spot",
    )
    pacto_clp = Pacto(
        side=RepoSide.LIABILITY,
        currency=CLP,
        start_date=start,
        end_date=end,
        purchase_price=50_000_000.0,
        rate=0.004,
        fx_mode="spot",
    )
    book = Portfolio(
        [
            Position(repo_asset, trade_id="repo_usd"),
            Position(pacto_clp, trade_id="pacto_clp"),
        ]
    )
    spot = market.get_fx_rate(T, USDCLP).value
    expected_usd = repo_asset.cash_value(T)
    assert Calculator.valuate(repo_asset, market, CLP) == pytest.approx(
        expected_usd * spot
    )
    assert Calculator.valuate(pacto_clp, market, CLP) == pytest.approx(
        pacto_clp.cash_value(T)
    )

    # FX risk: USD repo has exact spot_equivalent == cash_value in USD; CLP pacto has 0
    fx = portfolio_fx_delta(book, market, CLP)
    assert fx.spot_equivalent_by_position[USDCLP][0] == pytest.approx(
        expected_usd, rel=1e-9
    )
    assert fx.spot_equivalent_by_position[USDCLP][1] == pytest.approx(0.0, abs=1e-9)

    # Stress test FX +10%
    pnl = stress_test(
        book, market, CLP, [StressScenario("fx+10", fx_returns={USDCLP: 0.10})]
    )
    assert pnl["fx+10"][0] == pytest.approx(expected_usd * spot * 0.10)
    assert pnl["fx+10"][1] == pytest.approx(0.0)

    # Spot-FX accrued mode has strictly zero interest-rate DV01
    dv = portfolio_dv01(book, market, CLP)
    assert dv.total_parallel == pytest.approx(0.0, abs=1e-10)
    for val in dv.totals.values():
        assert val == pytest.approx(0.0, abs=1e-10)


def test_open_repo_discounted_mode_and_boundaries(market):
    open_repo = Repo(
        side=RepoSide.ASSET,
        currency=USD,
        start_date=T - timedelta(days=5),
        end_date=None,
        purchase_price=50_000.0,
        rate=0.04,
        is_open=True,
        notice_days=2,
    )
    assert open_repo.effective_end_date(T) == T + timedelta(days=2)
    assert open_repo.cash_value(T) > 50_000.0

    # Matured & pre-start boundaries
    matured = Repo(
        side=RepoSide.ASSET,
        currency=USD,
        start_date=T - timedelta(days=10),
        end_date=T,
        purchase_price=50_000.0,
        rate=0.05,
    )
    assert matured.cash_value(T) == 0.0
    assert matured.valuate(market, CLP) == 0.0

    fwd_start = Repo(
        side=RepoSide.LIABILITY,
        currency=USD,
        start_date=T + timedelta(days=5),
        end_date=T + timedelta(days=35),
        purchase_price=50_000.0,
        rate=0.05,
        include_forward_start=False,
    )
    assert fwd_start.cash_value(T) == 0.0
    fwd_start_inc = Repo(
        side=RepoSide.LIABILITY,
        currency=USD,
        start_date=T + timedelta(days=5),
        end_date=T + timedelta(days=35),
        purchase_price=50_000.0,
        rate=0.05,
        include_forward_start=True,
    )
    assert fwd_start_inc.cash_value(T) == -50_000.0

    # Discounted MTM mode responds to discount curve
    disc_repo = Repo(
        side=RepoSide.ASSET,
        currency=CLP,
        start_date=T,
        end_date=END,
        purchase_price=1_000_000.0,
        rate=0.05,
        valuation_mode="discounted",
    )
    dv = portfolio_dv01(Portfolio([disc_repo]), market, CLP)
    assert dv.totals[ICP] < 0.0


def test_gmra_agreement_margin_summary(market):
    b1 = _intl_bond(100_000.0)
    b2 = _intl_bond(100_000.0)
    r1 = Repo(
        side=RepoSide.ASSET,
        currency=USD,
        start_date=T,
        end_date=T + timedelta(days=30),
        purchase_price=120_000.0,  # under-collateralized vs ~101k bond
        rate=0.05,
        collateral=(CollateralItem(b1, haircut=0.05),),
        master_agreement_id="GMRA-MS",
    )
    r2 = Repo(
        side=RepoSide.LIABILITY,
        currency=USD,
        start_date=T,
        end_date=T + timedelta(days=30),
        purchase_price=50_000.0,
        rate=0.05,
        collateral=(CollateralItem(b2, quantity=0.5, haircut=0.05),),
        master_agreement_id="GMRA-MS",
    )
    summary = agreement_margin_summary(
        [r1, r2], market, USD, margin_threshold=1_000.0, mta=500.0
    )
    assert summary.master_agreement_id == "GMRA-MS"
    assert summary.net_cash_exposure == pytest.approx(70_000.0)
    assert summary.net_margin_excess < 0.0
    assert summary.margin_call > 0.0

    # Trades from different master agreements cannot be combined
    r_other = Repo(
        side=RepoSide.ASSET,
        currency=USD,
        start_date=T,
        end_date=T + timedelta(days=30),
        purchase_price=10_000.0,
        master_agreement_id="GMRA-BOFA",
    )
    with pytest.raises(ValueError, match="master_agreement_id"):
        agreement_margin_summary([r1, r_other], market, USD)
