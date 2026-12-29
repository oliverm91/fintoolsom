"""Tests for portfolio sensitivities, KRD, CS01, JTD, Vega, Quote DV01, attribution, and risk reports."""

from datetime import timedelta

import numpy as np
import pytest

from fintoolsom.credit import CDS, SurvivalCurve
from fintoolsom.curve_builder import build_curves
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.derivatives import (
    Calculator,
    Call,
    Forward,
    Swaption,
    collar,
)
from fintoolsom.derivatives.swaps import FixedLeg, LegSide, OvernightLeg, Swap
from fintoolsom.fixedIncome import CLBond, Coupon, Coupons, Repo, RepoSide
from fintoolsom.market import (
    Currency,
    CurveKey,
    FX_Rate,
    PaymentFrequency,
    VolatilitySurface,
)
from fintoolsom.models import GaussianSpreadModel, HullWhite1F
from fintoolsom.portfolio import BondPosition, Portfolio, Position
from fintoolsom.rates import (
    ICP_CONVENTION,
    InterpolationMethod,
    Rate,
)
from fintoolsom.risk import (
    CCP,
    Counterparty,
    XVACosts,
    build_portfolio_risk_report,
    portfolio_cs01,
    portfolio_dv01,
    portfolio_fx_delta,
    portfolio_jtd,
    portfolio_key_rate_dv01,
    portfolio_quote_dv01,
    portfolio_risk,
    portfolio_risk_attribution,
    portfolio_vega,
    xva_cs01,
    xva_sensitivities,
)
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import MarketSimulator, ModelSet, SimulationGrid
from tests.integration.test_market_simulation import (
    END,
    ICP,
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

CLP = Currency.CLP
USD = Currency.USD
UF = Currency.CLF
D = T + timedelta(days=30)


def _clp_swap():
    adj = ModifiedFollowingConvention(ICP.calendar)
    term = Term(2, TermUnit.Y, adj)
    fix = FixedLeg.from_term(
        1_000_000.0,
        T,
        term,
        "SEMIANNUAL",
        adj,
        Rate(ICP_CONVENTION, 0.05),
        currency=CLP,
    )
    flt = OvernightLeg.from_term(
        1_000_000.0,
        T,
        term,
        "SEMIANNUAL",
        adj,
        index=ICP,
    )
    return Swap(receive_leg=fix, pay_leg=flt, collateral_index=None)


def _cl_bond(notional=1_000_000.0, ccy="clp"):
    d1 = T + timedelta(days=180)
    d2 = END
    return CLBond(
        Coupons(
            [
                Coupon(0, 2.5, 100, T, d1, ICP_CONVENTION),
                Coupon(100, 2.5, 100, d1, d2, ICP_CONVENTION),
            ]
        ),
        ccy,
        notional,
    )


def test_parallel_dv01_clbond_vs_swap_and_model_set(market):
    btp_key = CurveKey("BTP", CLP)
    market.set_curve(btp_key, flat(0.055))
    swap = _clp_swap()
    bond_icp = BondPosition(_cl_bond(), discount_curve_key=None, trade_id="bond_icp")
    bond_btp = BondPosition(_cl_bond(), discount_curve_key=btp_key, trade_id="bond_btp")
    book = Portfolio([Position(swap, trade_id="swap"), bond_icp, bond_btp])

    # Independent curves (models=None)
    res_ind = portfolio_dv01(book, market, CLP, include_convexity=True)
    # Swap DV01 matches analytical fixed-leg DV01 closely
    leg_dv01 = Calculator.get_leg_dv01(swap, LegSide.RECEIVE, market, CLP)
    assert res_ind.by_position[ICP][0] == pytest.approx(leg_dv01, rel=2e-2)
    # bond_icp moves on ICP, bond_btp moves only on btp_key
    assert res_ind.by_position[ICP][1] < 0.0
    assert res_ind.by_position[ICP][2] == pytest.approx(0.0, abs=1e-10)
    assert res_ind.by_position[btp_key][2] < 0.0
    assert res_ind.by_position[btp_key][0] == pytest.approx(0.0, abs=1e-10)
    assert res_ind.convexity[ICP] > 0.0

    # Spread-preserving ModelSet: bumping ICP propagates to BTP!
    spec = (
        ModelSet()
        .add_curve(ICP, HullWhite1F())
        .add_derived_curve(
            btp_key, ICP, AdditiveSpread(), GaussianSpreadModel(sigma=0.01)
        )
    )
    res_mod = portfolio_dv01(book, market, CLP, models=spec)
    assert res_mod.by_position[ICP][2] < 0.0  # bond_btp now contributes to ICP DV01!
    assert res_mod.by_position[btp_key][2] == pytest.approx(
        res_ind.by_position[btp_key][2], rel=1e-6
    )
    assert res_mod.to_dict()["currency"] == "CLP"
    assert len(res_mod.to_records()) == 3


def test_fx_delta_and_uf_shock(market):
    market.volatility_surfaces[USDCLP] = VolatilitySurface(
        [30, 365], [25, "atm", 75], [[0.15] * 3, [0.18] * 3], flat(0.035)
    )
    base = last_known_uf_date(T) - relativedelta(months=1)
    for d, u in extend_with_cpi({base: 40000}, 0.003).items():
        market.add_fx_rate(d, FX_Rate(UFCLP, u))
    market.set_curve(UF, flat(0.02))

    fwd = Forward(100_000.0, 900.0, END, True, USDCLP)
    opt = Call(100_000.0, 950.0, END, USDCLP)
    uf_bond = BondPosition(_cl_bond(1000.0, "clf"), trade_id="uf_bond")
    usd_repo = Repo(
        RepoSide.LIABILITY, USD, T, T + timedelta(days=30), 50_000.0, rate=0.05
    )

    book = Portfolio(
        [
            Position(fwd, trade_id="fwd"),
            Position(opt, trade_id="opt"),
            uf_bond,
            Position(usd_repo, trade_id="repo"),
        ]
    )
    fx = portfolio_fx_delta(book, market, CLP, include_gamma=True, include_uf=True)
    assert USDCLP in fx.totals
    assert UFCLP in fx.totals

    # Forward spot_equivalent ~ notional * df_usd * (cash/spot)
    assert fx.spot_equivalent_by_position[USDCLP][0] > 90_000.0
    # Option has positive delta and positive gamma
    assert fx.spot_equivalent_by_position[USDCLP][1] > 0.0
    assert fx.gamma_by_position[USDCLP][1] > 0.0
    # USD Liability Repo has exact spot_equivalent == -50,000 USD
    assert fx.spot_equivalent_by_position[USDCLP][3] == pytest.approx(
        -50_000.0, rel=1e-6
    )
    # UF bond has positive UF/CLP delta
    assert fx.totals[UFCLP] > 0.0


def test_key_rate_dv01_sums_to_parallel_dv01(market):
    swap = _clp_swap()
    bond = BondPosition(_cl_bond(), trade_id="b1")
    book = Portfolio([Position(swap, trade_id="s1"), bond])

    par = portfolio_dv01(book, market, CLP, curve_keys=[ICP])
    krd_zero = portfolio_key_rate_dv01(
        book,
        market,
        CLP,
        tenors=("6M", "1Y", "2Y", "5Y"),
        curve_keys=[ICP],
        basis="zero_tent",
    )
    assert krd_zero.parallel_sum[ICP] == pytest.approx(par.totals[ICP], rel=1e-4)

    krd_fwd = portfolio_key_rate_dv01(
        book, market, CLP, curve_keys=[ICP], basis="forward_bucket"
    )
    assert krd_fwd.parallel_sum[ICP] == pytest.approx(par.totals[ICP], rel=1e-4)
    assert len(krd_zero.to_records()) == 4


def test_cs01_and_jtd_for_bonds_and_cds(market):
    surv = SurvivalCurve.from_flat_spread(T, 0.015, recovery_rate=0.4)
    risky_bond = BondPosition(
        _cl_bond(100_000.0), survival=surv, trade_id="risky", counterparty="IssuerA"
    )
    z_bond = BondPosition(_cl_bond(100_000.0), z_spread_bps=120.0, trade_id="zbond")
    cds = CDS(T, END, 0.015, notional=100_000.0, buy_protection=True)

    book = Portfolio(
        [risky_bond, z_bond, Position(cds, trade_id="cds1", counterparty="IssuerA")]
    )
    cs = portfolio_cs01(book, market, CLP, cds_curves={"cds1": surv})
    # Bonds lose value when spread widens; long protection CDS gains value!
    assert cs.by_position[0] < 0.0
    assert cs.by_position[1] < 0.0
    assert cs.by_position[2] > 0.0

    jtd = portfolio_jtd(book, market, CLP, cds_curves={"cds1": surv})
    # Bonds lose on instant default; protection buyer CDS gains!
    assert jtd.jtd_pnl[0] < 0.0 and jtd.jtd_loss[0] > 0.0
    assert jtd.jtd_pnl[1] < 0.0
    assert jtd.jtd_pnl[2] > 0.0


def test_vega_for_fx_and_rate_options():
    from tests.unit.derivatives.test_rate_options import _build_multicurve_market

    m, sofr, icp = _build_multicurve_market()
    m.volatility_surfaces[USDCLP] = VolatilitySurface(
        [90, 365], [25, "atm", 75], [[0.14] * 3, [0.16] * 3], m.get_discount_curve(USD)
    )
    adj = ModifiedFollowingConvention(sofr.calendar)
    term = Term(1, TermUnit.Y, adj)
    expiry = m.t + timedelta(days=90)
    sw = Swaption.from_terms(
        1_000_000.0,
        0.035,
        expiry,
        term,
        sofr,
        PaymentFrequency.SEMIANNUAL,
        adj,
        payer=True,
        collateral_index=sofr,
    )
    cap_floor = collar(
        1_000_000.0,
        0.045,
        0.025,
        m.t,
        term,
        PaymentFrequency.QUARTERLY,
        adj,
        sofr,
        collateral_index=sofr,
        skip_first_period=True,
    )
    fx_opt = Call(100_000.0, 950.0, m.t + timedelta(days=180), USDCLP)
    book = Portfolio(
        [
            Position(fx_opt, trade_id="fx_opt"),
            Position(sw, trade_id="swaption"),
            Position(cap_floor.cap, trade_id="cap"),
        ]
    )

    vega = portfolio_vega(book, m, CLP, bucketed=True)
    assert vega.fx_totals[USDCLP] > 0.0
    assert vega.swaption_totals[sofr] > 0.0
    assert vega.cap_floor_totals[sofr] > 0.0
    assert vega.total > 0.0
    assert USDCLP in vega.fx_buckets
    assert sofr in vega.swaption_buckets
    assert sofr in vega.cap_floor_buckets

    # Verify sticky_vol vs backbone DV01 both run cleanly
    dv_back = portfolio_dv01(book, m, CLP, curve_keys=[sofr], vol_policy="backbone")
    dv_sticky = portfolio_dv01(book, m, CLP, curve_keys=[sofr], vol_policy="sticky_vol")
    assert np.isfinite(dv_back.totals[sofr])
    assert np.isfinite(dv_sticky.totals[sofr])


def test_quote_dv01_rebootstrap_matches_jacobian():
    from fintoolsom.market import (
        FixedLegSpec,
        FloatingLegSpec,
        IRSQuote,
        Market,
        QuotedSide,
    )

    adj = ModifiedFollowingConvention(ICP.calendar)
    m = Market(t=T, risk_free_index=ICP)
    quotes = [
        IRSQuote(
            quoted_side=QuotedSide.RECEIVE,
            term=Term(n, unit, adj),
            quote_date=T,
            spot_lag=0,
            adj_convention=adj,
            fixed_leg=FixedLegSpec(
                CLP, PaymentFrequency.SEMIANNUAL, adj, Rate(ICP_CONVENTION, r)
            ),
            floating_leg=FloatingLegSpec(
                CLP, PaymentFrequency.SEMIANNUAL, adj, ICP, Rate(ICP_CONVENTION, 0.0)
            ),
        )
        for n, unit, r in [
            (6, TermUnit.M, 0.050),
            (1, TermUnit.Y, 0.052),
            (2, TermUnit.Y, 0.055),
        ]
    ]
    build_curves(quotes, m, interp_method=InterpolationMethod.PiecewiseConstant)
    swap = quotes[-1].get_instrument()
    book = Portfolio([Position(swap, trade_id="s1")])

    q_reb = portfolio_quote_dv01(book, quotes, m, CLP, method="rebootstrap")
    q_jac = portfolio_quote_dv01(book, quotes, m, CLP, method="jacobian")
    for label in q_reb.quote_labels:
        assert q_jac.totals[label] == pytest.approx(
            q_reb.totals[label], rel=2e-2, abs=1e-2
        )
    # Replicating the exact last benchmark swap gives hedge ratio ~ -1 on its own quote!
    assert q_reb.hedge_ratios[q_reb.quote_labels[-1]] == pytest.approx(-1.0, rel=1e-2)


def test_risk_attribution_xva_sensitivities_and_unified_report(market):
    book = Portfolio(
        [
            Position(
                Forward(100, 900, END, True, USDCLP),
                trade_id="t1",
                counterparty="BankA",
                ccp=None,
            ),
            Position(
                Forward(60, 910, END, True, USDCLP),
                trade_id="t2",
                counterparty="BankB",
                ccp="CME",
            ),
            BondPosition(
                _cl_bond(50_000.0),
                z_spread_bps=80.0,
                trade_id="b1",
                counterparty="BankA",
                ccp=None,
            ),
        ]
    )
    cp_a = Counterparty(
        "BankA", survival_curve=SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q")
    )
    cp_b = Counterparty(
        "BankB", survival_curve=SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    )
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    cme = CCP("CME", is_qccp=True, default_fund=10_000.0, default_fund_spread=0.015)

    sim_engine = MarketSimulator(models())
    grid = SimulationGrid.from_portfolio(book, T, [D, END], ccps=[cme])
    paths_p = sim_engine.simulate(market, grid, 64, measure="P", seed=12)
    paths_q = sim_engine.simulate(market, grid, 32, measure="Q", seed=12)
    val_p = book.valuate_scenarios(paths_p, CLP)
    val_q = book.valuate_scenarios(paths_q, CLP)

    # Exact additive risk attribution
    attr = portfolio_risk_attribution(val_p, confidence=0.95)
    pr = portfolio_risk(val_p, confidence=0.95)
    assert attr.portfolio.expected_shortfall == pytest.approx(pr.expected_shortfall)
    assert sum(attr.component_es.values()) == pytest.approx(
        pr.expected_shortfall, rel=1e-10
    )
    assert sum(attr.component_var.values()) == pytest.approx(pr.var, rel=1e-10)
    assert len(attr.to_records()) == 3

    # Fast xVA CS01
    cs = xva_cs01(
        val_q,
        counterparties=[cp_a, cp_b],
        own=own,
        ccps=[cme],
        simulation=paths_q,
        positions=book,
        costs=XVACosts(borrowing_spread=0.01),
    )
    assert cs.cva_cs01["BankA"] > 0.0
    assert np.isfinite(cs.dva_cs01)

    # CRN xVA sensitivities (rate + FX)
    xsens = xva_sensitivities(
        book,
        market,
        sim_engine,
        grid,
        16,
        counterparties=[cp_a, cp_b],
        own=own,
        ccps=[cme],
        currency=CLP,
        curve_keys=[ICP],
        pairs=[USDCLP],
        costs=XVACosts(borrowing_spread=0.01),
    )
    assert ICP in xsens.rate_dv01
    assert USDCLP in xsens.fx_delta

    # Unified PortfolioRiskReport
    report = build_portfolio_risk_report(
        book,
        market,
        CLP,
        counterparties=[cp_a, cp_b],
        ccps=[cme],
        own=own,
        valuation_p=val_p,
        valuation_q=val_q,
        simulation_q=paths_q,
        confidence=0.95,
        key_rate_tenors=("6M", "1Y"),
        costs=XVACosts(borrowing_spread=0.01),
    )
    assert report.mtm == pytest.approx(book.valuate(market, CLP))
    assert report.tail_risk is not None
    assert report.risk_attribution is not None
    assert report.key_rate_dv01 is not None
    assert report.xva is not None
    assert "BankA" in report.exposures_by_counterparty
    assert "CME" in report.exposures_by_ccp
    d_out = report.to_dict()
    assert "dv01" in d_out and "fx_delta" in d_out and "xva" in d_out
    assert len(report.to_records()) == 3
