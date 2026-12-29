"""Unit and integration tests for native CCP modeling, trade lineage, capital, and novation."""

from datetime import timedelta

import pytest

from fintoolsom.credit import CreditRating, SurvivalCurve
from fintoolsom.derivatives import Forward
from fintoolsom.market import Currency
from fintoolsom.portfolio import ClearingStatus, Portfolio, Position
from fintoolsom.risk import (
    CCP,
    CCPCapitalContext,
    CCPCapitalModel,
    ClearingAccount,
    ClearingRole,
    Counterparty,
    CounterpartyCapitalContext,
    CounterpartyCapitalModel,
    ExposureCalculator,
    NettingSet,
    QuantileMPORMarginModel,
    ScheduleMarginModel,
    SettlementStyle,
    XVACalculator,
    XVACosts,
    resolve_clearing_topology,
)
from fintoolsom.simulation import MarketSimulator, SimulationGrid
from tests.integration.test_market_simulation import (
    END,
    T,
    USDCLP,
    market as market,
    models,
)

CLP = Currency.CLP
D = T + timedelta(days=30)
D2 = T + timedelta(days=90)


def _five_trade_book():
    """Trades 1, 2, 3 executed with Morgan Stanley (1, 2 cleared at CME);
    Trades 4, 5 executed with BoFA (4 cleared at CME).
    Trade 4 offsets Trade 1 inside CME!
    """
    return Portfolio(
        [
            Position(
                Forward(100, 900, END, True, USDCLP),
                trade_id="1",
                counterparty="Morgan Stanley",
                ccp="CME",
                clearing_account="IRS",
            ),
            Position(
                Forward(50, 900, END, True, USDCLP),
                trade_id="2",
                counterparty="Morgan Stanley",
                ccp="CME",
                clearing_account="IRS",
            ),
            Position(
                Forward(80, 900, END, False, USDCLP),
                trade_id="3",
                counterparty="Morgan Stanley",
                ccp=None,
            ),
            Position(
                Forward(100, 900, END, False, USDCLP),
                trade_id="4",
                counterparty="BoFA",
                ccp="CME",
                clearing_account="IRS",
            ),
            Position(
                Forward(60, 900, END, True, USDCLP),
                trade_id="5",
                counterparty="BoFA",
                ccp=None,
            ),
        ]
    )


def test_position_lineage_and_portfolio_views():
    book = _five_trade_book()
    assert book.positions[0].counterparty == "Morgan Stanley"
    assert book.positions[0].ccp == "CME"
    assert book.positions[0].clearing_status is ClearingStatus.CLEARED
    assert book.positions[0].is_cleared

    assert book.positions[2].counterparty == "Morgan Stanley"
    assert book.positions[2].ccp is None
    assert book.positions[2].clearing_status is ClearingStatus.BILATERAL
    assert not book.positions[2].is_cleared

    assert book.by_executing_counterparty() == {
        "Morgan Stanley": ("1", "2", "3"),
        "BoFA": ("4", "5"),
    }
    assert book.by_risk_bearer() == {
        ("CCP", "CME", "IRS"): ("1", "2", "4"),
        ("COUNTERPARTY", "Morgan Stanley"): ("3",),
        ("COUNTERPARTY", "BoFA"): ("5",),
    }
    assert book.cleared_ids() == ("1", "2", "4")
    assert book.cleared_ids("CME") == ("1", "2", "4")
    assert book.bilateral_ids() == ("3", "5")
    assert book.bilateral_ids("BoFA") == ("5",)

    # Validation checks
    with pytest.raises(ValueError, match="CLEARED"):
        Position(
            Forward(10, 900, END, True, USDCLP), clearing_status=ClearingStatus.CLEARED
        )
    with pytest.raises(ValueError, match="clearing_account"):
        Position(Forward(10, 900, END, True, USDCLP), clearing_account="IRS")


def test_ccp_validation_and_topology_resolution():
    book = _five_trade_book()
    ms = Counterparty(
        "Morgan Stanley",
        survival_curve=SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q"),
    )
    bofa = Counterparty(
        "BoFA", survival_curve=SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    )
    cme = CCP(
        "CME",
        is_qccp=True,
        role=ClearingRole.DIRECT_MEMBER,
        accounts=(ClearingAccount("IRS", settlement_style=SettlementStyle.STM),),
    )

    topo = resolve_clearing_topology(book, [ms, bofa], [cme])
    assert set(topo.bilateral) == {"Morgan Stanley", "BoFA"}
    assert topo.bilateral["Morgan Stanley"][1][0].trade_ids == ("3",)
    assert topo.bilateral["BoFA"][1][0].trade_ids == ("5",)
    assert set(topo.cleared) == {"CME"}
    acct, ns = topo.cleared["CME"][1][0]
    assert acct.account_id == "IRS"
    assert ns.trade_ids == ("1", "2", "4")
    assert ns.close_out_netting and ns.csa.mpor_days == 5

    # Client clearing cannot post a direct default fund
    with pytest.raises(ValueError, match="Default Fund"):
        CCP("LCH", role=ClearingRole.CLIENT, default_fund=100.0)

    # Cleared trade cannot also be placed in a bilateral counterparty netting set
    ms_bad = Counterparty("Morgan Stanley", (NettingSet(("1", "3"), True),))
    with pytest.raises(ValueError, match="Cleared trade"):
        resolve_clearing_topology(book, [ms_bad, bofa], [cme])

    # PENDING_NOVATION trade stays bilateral
    pending_book = Portfolio(
        [
            Position(
                Forward(100, 900, END, True, USDCLP),
                trade_id="p1",
                counterparty="BoFA",
                ccp="CME",
                clearing_account="IRS",
                clearing_status=ClearingStatus.PENDING_NOVATION,
            )
        ]
    )
    ptopo = resolve_clearing_topology(pending_book, [bofa], [cme])
    assert "BoFA" in ptopo.bilateral
    assert ptopo.bilateral["BoFA"][1][0].trade_ids == ("p1",)
    assert not ptopo.cleared


def test_native_ccp_xva_multilateral_netting_mva_dfva_and_qccp_capital(market):
    book = _five_trade_book()
    ms_surv = SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q")
    bofa_surv = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    own_surv = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")

    ms = Counterparty(
        "Morgan Stanley", survival_curve=ms_surv, rating=CreditRating("A")
    )
    bofa = Counterparty("BoFA", survival_curve=bofa_surv, rating=CreditRating("BBB"))
    cme = CCP(
        "CME",
        is_qccp=True,
        role=ClearingRole.DIRECT_MEMBER,
        default_fund=50_000.0,
        default_fund_spread=0.02,
        accounts=(
            ClearingAccount(
                "IRS",
                settlement_style=SettlementStyle.STM,
                mpor_days=5,
                initial_margin=QuantileMPORMarginModel(confidence=0.99, mpor_days=5),
            ),
        ),
    )

    grid = SimulationGrid.from_portfolio(book, T, [D, D2, END], ccps=[cme])
    paths = MarketSimulator(models()).simulate(market, grid, 32, seed=7)

    class BilateralBACVACapital(CounterpartyCapitalModel):
        name = "BA-CVA"

        def capital(self, ctx: CounterpartyCapitalContext):
            return 0.10 * ctx.exposure.positive

    class QCCPCapital(CCPCapitalModel):
        name = "QCCP-CCR"

        def capital(self, ctx: CCPCapitalContext):
            weight = 0.02 if ctx.ccp.is_qccp else 0.20
            return weight * ctx.exposure.positive + 0.05 * (ctx.ccp.default_fund or 0.0)

    shared_costs = XVACosts(
        borrowing_spread=0.015,
        capital=(BilateralBACVACapital(), QCCPCapital()),
        cost_of_capital=0.10,
    )

    res = XVACalculator.portfolio(
        book,
        counterparties=[ms, bofa],
        ccps=[cme],
        own=own_surv,
        simulation=paths,
        costs=shared_costs,
    )

    assert set(res.by_counterparty) == {"Morgan Stanley", "BoFA"}
    assert set(res.by_ccp) == {"CME"}
    assert set(res.by_ccp["CME"].by_clearing_account) == {"IRS"}

    cme_res = res.by_ccp["CME"]
    # QCCP has no survival_curve -> zero CCP CVA, zero DVA (include_ccp_dva=False)
    assert cme_res.cva == 0.0
    assert cme_res.dva == 0.0
    # Dynamic IM generates positive MVA; default fund generates positive DFVA
    assert cme_res.mva > 0.0
    assert cme_res.dfva > 0.0
    # QCCP exempt from BA-CVA, only charged QCCP-CCR
    assert "BA-CVA" not in cme_res.kva_by_model
    assert cme_res.kva_by_model["QCCP-CCR"] > 0.0
    # Bilateral counterparties charged BA-CVA, not QCCP-CCR
    assert "QCCP-CCR" not in res.by_counterparty["BoFA"].kva_by_model
    assert res.by_counterparty["BoFA"].kva_by_model["BA-CVA"] > 0.0

    # Portfolio totals reconcile exactly
    assert res.cva == pytest.approx(
        res.by_counterparty["Morgan Stanley"].cva + res.by_counterparty["BoFA"].cva
    )
    assert res.mva == pytest.approx(cme_res.mva)
    assert res.dfva == pytest.approx(cme_res.dfva)
    assert res.total == pytest.approx(
        res.by_counterparty["Morgan Stanley"].total
        + res.by_counterparty["BoFA"].total
        + cme_res.total
    )

    # ExposureCalculator accepts CCP / ClearingAccount directly
    val = book.valuate_scenarios(paths)
    acct_resolved = resolve_clearing_topology(book, [ms, bofa], [cme]).cleared["CME"][
        1
    ][0][0]
    exp_acct = ExposureCalculator.calculate(val, acct_resolved)
    assert exp_acct.ee.shape == (len(val.dates),)


def test_clearing_impact_novation_analytics(market):
    # Trade 1 (long 100) and Trade 3 (short 80) are both bilateral with Morgan Stanley.
    # Novating Trade 1 to CME breaks bilateral netting with Trade 3 while reducing
    # Morgan Stanley's long exposure and introducing CCP IM/MVA.
    book = Portfolio(
        [
            Position(
                Forward(100, 900, END, True, USDCLP),
                trade_id="1",
                counterparty="Morgan Stanley",
                ccp=None,
            ),
            Position(
                Forward(80, 900, END, False, USDCLP),
                trade_id="3",
                counterparty="Morgan Stanley",
                ccp=None,
            ),
            Position(
                Forward(100, 900, END, False, USDCLP),
                trade_id="4",
                counterparty="BoFA",
                ccp="CME",
            ),
        ]
    )
    ms = Counterparty(
        "Morgan Stanley",
        survival_curve=SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q"),
    )
    bofa = Counterparty(
        "BoFA",
        survival_curve=SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q"),
    )
    cme = CCP(
        "CME",
        is_qccp=True,
        mpor_days=5,
        initial_margin=ScheduleMarginModel(rate=0.02),
    )

    grid = SimulationGrid.from_portfolio(book, T, [D, END], ccps=[cme])
    paths = MarketSimulator(models()).simulate(market, grid, 24, seed=11)
    costs = XVACosts(borrowing_spread=0.015)

    impact = XVACalculator.clearing_impact(
        book,
        trade_ids=["1"],
        ccp=cme,
        counterparties=[ms, bofa],
        simulation=paths,
        costs=costs,
    )
    assert impact.trade_ids == ("1",)
    assert impact.ccp_id == "CME"
    assert impact.clearing_account == "DEFAULT"
    # Before: Morgan Stanley had (1, 3) netted = +20 USD forward (positive CVA).
    # After: Morgan Stanley has only (3,) = -80 USD forward (mostly negative MTM -> lower CVA),
    # and inside CME trade 1 (+100) perfectly offsets trade 4 (-100) -> 0 net exposure!
    assert impact.before.by_counterparty["Morgan Stanley"].cva > 0.0
    assert (
        impact.after.by_counterparty["Morgan Stanley"].cva
        < impact.before.by_counterparty["Morgan Stanley"].cva
    )
    assert impact.cva_change == pytest.approx(impact.after.cva - impact.before.cva)
    assert impact.mva_change == pytest.approx(impact.after.mva - impact.before.mva)
    assert impact.total_xva_change == pytest.approx(
        impact.after.total - impact.before.total
    )
