---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Portfolio sensitivities, Repos, Pactos and CCPs

Measure cross-asset portfolio sensitivities (curve DV01, key-rate DV01, FX delta, CS01 and JTD), value secured-financing `Repo` and `Pacto` books with FX-only risk, model native central-counterparty (`CCP`) multilateral netting with MVA, DFVA and QCCP capital, and assemble a unified `PortfolioRiskReport`.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/portfolio_risk.ipynb">Download notebook ↓</a>

## Value a Repo and a Pacto and check FX-only risk

Create a small CLP/USD market on 6 November 2026 and price two secured-financing trades:

- a USD reverse `Repo` (`RepoSide.ASSET`) backed by an `InternationalBond` with a 5% haircut, and
- a CLP `Pacto` (`RepoSide.LIABILITY`) backed by a `CLBond` and a `Deposit` using the Chilean monthly Act/30 convention.

In default `"accrued"` / `"spot"` mode, both instruments track FX exposure cleanly with zero interest-rate DV01.

```{code-cell} python
from datetime import date, timedelta
from math import isclose

from fintoolsom.credit import CreditRating, SurvivalCurve
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.derivatives import Calculator, Forward
from fintoolsom.derivatives.swaps import FixedLeg, OvernightLeg, Swap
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
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    CurveKey,
    FX_Rate,
    Market,
    OvernightInterestPriceHistory,
    OvernightInterestPriceIndex,
    OvernightRateHistory,
    OvernightRateIndex,
)
from fintoolsom.models import GBM, GaussianSpreadModel, HullWhite1F
from fintoolsom.portfolio import BondPosition, Portfolio, Position
from fintoolsom.rates import (
    ICP_CONVENTION,
    SOFR_CONVENTION,
    InterpolationMethod,
    PillarCurve,
    Rate,
)
from fintoolsom.risk import (
    CCP,
    CCPCapitalContext,
    CCPCapitalModel,
    ClearingAccount,
    ClearingRole,
    Counterparty,
    CounterpartyCapitalContext,
    CounterpartyCapitalModel,
    QuantileMPORMarginModel,
    SettlementStyle,
    XVACalculator,
    XVACosts,
    build_portfolio_risk_report,
    portfolio_cs01,
    portfolio_dv01,
    portfolio_fx_delta,
    portfolio_jtd,
    portfolio_key_rate_dv01,
    portfolio_risk_attribution,
    resolve_clearing_topology,
)
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import MarketSimulator, ModelSet, SimulationGrid

t = date(2026, 11, 6)
clp, usd = Currency.CLP, Currency.USD
icp = OvernightInterestPriceIndex("ICP", currency=clp)
sofr = OvernightRateIndex("SOFR", currency=usd)
usdclp = CurrencyPair(usd, clp)
btp_key = CurveKey("BTP", clp)
cl = ModifiedFollowingConvention("CL")

pillars = [t, t + timedelta(days=180), t + timedelta(days=365), t + timedelta(days=730), t + timedelta(days=1825)]
pc = InterpolationMethod.PiecewiseConstant

market = Market(t, risk_free_index=icp)
market.add_index(OvernightInterestPriceHistory(icp, {t - timedelta(days=1): 100.0, t: 100.0125}))
market.add_index(OvernightRateHistory(sofr, {t: Rate(SOFR_CONVENTION, 0.036)}))
market.add_fx_rate(t, FX_Rate(usdclp, 950.0))
market.set_curve(icp, PillarCurve(t, pillars, [0.048, 0.049, 0.050, 0.052], pc))
market.set_curve(sofr, PillarCurve(t, pillars, [0.036, 0.036, 0.037, 0.038], pc))
market.set_curve(usd, PillarCurve(t, pillars, [0.038, 0.038, 0.039, 0.040], pc))
market.set_curve(btp_key, PillarCurve(t, pillars, [0.053, 0.054, 0.055, 0.057], pc))

d1, d2 = t + timedelta(days=180), t + timedelta(days=730)
usd_bond = InternationalBond(
    Coupons([Coupon(0, 2.5, 100, t, d1, ICP_CONVENTION), Coupon(100, 2.5, 100, d1, d2, ICP_CONVENTION)]),
    "usd",
    100_000.0,
)
clp_bond = CLBond(
    Coupons([Coupon(0, 2.8, 100, t, d1, ICP_CONVENTION), Coupon(100, 2.8, 100, d1, d2, ICP_CONVENTION)]),
    "clp",
    100_000_000.0,
)
clp_dep = Deposit("DAP-01", "clp", d1, 50_000_000.0)

repo_usd = Repo(
    side=RepoSide.ASSET,
    currency=usd,
    start_date=t - timedelta(days=10),
    end_date=t + timedelta(days=20),
    purchase_price=90_000.0,
    rate=0.05,  # annual Act/360
    collateral=(CollateralItem(usd_bond, quantity=1.0, haircut=0.05),),
    master_agreement_id="GMRA-MS",
)
pacto_clp = Pacto(
    side=RepoSide.LIABILITY,
    currency=clp,
    start_date=t - timedelta(days=15),
    end_date=t + timedelta(days=15),
    purchase_price=120_000_000.0,
    rate=0.004,  # 0.4% monthly Act/30
    collateral=(
        CollateralItem(clp_bond, quantity=1.0, haircut=0.05),
        CollateralItem(clp_dep, quantity=1.0, haircut=0.02),
    ),
    master_agreement_id="PACTO-LOCAL",
)

financing_book = Portfolio([Position(repo_usd, trade_id="repo_usd"), Position(pacto_clp, trade_id="pacto_clp")])
fx_fin = portfolio_fx_delta(financing_book, market, clp)
dv_fin = portfolio_dv01(financing_book, market, clp)
gmra = agreement_margin_summary([repo_usd], market, usd)

assert isclose(fx_fin.spot_equivalent_by_position[usdclp][0], repo_usd.cash_value(t), rel_tol=1e-9)
assert isclose(fx_fin.spot_equivalent_by_position[usdclp][1], 0.0, abs_tol=1e-9)
assert isclose(dv_fin.total_parallel, 0.0, abs_tol=1e-10)
assert gmra.net_margin_excess > 0.0

print(f"Repo USD cash value:      USD {repo_usd.cash_value(t):,.2f} (coverage {repo_usd.coverage_ratio(market):.2f}x)")
print(f"Pacto CLP cash value:     CLP {pacto_clp.cash_value(t):,.0f}")
print(f"Repo USD FX spot equiv:   USD {fx_fin.spot_equivalent_by_position[usdclp][0]:,.2f}")
print(f"Secured financing DV01:   CLP {dv_fin.total_parallel:,.4f}")
```

## Measure DV01, key-rate DV01, CS01 and JTD on a mixed book

Combine a 2Y receive-fixed CLP OIS swap, a 2Y `CLBond` discounted on the `BTP` spread curve, a credit-risky bond priced with a `SurvivalCurve`, and a USD/CLP forward. Verify that:

1. Key-rate DV01 across tenors sums to parallel DV01.
2. Passing a `ModelSet` with `BTP = ICP + AdditiveSpread` propagates an `ICP` bump to the `BTP` bond while keeping its spread fixed.
3. `portfolio_cs01` and `portfolio_jtd` capture credit-spread and default risk cleanly.

```{code-cell} python
term_2y = Term(2, TermUnit.Y, cl)
swap_2y = Swap(
    receive_leg=FixedLeg.from_term(100_000_000.0, t, term_2y, "SEMIANNUAL", cl, Rate(ICP_CONVENTION, 0.051), currency=clp),
    pay_leg=OvernightLeg.from_term(100_000_000.0, t, term_2y, "SEMIANNUAL", cl, index=icp),
    collateral_index=None,
)
issuer_surv = SurvivalCurve.from_flat_spread(t, 0.015, recovery_rate=0.40)

mixed_book = Portfolio([
    Position(swap_2y, trade_id="ois_2y"),
    BondPosition(clp_bond, discount_curve_key=btp_key, trade_id="btp_bond"),
    BondPosition(clp_bond, survival=issuer_surv, trade_id="corp_bond", counterparty="IssuerA"),
    Position(Forward(100_000.0, 950.0, d1, True, usdclp), trade_id="fx_fwd"),
])

dv_ind = portfolio_dv01(mixed_book, market, clp, include_convexity=True)
krd = portfolio_key_rate_dv01(mixed_book, market, clp, tenors=("6M", "1Y", "2Y", "5Y"), curve_keys=[icp])
assert isclose(krd.parallel_sum[icp], dv_ind.totals[icp], rel_tol=1e-4)

# Propagate ICP shocks to BTP via a ModelSet dependency
spread_models = (
    ModelSet()
    .add_curve(icp, HullWhite1F(a=0.05, sigma=0.008))
    .add_derived_curve(btp_key, icp, AdditiveSpread(), GaussianSpreadModel(sigma=0.004))
)
dv_prop = portfolio_dv01(mixed_book, market, clp, models=spread_models)
assert dv_ind.by_position[icp][1] == 0.0
assert dv_prop.by_position[icp][1] < 0.0

cs01 = portfolio_cs01(mixed_book, market, clp)
jtd = portfolio_jtd(mixed_book, market, clp)
assert cs01.by_position[2] < 0.0
assert jtd.jtd_loss[2] > 0.0

print(f"ICP parallel DV01 (independent): CLP {dv_ind.totals[icp]:,.0f}")
print(f"ICP KRD sum:                     CLP {krd.parallel_sum[icp]:,.0f}")
print(f"ICP DV01 (BTP spread-linked):    CLP {dv_prop.totals[icp]:,.0f}")
print(f"Corporate bond CS01 / JTD loss:  CLP {cs01.by_position[2]:,.0f} / CLP {jtd.jtd_loss[2]:,.0f}")
```

## Model native CCP clearing, DFVA, QCCP capital and novation impact

Tag five FX forwards with their executing dealer (`Morgan Stanley` or `BoFA`) and optional `CCP` (`CME`). Trades 1, 2 (Morgan Stanley) and 4 (BoFA) are cleared into CME's `"IRS"` account, where Trade 4 offsets Trade 1 multilaterally, while Trades 3 and 5 remain bilateral.

```{code-cell} python
cleared_book = Portfolio([
    Position(Forward(100_000.0, 950.0, d2, True, usdclp), trade_id="1", counterparty="Morgan Stanley", ccp="CME", clearing_account="IRS"),
    Position(Forward(50_000.0, 950.0, d2, True, usdclp), trade_id="2", counterparty="Morgan Stanley", ccp="CME", clearing_account="IRS"),
    Position(Forward(80_000.0, 950.0, d2, False, usdclp), trade_id="3", counterparty="Morgan Stanley", ccp=None),
    Position(Forward(100_000.0, 950.0, d2, False, usdclp), trade_id="4", counterparty="BoFA", ccp="CME", clearing_account="IRS"),
    Position(Forward(60_000.0, 950.0, d2, True, usdclp), trade_id="5", counterparty="BoFA", ccp=None),
])

assert cleared_book.by_executing_counterparty() == {"Morgan Stanley": ("1", "2", "3"), "BoFA": ("4", "5")}
assert cleared_book.by_risk_bearer() == {
    ("CCP", "CME", "IRS"): ("1", "2", "4"),
    ("COUNTERPARTY", "Morgan Stanley"): ("3",),
    ("COUNTERPARTY", "BoFA"): ("5",),
}

ms = Counterparty("Morgan Stanley", survival_curve=SurvivalCurve.from_flat_hazard(t, 0.02, measure="Q"), rating=CreditRating("A"))
bofa = Counterparty("BoFA", survival_curve=SurvivalCurve.from_flat_hazard(t, 0.03, measure="Q"), rating=CreditRating("BBB"))
own = SurvivalCurve.from_flat_hazard(t, 0.01, measure="Q")
cme = CCP(
    "CME",
    is_qccp=True,
    role=ClearingRole.DIRECT_MEMBER,
    default_fund=5_000_000.0,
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

topo = resolve_clearing_topology(cleared_book, [ms, bofa], [cme])
assert topo.cleared["CME"][1][0][1].trade_ids == ("1", "2", "4")

sim_models = (
    ModelSet()
    .add_curve(icp, HullWhite1F(a=0.05, sigma=0.008))
    .add_curve(sofr, HullWhite1F(a=0.04, sigma=0.006))
    .add_derived_curve(usd, sofr, AdditiveSpread(), GaussianSpreadModel(sigma=0.003))
    .add_fx(usdclp, GBM(sigma=0.12))
)
grid = SimulationGrid.from_portfolio(cleared_book, t, [t + timedelta(days=90), d1, d2], ccps=[cme])
sim = MarketSimulator(sim_models)
paths_q = sim.simulate(market, grid, 64, measure="Q", seed=7)
paths_p = sim.simulate(market, grid, 128, measure="P", seed=7)

class BilateralBACVA(CounterpartyCapitalModel):
    name = "BA-CVA"
    def capital(self, ctx: CounterpartyCapitalContext):
        return 0.10 * ctx.exposure.positive

class QCCPCapital(CCPCapitalModel):
    name = "QCCP-CCR"
    def capital(self, ctx: CCPCapitalContext):
        return (0.02 if ctx.ccp.is_qccp else 0.20) * ctx.exposure.positive + 0.05 * (ctx.ccp.default_fund or 0.0)

costs = XVACosts(borrowing_spread=0.015, capital=(BilateralBACVA(), QCCPCapital()), cost_of_capital=0.10)
xva = XVACalculator.portfolio(cleared_book, counterparties=[ms, bofa], ccps=[cme], own=own, simulation=paths_q, costs=costs)

assert xva.by_ccp["CME"].cva == 0.0
assert xva.by_ccp["CME"].mva > 0.0 and xva.by_ccp["CME"].dfva > 0.0
assert "BA-CVA" not in xva.by_ccp["CME"].kva_by_model
assert "QCCP-CCR" in xva.by_ccp["CME"].kva_by_model

# What if bilateral Trade 5 (BoFA) is also novated to CME?
impact = XVACalculator.clearing_impact(
    cleared_book, trade_ids=["5"], ccp=cme, counterparties=[ms, bofa], own=own,
    simulation=paths_q, costs=costs, clearing_account="IRS",
)
assert "BoFA" not in impact.after.by_counterparty
assert impact.after.cva < impact.before.cva

print(f"Portfolio CVA / MVA / DFVA: CLP {xva.cva:,.0f} / {xva.mva:,.0f} / {xva.dfva:,.0f}")
print(f"Novating Trade 5 -> CVA change: CLP {impact.cva_change:,.0f}, total xVA change: CLP {impact.total_xva_change:,.0f}")
```

## Build a unified portfolio risk report with exact ES attribution

Combine deterministic sensitivities, physical tail-risk attribution (`component_es` sums exactly to portfolio Expected Shortfall) and CCP-aware xVA in a single `PortfolioRiskReport`.

```{code-cell} python
val_p = cleared_book.valuate_scenarios(paths_p, clp)
val_q = cleared_book.valuate_scenarios(paths_q, clp)

attr = portfolio_risk_attribution(val_p, confidence=0.95)
assert isclose(sum(attr.component_es.values()), attr.portfolio.expected_shortfall, rel_tol=1e-10)

report = build_portfolio_risk_report(
    cleared_book,
    market,
    clp,
    counterparties=[ms, bofa],
    ccps=[cme],
    own=own,
    valuation_p=val_p,
    valuation_q=val_q,
    simulation_q=paths_q,
    confidence=0.95,
    key_rate_tenors=("6M", "1Y", "2Y"),
    costs=costs,
)

assert report.xva is not None and "CME" in report.exposures_by_ccp
print(f"MTM:         CLP {report.mtm:,.0f}")
print(f"FX Delta:    CLP {report.fx_delta.totals[usdclp]:,.0f} per +1% USD/CLP")
print(f"95% VaR/ES:  CLP {report.tail_risk.var:,.0f} / CLP {report.tail_risk.expected_shortfall:,.0f}")
print(f"Sum Comp ES: CLP {sum(report.risk_attribution.component_es.values()):,.0f}")
```
