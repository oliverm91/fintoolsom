---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Stochastic models, Monte Carlo and xVA

Take a CLP/USD market from static curves to correlated Monte Carlo scenarios, exposure profiles and bilateral xVA. Calibrate a short-rate model to a rate option, simulate a linked rate and FX `ModelSet`, value a two-trade book path by path, and compare credit and funding adjustments across agreements. Then allow the posting party to choose cash or a bond and measure CollVA.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/simulation_xva.ipynb">Download notebook ↓</a>

## Build a base market and portfolio

Start with a calibrated CLP/USD market on 6 November 2026: `ICP` discounts CLP and projects ICP, `SOFR` projects SOFR, and `Currency.USD` discounts USD under ICP. Create a two-trade book combining a three-year CLP OIS swap and a one-year USD/CLP forward.

```{code-cell} python
from datetime import date, timedelta
from math import isclose
import numpy as np

from fintoolsom.curve_builder import build_curves
from fintoolsom.dates import ModifiedFollowingConvention
from fintoolsom.derivatives import Calculator, Forward
from fintoolsom.market import (
    Currency, CurrencyPair, FixedLegSpec, FloatingLegSpec, ForwardPointsQuote,
    FX_Rate, IRSQuote, Market, OvernightInterestPriceHistory,
    OvernightInterestPriceIndex, OvernightRateHistory, OvernightRateIndex,
    PaymentFrequency, QuotedSide, Term, TermUnit,
)
from fintoolsom.portfolio import Portfolio, Position
from fintoolsom.rates import ICP_CONVENTION, SOFR_CONVENTION, Rate

t = date(2026, 11, 6)
clp, usd = Currency.CLP, Currency.USD
icp = OvernightInterestPriceIndex("ICP", currency=clp)
sofr = OvernightRateIndex("SOFR", currency=usd)
pair = CurrencyPair(usd, clp)
cl, us = ModifiedFollowingConvention("CL"), ModifiedFollowingConvention("US")

market = Market(t, risk_free_index=icp)
market.add_index(OvernightInterestPriceHistory(icp, {date(2026, 11, 5): 100.0, t: 100.0125}))
market.add_index(OvernightRateHistory(sofr, {t: Rate(SOFR_CONVENTION, 0.0365)}))
market.add_fx_rate(t, FX_Rate(pair, 945.0))

def ois(years, level, ccy, adj, index, frequency, csa):
    spec = (ccy, frequency, adj)
    rc = ICP_CONVENTION if index == icp else SOFR_CONVENTION
    return IRSQuote(
        QuotedSide.RECEIVE, Term(years, TermUnit.Y, adj), adj,
        quote_date=t, collateral_index=csa,
        fixed_leg=FixedLegSpec(*spec, Rate(rc, level)),
        floating_leg=FloatingLegSpec(*spec, index, Rate(rc, 0.0)),
    )

semi, annual = PaymentFrequency.SEMIANNUAL, PaymentFrequency.ANNUAL
quotes = (
    [ois(y, r, clp, cl, icp, semi, None) for y, r in [(1, 0.046), (2, 0.047), (3, 0.048), (5, 0.049)]]
    + [ois(y, r, usd, us, sofr, annual, sofr) for y, r in [(1, 0.036), (2, 0.035), (3, 0.0355), (5, 0.0365)]]
    + [
        ForwardPointsQuote(currency_pair=pair, value=pts, is_buy=True,
                           term=Term(m, TermUnit.M, cl), quote_date=t)
        for m, pts in [(3, 2.0), (6, 3.5), (12, 6.0), (24, 15.0), (36, 28.0), (60, 58.0)]
    ]
)
build_curves(quotes, market)

# Two-trade book: receive-fixed 3Y CLP OIS (CLP 100M notional) + buy 1Y USD/CLP forward (USD 100k)
swap = ois(3, 0.052, clp, cl, icp, semi, None).get_instrument()
fwd_date = date(2027, 11, 8)
fair_fx = market.get_future_fx_rate(fwd_date, pair).value
fwd = Forward(100_000, fair_fx - 5.0, fwd_date, is_buy=True, currency_pair=pair)

book = Portfolio([
    Position(swap, quantity=1_000_000, trade_id="ois_3y"),
    Position(fwd, trade_id="fwd_1y"),
])
marks = book.values(market, clp)
assert marks[0] > 0 and marks[1] > 0
print(f"3Y CLP OIS MTM   {marks[0]:>14,.2f} CLP")
print(f"1Y USD/CLP Fwd   {marks[1]:>14,.2f} CLP")
print(f"Portfolio total  {marks.sum():>14,.2f} CLP")
```

## Calibrate a short-rate model and link a ModelSet

Fit a `HullWhite1F` volatility to a bond-option price target on the SOFR curve via `MarketCalibrator`, while holding the mean-reversion speed fixed. Then assemble a four-driver `ModelSet` linking:

- `G2PlusPlus` for `ICP` (two correlated Gaussian factors),
- calibrated `HullWhite1F` for `SOFR`,
- `GaussianSpreadModel` via `AdditiveSpread` for `Currency.USD` under `ICP` (cross-currency funding basis),
- `GBM` for `USD/CLP`, with a positive-semidefinite cross-asset correlation matrix.

```{code-cell} python
from fintoolsom.calibration import BondOption, MarketCalibrator
from fintoolsom.models import G2PlusPlus, GBM, GaussianSpreadModel, HullWhite1F
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import ModelSet

sofr_curve = market.get_index_curve(sofr)
icp_curve = market.get_index_curve(icp)

# Generate a synthetic option price at sigma = 0.0085, then recover sigma by calibration
target_model = HullWhite1F(a=0.10, sigma=0.0085, curve=sofr_curve)
target_price = target_model.bond_option(1.0, 3.0, 0.93, True)
target = BondOption(expiry=1.0, maturity=3.0, strike=0.93, price=target_price, is_call=True)

cal = MarketCalibrator().calibrate(
    HullWhite1F(a=0.10, sigma=0.005),
    sofr_curve,
    instruments=[target],
    fixed={"a": 0.10},
)
sofr_model = cal.model
assert isclose(sofr_model.sigma, 0.0085, rel_tol=1e-4)

models = ModelSet()
models.add_curve(icp, G2PlusPlus(a=0.15, b=0.80, sigma=0.008, eta=0.006, rho=-0.50, curve=icp_curve))
models.add_curve(sofr, sofr_model)
models.add_derived_curve(
    usd, sofr, AdditiveSpread(), GaussianSpreadModel(a=0.30, sigma=0.004)
)
models.add_fx(pair, GBM(mu=0.0, sigma=0.11))

# Driver order: ICP (2 factors), SOFR (1), USD basis (1), USD/CLP (1)
corr = np.array([
    [ 1.00, -0.50,  0.35,  0.10, -0.20],
    [-0.50,  1.00, -0.15,  0.00,  0.10],
    [ 0.35, -0.15,  1.00, -0.10,  0.15],
    [ 0.10,  0.00, -0.10,  1.00,  0.25],
    [-0.20,  0.10,  0.15,  0.25,  1.00],
])
models.set_correlation(corr)
print(f"Calibrated SOFR HW1F sigma = {sofr_model.sigma:.6f}")
print("ModelSet drivers:", len(models.drivers))
```

## Simulate under Q and value the portfolio

`SimulationGrid.from_portfolio` adds every contractual fixing, payment and maturity date automatically. Simulate 256 risk-neutral paths under domestic `Q`, value the portfolio across all grid dates, and check that the discounted pathwise wealth matches today's clean mark within Monte Carlo noise.

```{code-cell} python
from fintoolsom.simulation import MarketSimulator, SimulationGrid

reporting = [t + timedelta(days=d) for d in (90, 180, 365, 730, 1095)]
grid = SimulationGrid.from_portfolio(book, t, reporting)
paths = MarketSimulator(models).simulate(market, grid, n_paths=256, measure="Q", seed=42)
values = book.valuate_scenarios(paths, clp)

# Row 0 reproduces today's clean marks
assert np.allclose(values.mtm[0, 0], marks, rtol=1e-6)

# Martingale check: discounted expected terminal wealth matches initial PV within MC error
discounted_wealth = values.wealth[-1] * values.discounts[-1]
pv_mc = float(np.mean(discounted_wealth))
se_mc = float(np.std(discounted_wealth, ddof=1) / np.sqrt(paths.n_paths))
pv_exact = float(marks.sum())
z_score = abs(pv_mc - pv_exact) / se_mc
assert z_score < 2.5
print(f"Grid dates        {len(grid.dates)}")
print(f"Initial PV        {pv_exact:>14,.2f} CLP")
print(f"MC discounted PV  {pv_mc:>14,.2f} CLP  (SE {se_mc:,.0f}, |z| = {z_score:.2f})")
```

## Compute exposure profiles and bilateral xVA

Compare uncollateralized exposure against a bilateral `CSA` with a CLP 500,000 threshold and a 10-day margin period of risk (`mpor_days=10`). Rebuild the simulation grid with the CSA so margin-call, settlement and MPOR dates are included, then compute `CVA`, `DVA`, `FVA`, `MVA`, `KVA` and the incremental impact of the 1Y forward.

```{code-cell} python
from fintoolsom.credit import SurvivalCurve
from fintoolsom.risk import (
    CSA, Counterparty, ExposureCalculator, NettingSet,
    XVACalculator, XVACosts,
)

cpty_credit = SurvivalCurve.from_flat_hazard(t, 0.025, recovery_rate=0.40, measure="Q")
own_credit = SurvivalCurve.from_flat_hazard(t, 0.010, recovery_rate=0.40, measure="Q")

csa = CSA(
    threshold_cpty=500_000.0,
    threshold_own=500_000.0,
    mta_cpty=100_000.0,
    mta_own=100_000.0,
    call_days=10,
    settlement_days=1,
    mpor_days=10,
)

grid_csa = SimulationGrid.from_portfolio(book, t, reporting, agreements=[csa])
paths_csa = MarketSimulator(models).simulate(market, grid_csa, n_paths=256, measure="Q", seed=42)
values_csa = book.valuate_scenarios(paths_csa, clp)

uncollat = Counterparty("client_no_csa", (NettingSet(book.ids, close_out_netting=True),), cpty_credit)
collat = Counterparty("client_csa", (NettingSet(book.ids, close_out_netting=True, csa=csa),), cpty_credit)

exp_no_csa = ExposureCalculator.calculate(values_csa, uncollat, simulation=paths_csa)
exp_csa = ExposureCalculator.calculate(values_csa, collat, simulation=paths_csa)

costs = XVACosts(
    borrowing_spread=0.012,
    lending_spread=0.003,
    initial_margin=1_000_000.0,
    margin_spread=0.009,
    capital=1_500_000.0,
    cost_of_capital=0.10,
)
xva_no_csa = XVACalculator.calculate(values_csa, uncollat, own_credit, simulation=paths_csa, costs=costs)
xva_csa = XVACalculator.calculate(values_csa, collat, own_credit, simulation=paths_csa, costs=costs)
inc_fwd = XVACalculator.incremental(values_csa, collat, "fwd_1y", own_credit, simulation=paths_csa, costs=costs)

assert exp_csa.epe[-1] < exp_no_csa.epe[-1]
assert xva_csa.cva < xva_no_csa.cva
assert isclose(
    xva_csa.total,
    xva_csa.dva - xva_csa.cva + xva_csa.fva + xva_csa.collva - xva_csa.mva - xva_csa.kva,
    rel_tol=1e-12,
)
print(f"Horizon EPE   no CSA: {exp_no_csa.epe[-1]:>12,.0f}   CSA: {exp_csa.epe[-1]:>12,.0f} CLP")
print(f"Peak PFE(95%) no CSA: {exp_no_csa.pfe(0.95).max():>12,.0f}   CSA: {exp_csa.pfe(0.95).max():>12,.0f} CLP")
print(f"CVA   no CSA: {xva_no_csa.cva:>12,.0f}   CSA: {xva_csa.cva:>12,.0f} CLP")
print(f"DVA   {xva_csa.dva:>10,.0f}   FVA {xva_csa.fva:>10,.0f}   MVA {xva_csa.mva:>10,.0f}   KVA {xva_csa.kva:>10,.0f}")
print(f"Total xVA (CSA): {xva_csa.total:>12,.0f} CLP   Incremental fwd_1y: {inc_fwd.total:>10,.0f} CLP")
```

## Compare cash and bond collateral

Keep the CLP thresholds and minimum transfer amounts from the previous example. Let the poster choose among CLP cash, USD cash and a four-year USD zero-coupon bond. The CSA recognizes 92% of the bond's dirty value. If we receive the bond, its 3% repo haircut lets us raise 97% of that value. We assume a flat repo rate of 3.6% and use the borrowing spread when ranking the alternatives.

Build one grid and revalue the book once for both agreements. `FULL` permits replacing the entire balance at a call. `INCREMENTAL_ONLY` keeps existing positions and chooses the cheapest asset for each top-up. This example uses a common CLP reporting currency for margin terms.

```{code-cell} python
from dataclasses import replace
from fintoolsom.fixedIncome import Coupon, Coupons, InternationalBond
from fintoolsom.risk import EligibleBondCollateral, EligibleCollateral

redemption = Coupon(100, 0, 100, t, date(2030, 11, 6), SOFR_CONVENTION)
bond = InternationalBond(Coupons([redemption]), "usd", 100_000)
security = EligibleBondCollateral(bond, haircut=0.08, repo_rate=0.036, repo_haircut=0.03)
full = replace(
    csa,
    eligible_collateral=(EligibleCollateral(clp, icp), EligibleCollateral(usd, sofr), security),
    ctd_funding_spread=costs.borrowing_spread,
    substitution_mode="FULL",
)
top_ups = replace(full, substitution_mode="INCREMENTAL_ONLY")
margin_grid = SimulationGrid.from_portfolio(book, t, agreements=[full, top_ups])
margin_paths = MarketSimulator(models).simulate(market, margin_grid, 256, measure="Q", seed=42)
margin_marks = book.valuate_scenarios(margin_paths, clp)
np.testing.assert_allclose(margin_marks.mtm[0, 0], marks)

print(f"{'Substitution':<20} {'FCA':>12} {'FBA':>12} {'FVA':>12} {'CollVA':>12}  (CLP)")
for terms in (full, top_ups):
    group = NettingSet(book.ids, close_out_netting=True, csa=terms)
    profile = ExposureCalculator.calculate(margin_marks, group, simulation=margin_paths)
    ledger = profile.collateral[0]
    np.testing.assert_allclose(ledger.asset_values.sum(axis=2), ledger.balance, atol=1e-8)
    result = XVACalculator.calculate(profile, cpty_credit, own_credit, costs=costs)
    assert isclose(result.fva, result.fba - result.fca, abs_tol=1e-8)
    assert isclose(result.total, result.bcva + result.fva + result.collva - result.mva - result.kva)
    print(f"{terms.substitution_mode:<20} {result.fca:>12,.0f} {result.fba:>12,.0f}"
          f" {result.fva:>12,.0f} {result.collva:>12,.0f}")
```

FVA measures the funding cost or benefit of the remaining cash requirement. CollVA measures the difference between the collateral carry in the clean prices and the carry on settled margin. The example already includes both in `result.total`. To inspect an exchange with a zero net call, read `ledger.asset_calls` in eligibility order. The first two columns are cash amounts in CLP and USD, and the last is USD face.

See the [collateral methodology](../methodology/simulation-xva.md#collva-and-cheapest-to-deliver-collateral) for return assumptions and the [QuantLib comparison notebook](https://github.com/oliverm91/fintoolsom/blob/main/quantlib-comparison/06_montecarlo_valuation_scenarios.ipynb) for a separate FVA check across 12 CSA scenarios.

## Stress test the book through the model graph

Apply simultaneous rate and FX shocks with `StressScenario` and `stress_test`. Passing `models=models` propagates the `SOFR` shock to the derived `Currency.USD` curve automatically.

```{code-cell} python
from fintoolsom.risk import StressScenario, stress_test

scenarios = [
    StressScenario("CLP rates +50 bp", {icp: 50.0}, {}),
    StressScenario("CLP rates +50 bp & USD/CLP +5%", {icp: 50.0}, {pair: 0.05}),
]
changes = stress_test(book, market, clp, scenarios, models=models)
rates_pnl = changes["CLP rates +50 bp"]
both_pnl = changes["CLP rates +50 bp & USD/CLP +5%"]
assert rates_pnl[0] < 0 and rates_pnl[1] > 0
assert rates_pnl.sum() < 0
assert both_pnl.sum() > rates_pnl.sum()
for name, pnl in changes.items():
    print(f"{name:<32s}  {pnl.sum():>+14,.2f} CLP")
```

See [Stochastic models and calibration](../methodology/stochastic-models.md) and [Monte Carlo simulation, exposure and xVA](../methodology/simulation-xva.md) for the mathematical conventions behind each step.
