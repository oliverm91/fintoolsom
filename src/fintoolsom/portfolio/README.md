# Joint scenarios, portfolio valuation and risk

[The 380-trade example](../../../dev_data/portfolio_valuation.ipynb) builds
a market and a model graph, simulates rates, inflation and FX, and uses this
API for portfolio marks, cash, exposure and bilateral valuation adjustments.
All examples below take an existing `market`, `models` and `trades`. Their
inputs and policies belong to the caller. No database or service is needed.

## Valuation

```python
from datetime import timedelta
from fintoolsom.portfolio import Portfolio, Position, BondPosition
from fintoolsom.simulation import MarketSimulator, SimulationGrid
from fintoolsom.risk import CSA, Counterparty, NettingSet, ExposureCalculator
from fintoolsom.credit import SurvivalCurve
from fintoolsom.risk import XVACalculator

book = Portfolio(Position(t, trade_id=str(i)) for i, t in enumerate(trades))
today = market.t
cuts = [today + timedelta(days=d) for d in (30, 90, 180, 365)]
currency = market.risk_free_index.currency
marks = book.values(market, currency)

# Illustrative terms. Put only eligible trades in each legal set.
agreement = CSA(
    threshold_cpty=100_000, threshold_own=100_000,
    mta_cpty=5_000, mta_own=5_000, call_days=5,
    settlement_days=1, mpor_days=10,
)
net = NettingSet(book.ids, close_out_netting=True, csa=agreement)
credit = SurvivalCurve.from_flat_hazard(today, 0.02, measure="Q")
own = SurvivalCurve.from_flat_hazard(today, 0.01, measure="Q")
bank = Counterparty("example", (net,), credit)

grid = SimulationGrid.from_portfolio(book, today, cuts, agreements=[agreement])
engine = MarketSimulator(models)
paths = engine.simulate(market, grid, n_paths=128, measure="Q", seed=42)
values = book.valuate_scenarios(paths, currency)
exposure = ExposureCalculator.calculate(values, bank, simulation=paths)
xva = XVACalculator.calculate(exposure, bank, own)
print(exposure.pfe(.95), xva.cva, xva.dva, xva.bcva)
```

- `Position.quantity` scales an existing contract, including its notional.
  Plain instruments have quantity one. `Portfolio.values` returns the vector
  in input order. `Portfolio.valuate` returns its sum.
- The grid includes coupon boundaries, payment, fixing and exercise dates,
  plus margin calls, settlements and MPOR cutoffs. If no reporting dates
  are supplied it runs to the final contractual event. Simulation inserts CPI
  releases internally. Use `include_cpi=True` to expose those dates too.
- `mtm` and `flows` axes are date, path and position. Row zero includes the
  original MTM. Subsequent rows are **after settlement**. Cash flows are
  translated to reporting currency when paid and reinvested in its funding
  account. `open_mtm`, `cash`, `wealth` and `pnl` have date and path axes.
  `wealth = open_mtm + cash`. Credit exposure excludes settled cash.
- `cash_discounts` tracks the reporting account. `discounts` converts
  future reporting amounts to domestic currency at path cash FX,
  discounts them on the domestic account, and converts back at initial FX.
  The latter is the pricing weight for a domestic Q simulation.
- `values.select([today, *cuts], ids)` aggregates intervening payments with
  carry. Apply the CSA on its **full** grid before thinning for display.
- Scenario kernels batch conditional discount strips and operate across
  paths for swaps, forwards, NDFs and bonds. Option marks use the scalar
  calculator on reconstructed markets. Cash and physical swaption exercise
  are distinguished. A physical exercise retains the underlying swap.
- Two float64 cubes take about 9.7 GB for 798 dates, 2,000 paths and 380
  trades. Use `groups={id: bucket, ...}` to sum trade marks and flows during
  valuation or `engine.simulate_blocks(..., block_size=256, seed=42)` to
  process independent path blocks. Keep trades separate for gross exposure.
  For quantiles combine samples across blocks before applying the quantile.

## Derived curves and bonds

`CurveKey(name, currency)` in `fintoolsom.market` identifies a named curve
without changing the existing roles of indexes or currencies. Store each
initial curve via `market.set_curve(key, curve)`. The key works in market
history, deterministic carry and the model graph.

```python
from fintoolsom.market import CurveKey, Currency
from fintoolsom.models import GaussianSpreadModel
from fintoolsom.risk_factors import AdditiveSpread

bt = CurveKey("BTU", Currency.CLF)
corp = CurveKey("AA_UF", Currency.CLF)
market.set_curve(bt, btu_curve)
market.set_curve(corp, issuer_curve)
# Register after add_inflation and before fixing the correlation matrix.
models.add_derived_curve(bt, Currency.CLF, AdditiveSpread(), GaussianSpreadModel())
models.add_derived_curve(corp, bt, AdditiveSpread(), GaussianSpreadModel())
position = BondPosition(bond, corp, z_spread_bps=12, quantity=2, trade_id="bond")
```

Spreads under UF are applied in dependency order after CPI publication and
reconstruction of the real curve. They are price overlays on that curve,
without an independent money-market account. Gaussian spreads may be negative.
Use `models.extract_history` to fit their residual panels. The fixed residual
Z-spread bumps continuously compounded Act/365 zeros. Coupon amounts are per
100 original face and are scaled by `quantity * bond.notional / 100`.

For **explicit default**, use `BondPosition(bond, survival=credit, trade_id="B")`
with a Q survival curve. The position requires the funding curve and zero
residual spread to avoid counting default twice. Surviving payments are weighted
by conditional survival. Expected recovery on outstanding face is discounted at
each coupon interval midpoint. A simulated default cancels the coupon and pays
recovery on its first grid date. Without a sampled default row the issuer is
assumed to survive at each future revaluation.

```python
from fintoolsom.credit import wrong_way_risk

# score has shape (1 + len(paths.dates), n_paths), ordered like paths.
issuer = wrong_way_risk(credit, (today, *paths.dates), score, beta=.6)
default_rows = issuer.sample(seed=19)
risky = Portfolio([BondPosition(bond, survival=credit, trade_id="B")])
# Include bond events in the grid used to create paths.
bond_values = risky.valuate_scenarios(paths, defaults={"B": default_rows})
```

For independent defaults, use `credit.sample((today, *paths.dates), paths.n_paths, seed=19)`.
Use the same sampled rows for all obligations of one issuer. The score affects
the event clock. Pre-default bond marks use the supplied deterministic credit
curve. No stochastic credit re-mark or migration is inferred from the score.

## Physical dynamics and market risk

```python
from fintoolsom.risk import StressScenario, portfolio_risk, stress_test

models.set_physical(icp, speed=(.2, .7), mean=(.001, -.002))  # G2++
models.set_physical_fx(usdclp, physical_fx)
physical = engine.simulate(market, grid, 128, measure="P", seed=23)
economic = book.valuate_scenarios(physical)
risk = portfolio_risk(economic, .99, horizon=cuts[-1])
shock = StressScenario("Rates up and weaker CLP", {icp: 100}, {usdclp: .10})
changes = stress_test(book, market, currency, [shock], models=models)
```

The physical override specifies OU speeds and long-run **factor** means.
Q pricing loadings, the initial curve and instantaneous Gaussian volatilities
stay fixed. Without an override the original Gaussian drift parameters carry
over. FX uses arithmetic drift under P and integrated domestic minus foreign
rates under Q. The physical FX model must preserve family and Heston correlation.
The inflation model uses historical seasonal trend under P and initial forwards
under Q. The library does not infer a unique market price of risk.

VaR uses empirical loss quantiles, ES uses the exact worst probability mass
including a fractional boundary observation. Both use total P&L. Q paths need
an explicit `allow_q=True`. Stress revalues each position. With a model graph
shocks apply to the independent curve or spread before reconstructing children.

## Credit and exposure conventions

- Survival uses Act/365, piecewise constant nonnegative hazard and flat terminal
  hazard. Aging conditions on survival. `TransitionMatrix.survival_curve`
  returns P probabilities on calendar anniversaries. Supply a rating or an
  explicit mixture of scale states. Removing withdrawn ratings is opt-in via
  `from_raw_with_nr`.
- `build_survival_curve(quotes, discount_curve, recovery_rate)` fits Q hazards.
  `CDSQuote(maturity, running_spread, upfront)` uses decimals and upfront per
  unit face. The spot CDS pricer uses an unadjusted backward quarterly schedule,
  Act/360 and monthly midpoint integration with accrual on default. This is a
  simplified engine without ISDA calendars, step-in or settlement conventions.
  `cds_cs01` shifts par spreads and reboots the curve. Hazard bumps are distinct.
- `proxy_curve` pools caller-selected peer Q hazards with common recovery.
  `survival_curve_from_bonds` takes dirty prices per 100 and
  `survival_curve_from_z_spread` takes basis points. Both warn about liquidity
  and other premia. Peer selection remains a business decision.
- Close-out and payment netting are separately opt-in. `NettingSet.settlements`
  expects a single due-date and currency bucket. Disjoint sets are floored
  independently. Exposure includes EE, NEE, EPE, ENE, effective EE, EEPE,
  discounted profiles and PFE. The implementation makes no regulatory
  compliance assumption.
- A positive collateral balance is received. A single cash asset uses its
  own currency for margin terms. Bonds and multi-asset agreements use the
  reporting currency. Use a calendar for business days, otherwise lags use calendar
  days. The ledger tracks pending calls, settlement, remuneration, haircuts,
  rounding and independent amount. MPOR freezes the earlier settled balance
  and includes missed contractual flows through closeout.
- CVA and DVA are positive loss and benefit amounts. The bilateral credit
  adjustment is `bcva = dva - cva`. Bilateral weights use competing
  conditionally independent default clocks with constant intensities within
  each grid interval.
  Exposures are discounted path by path and integrated by trapezoids.
  Mixed P/Q inputs require `allow_mixed=True`. Use conditional survival paths
  from `wrong_way_risk` for a lagged, log-linear score whose hazard scale is
  refitted at each interval to preserve the marginal survival curve.
  `XVACalculator.incremental(values, bank, trade_id, own, simulation=paths)`
  reprices exposure with and without the selected trade, including its effect
  on margin calls. The incremental loss may be negative for an offsetting trade.

## Funding, margin and capital

`XVACalculator.calculate` accepts a derivative, a position, a portfolio,
scenario values or an exposure profile. The following example uses the
objects from [Valuation](#valuation). The amounts and rates are illustrative.

```python
from fintoolsom.risk import XVACosts

costs = XVACosts(
    borrowing_spread=0.012, lending_spread=0.003,
    initial_margin=500_000, margin_spread=0.009,
    capital=800_000, cost_of_capital=0.10,
)
result = XVACalculator.calculate(book, bank, own, simulation=paths, costs=costs)
adjusted_pv = marks.sum() + result.total
print(result.cva, result.dva, result.fva, result.collva, result.mva, result.kva)

# Price one derivative under its own CSA, with standalone balances.
single_costs = XVACosts(
    borrowing_spread=0.012, lending_spread=0.003,
    initial_margin=15_000, margin_spread=0.009,
    capital=25_000, cost_of_capital=0.10,
)
single = XVACalculator.calculate(
    trades[0], bank, own, simulation=paths, trade_id=book.ids[0], costs=single_costs
)
# Reuse the scenario cube and select the same trade by ID.
selected = XVACalculator.calculate(
    values, bank, own, simulation=paths, trade_id=book.ids[0], costs=single_costs
)
```

Use the full simulation grid up to maturity for lifetime xVA. The example
above uses the one-year reporting horizon set by `cuts`. Omit `cuts` when
building the grid to include all contract dates. Add intermediate dates to
resolve changes in exposure, collateral, rates and balances.

Passing a `Portfolio` directly lets the calculator sum marks and flows within
each close-out netting set during valuation. Gross trades stay separate, as
does the selected trade for an incremental calculation. When you already
have a `ScenarioValuation`, reuse it to avoid repricing the contracts.

| Component | Annual cost or benefit on each path |
| --- | --- |
| FCA | Positive funding need times `borrowing_spread` |
| FBA | Magnitude of negative funding need times `lending_spread` |
| CollVA | Carry embedded in clean marks less the carry on settled collateral |
| MVA | Posted segregated initial margin times `margin_spread` |
| KVA | Outstanding capital times its net annual `cost_of_capital` |

The signed funding adjustment is `fva = fba - fca`. Both MVA and KVA enter
as charges, so `total = dva - cva + fva + collva - mva - kva`. The `*_steps` arrays
give the discounted contribution of each interval. The model adds running
costs to clean marks without feeding adjustments back into funding needs.

- Set `CSA.eligible_collateral` to a tuple of `EligibleCollateral` cash terms
  and/or `EligibleBondCollateral` securities to opt into CollVA. A CSA using
  only `collateral_currency` and `collateral_index` leaves CollVA at zero.
  Include the agreements in `SimulationGrid.from_portfolio` and supply
  matching Q paths. The [worked example](../../../docs/recipes/simulation_xva.md#compare-cash-and-bond-collateral)
  compares full substitution with choosing collateral only for new posts.
- Funding starts from the clean MTM of each close-out netting set, or each
  trade in a gross set. Subtract settled reusable collateral received and add
  settled collateral posted, converted at path FX. With `CSA(reuse_received=False)`,
  receipts cannot fund the position. A reusable received bond contributes
  repo proceeds after the repo haircut. A posted bond requires financing
  its entire purchase. Unsettled calls and the MPOR close-out
  freeze do not change the cash already available. Without a CSA, funding
  uses the clean MTM directly.
- Supply annual decimal spreads over the reporting cash account. Choose
  spreads consistent with the credit adjustment to avoid charging for the
  same default risk twice. Lending and margin spreads default to the borrowing
  spread. Set `lending_spread=0.0` to disable the benefit. A deterministic
  `Curve` represents the spread alone, converted to continuous forwards.
  A simulated `CurveKey` represents an all-in account such as ICP plus a
  stochastic spread. Pass the matching `simulation` to extract the realized
  spread over the reporting account.
- Supply nonnegative balances in reporting currency for the selected trades.
  The caller determines IM and economic or regulatory capital. Exclude amounts
  already funded through the CSA ledger. IM here is a funding input only.
  It does not reduce credit exposure. A scalar balance lasts the full grid,
  so supply a runoff profile when the trade matures earlier.
- Rates and balances accept scalars, vectors by date or interval, or matrices
  with paths as columns. With `D` dates, the first `D - 1` rows apply from
  each opening date after settlement. The calculator integrates over Act/365
  with log-linear discount factors and joint survival until first default,
  then averages across paths. Omitted default curves imply survival one for
  that party. A deterministic exposure profile can use a single path.
- `initial_margin` and `capital` also accept functions of the exposure profile.
  For regulatory or internal methodologies that inspect contracts, ratings, or
  cross-counterparty netting (such as SA-CCR, FRTB tenor bands, or BA-CVA),
  subclass one or more abstract models from `fintoolsom.risk`:
  - `InstrumentCapitalModel.capital(ctx: InstrumentCapitalContext)` runs per
    trade and sums additively (`survival = "joint"` by default).
  - `CounterpartyCapitalModel.capital(ctx: CounterpartyCapitalContext)` runs
    per counterparty with its `netting_sets`, `positions`, `exposure`, and
    `valuation` (`survival = "joint"` by default).
  - `PortfolioCapitalModel.capital(ctx: PortfolioCapitalContext)` runs once
    across the full book with all counterparties and `exposures`
    (`survival = "own"` by default; override `survival = "none"` for pure
    risk-free discounting).
  Pass a single model or a sequence of models in `XVACosts(capital=..., cost_of_capital=...)`,
  or supply portfolio-level capital separately via `portfolio_costs=...` when
  using per-counterparty cost mappings. Inspect per-model totals in
  `result.kva_by_model` and `result.kva_steps_by_model`. When reusing a
  precomputed `ScenarioValuation`, pass `positions=book` so capital models can
  inspect individual contracts.
- `XVACalculator.incremental(values, bank, book.ids[0], own, costs=costs, simulation=paths)`
  subtracts the result without the trade from the full result. It accepts
  either a single `Counterparty` or a full sequence of counterparties (so
  `PortfolioCapitalModel` captures cross-counterparty hedging effects). It
  recomputes collateral and re-evaluates dynamic capital models on each
  nonempty book. Fixed balances apply to both books unless you supply separate
  `before_costs` / `before_portfolio_costs`.

For multiple counterparties, assign each trade to exactly one counterparty.
Pass a list of counterparties and a cost mapping keyed by counterparty ID.
Shared `XVACosts` apply separately to each counterparty. Results sum across
counterparties without cross-netting.

```python
report = XVACalculator.portfolio(
    values, [bank], own, simulation=paths, costs={bank.counterparty_id: costs}
)
print(report.total, report.by_counterparty[bank.counterparty_id].total)
```

For background on the running costs, see [Green and Kenyon on initial
margin](https://arxiv.org/abs/1405.0508) and [Green, Kenyon and Dennis
on capital](https://arxiv.org/abs/1405.0515).

## FX and volatility surfaces

`ModelSet.add_fx` accepts GBM, `MertonJumpDiffusion` and `HestonFX`.
Merton has independent lognormal jumps, a compensated drift, exact Poisson
increments and a Poisson mixture pricer. Heston uses two correlated drivers,
a Lewis Fourier pricer and QE with martingale correction. Simulation supports
correlated Gaussian rates. The stochastic quanto drift uses starting variance
on each substep. The default maximum Heston step is seven days. Check convergence
with `max_step_days` before relying on results.

`FXOption.smile_from_market` builds targets from quoted spot put deltas.
Use `option.with_rates(domestic, foreign, correlation)` for the rate contribution.
Order the matrix by domestic drivers, foreign drivers, FX and then variance for
Heston. Merton supports rate correlations. Heston Fourier calibration and model
smiles require both FX drivers independent of rates. Calibration without
`with_rates` assumes deterministic rates. Inspect repricing errors, Jacobian
rank, active bounds and the Heston Feller margin. Historical Merton uses
mixture MLE. Historical Heston uses `HistoricalCalibrator("realized")` with
a trailing 21-return proxy. Overlapping observations bias persistence, so
the proxy is intended for hybrid priors.

Pass `fx_policy` to `Simulation.get_market` or `Portfolio.valuate_scenarios`.
The default `forward_variance` carries quoted delta variances. Alternatives
are `sticky_delta`, `sticky_strike` and `model`. The latter two resample the
input tenor and delta grid, solving the strike at each delta. Model smiles use
the simulated variance state when applicable. Rate cubes and caplet surfaces
use their existing forward-variance roll. SABR parameters are not simulated.
