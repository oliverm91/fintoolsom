# Monte Carlo simulation, exposure and xVA

`fintoolsom.simulation`, `fintoolsom.portfolio`, `fintoolsom.credit` and `fintoolsom.risk` take a calibrated `ModelSet` and a `Portfolio` through joint scenario generation, pathwise valuation, collateralized exposure profiles, market risk and bilateral xVA.

<div class="ft-flow"><span>Build<br>grid</span><b>→</b><span>Simulate<br>paths</span><b>→</b><span>Value<br>portfolio</span><b>→</b><span>Collateral &amp;<br>exposure</span><b>→</b><span>xVA &amp;<br>risk</span></div>

## Simulation grid and measures

`SimulationGrid.from_portfolio(book, today, reporting_dates, agreements=...)` builds the date grid automatically by combining reporting cutoffs with contractual coupon, fixing, payment and exercise dates, plus CSA margin-call, settlement and MPOR close-out dates. CPI release dates are inserted internally whenever inflation is registered (pass `include_cpi=True` to expose them on the grid).

`MarketSimulator(models).simulate(market, grid, n_paths, measure=...)` supports two measures:

- **Domestic risk-neutral (`measure="Q"`, default).** Integrates Gaussian short rates jointly, includes cross-variance convexity in derived spread curves, and applies the FX quanto drift adjustment when foreign rates correlate with FX. Under `Q`, discounted future cash flows are priced using the domestic money-market account (`paths.discounts`).
- **Physical (`measure="P"`).** Uses the supplied physical drifts (or overrides registered via `models.set_physical` and `models.set_physical_fx`), arithmetic FX drift, and historical seasonal inflation trends. Use `P` paths for market risk (`VaR` and `ES`); `portfolio_risk` requires an explicit `allow_q=True` before evaluating tail risk on `Q` paths.

For large books or many paths, `MarketSimulator.simulate_blocks(..., block_size=..., n_workers=...)` processes independent path blocks in parallel while keeping memory bounded.

## Pathwise portfolio valuation

`Portfolio.valuate_scenarios(paths, currency)` returns a `ScenarioValuation` with arrays indexed by `(date, path, position)`:

- **Row zero** holds the initial mark-to-market on `market.t`.
- **Subsequent rows** hold open mark-to-market **after settlement** (`open_mtm`). Settled cash flows (`flows`) are translated to reporting currency on their payment date and reinvested in the reporting funding account (`cash`), giving total path wealth $\text{wealth} = \text{open\_mtm} + \text{cash}$ and total P&L.
- **Kernels.** Swaps, forwards, NDFs, bonds and options (`Option`, `Caplet`, `Cap`, `Floor`, `Collar`, `Swaption`) run through vectorized scenario kernels directly on simulated slices. `BondPosition` supports named credit curves (`CurveKey`), residual Z-spreads, or explicit default simulation via `SurvivalCurve` and `DefaultScenarios`.
- **FX surface policies.** Option marks accept `fx_policy` (`"forward_variance"`, `"sticky_delta"`, `"sticky_strike"`, or `"model"` for Heston/Merton).

## Netting, collateral and exposure

Each `Counterparty` groups trade IDs into one or more `NettingSet` objects and carries a `SurvivalCurve`:

- Close-out netting (`close_out_netting=True`) and payment netting are separately opt-in; disjoint sets are floored independently.
- A `CSA` specifies thresholds, minimum transfer amounts (`mta_cpty`, `mta_own`), call frequency, settlement lag, margin period of risk (`mpor_days`), independent amount, haircuts, rounding and `reuse_received`. Positive collateral balances represent collateral received. During MPOR, the earlier settled collateral balance is frozen while missed contractual cash flows accrue through close-out.
- `ExposureCalculator.calculate(values, counterparty, simulation=paths)` produces an `ExposureProfile` with pathwise positive/negative exposures, **EE**, **NEE**, **EPE**, **ENE**, **Effective EE**, **EEPE**, discounted profiles and **PFE** at any quantile.

### Thresholds and minimum transfers

For a bilateral CSA, `threshold_cpty` applies when the clean net mark is positive and `threshold_own` when it is negative. The ledger accounts for outstanding calls before testing the transfer against `mta_cpty` for receipts or `mta_own` for deliveries. It rounds a qualifying transfer toward zero in multiples of `rounding`. The four thresholds and minimum amounts default to zero.

For example, with a USD 100,000 counterparty threshold, a USD 50,000 MTA and no existing margin, a USD 140,000 mark leaves a USD 40,000 transfer below the minimum. At USD 160,000 the full USD 60,000 is due, assuming no haircuts or rounding. A delayed call changes funding only on settlement.

## Credit curves and wrong-way risk

`SurvivalCurve` uses Act/365 time, piecewise-constant nonnegative hazard rates and flat terminal hazard:

- Fit risk-neutral curves from CDS spreads (`build_survival_curve`, `CDSQuote`, `cds_cs01`), bond dirty prices (`survival_curve_from_bonds`), Z-spreads (`survival_curve_from_z_spread`), or peer pools (`proxy_curve`).
- Derive physical curves from credit ratings via `TransitionMatrix.survival_curve`.
- Model **wrong-way risk** with `wrong_way_risk(curve, dates, score, beta)`: a lagged log-linear score rescales path hazard rates while refitting each interval's baseline intensity so the marginal survival curve is preserved.

## Bilateral xVA and capital models

`XVACalculator.calculate` accepts a single derivative, a `Position`, a `Portfolio`, a `ScenarioValuation`, or an `ExposureProfile`, and computes bilateral credit, funding, margin and capital valuation adjustments:

$$
\text{total} = \text{DVA} - \text{CVA} + \underbrace{(\text{FBA} - \text{FCA})}_{\text{FVA}} + \text{CollVA} - \text{MVA} - \text{DFVA} - \text{KVA}.
$$

| Component | Sign convention | Pathwise driver |
|---|---|---|
| **CVA** | Positive loss charge | Discounted positive exposure weighted by counterparty first-to-default intensity |
| **DVA** | Positive benefit | Discounted negative exposure weighted by own first-to-default intensity |
| **FCA / FBA** | `FVA = FBA - FCA` | Clean MTM net of reusable settled collateral times `borrowing_spread` / `lending_spread` |
| **CollVA** | Signed adjustment | Clean collateral carry less actual settled collateral carry (opt-in) |
| **MVA** | Positive charge | Posted segregated `initial_margin` times `margin_spread` |
| **DFVA** | Positive charge | Direct clearing member `default_fund` contribution times `default_fund_spread` |
| **KVA** | Positive charge | Outstanding regulatory or economic `capital` times `cost_of_capital` |

Funding, margin and capital parameters live in `XVACosts`. Balances and spreads accept scalars, date/interval vectors, path matrices, deterministic `Curve` objects, simulated `CurveKey` accounts, or dynamic callbacks. For regulatory methodologies that inspect contracts, ratings or cross-counterparty netting (such as SA-CCR or BA-CVA), subclass `InstrumentCapitalModel`, `CounterpartyCapitalModel`, or `PortfolioCapitalModel` and pass one or more models to `XVACosts(capital=...)`.

Use `XVACalculator.incremental(...)` to measure the marginal xVA impact of adding a single trade (including its effect on netting, CSA calls and dynamic capital), and `XVACalculator.portfolio(...)` to aggregate across multiple counterparties.

### Comparing funding across agreements

Let $G$ be the clean net mark plus the market value of posted collateral less the cash available from received collateral. On each interval the funding cost is the positive part of $G$ times the borrowing spread. The benefit is the magnitude of its negative part times the lending spread. The engine holds the opening balance fixed and integrates the discount factor and joint survival across the interval. Include observation dates between calls to capture changes in the funding requirement.

The [worked example](../recipes/simulation_xva.md#compare-cash-and-bond-collateral) compares two substitution policies on the same simulated markets. Section 6 of [notebook 06](https://github.com/oliverm91/fintoolsom/blob/main/quantlib-comparison/06_montecarlo_valuation_scenarios.ipynb) compares FCA, FBA and FVA across 12 scenarios. An independent implementation uses QuantLib paths, bond prices and survival curves to reconstruct margin and integrate funding. A separate check replays identical marks and discount factors to isolate differences in the margin and funding calculations.

## CollVA and cheapest-to-deliver collateral

A swap's `collateral_index` continues to determine its clean price. Existing
CSAs using `collateral_currency` and `collateral_index` simulate margin as
before and leave CollVA at zero. To opt in, specify `eligible_collateral`
on the CSA instead. For a CLP market with ICP as the funding index, USD
under ICP as a derived curve and a USD/CLP FX model, use

```python
from fintoolsom.market import Currency
from fintoolsom.portfolio import Portfolio
from fintoolsom.risk import (
    CSA, EligibleCollateral, NettingSet, XVACalculator,
    ctd_discount_curve, static_collva,
)
from fintoolsom.simulation import MarketSimulator, SimulationGrid

usd = EligibleCollateral(Currency.USD, SOFR)
clp = EligibleCollateral(Currency.CLP, ICP)
csa = CSA(eligible_collateral=(usd, clp), call_days=7)
book = Portfolio([swap])
grid = SimulationGrid.from_portfolio(book, market.t, agreements=[csa])
paths = MarketSimulator(models).simulate(market, grid, 4000, measure="Q", seed=42)
group = NettingSet(book.ids, close_out_netting=True, csa=csa)
result = XVACalculator.calculate(book, sets=group, simulation=paths)
print(result.collva, result.total)
```

### Choosing a calculation

- For perfect margin in one currency, `static_collva(swap, market, Currency.CLP, SOFR)` gives the exact difference between two clean prices. This is zero for a swap already discounted under SOFR.
- For deterministic switching, `ctd_discount_curve(market, (usd, clp), grid.dates)` builds a domestic discount curve. Each future pillar ends a decision interval. Include every payment date and at least two future dates. Pass this curve as the last argument to `static_collva` to reprice on that grid.
- Passing `simulation=paths` to `ctd_discount_curve` estimates the discounted value of a **unit domestic payment** by averaging path discount factors. For payoffs correlated with the basis, use the joint portfolio simulation.
- The running adjustment in `XVACalculator` is a **first-order approximation** on clean marks. Use it once, without adding a separate static adjustment. It excludes feedback into margin calls. With settled cash $C_k$ positive when received, it integrates

$$
\mathbb{E}^{Q}\!\left[\int_0^T D_d(0,t) S_{B,C}(t)
\left(\sum_j q_{\mathrm{ref},j}(t)V_j(t) - \sum_k q_k(t)C_k(t)\right)dt\right].
$$

Here $S_{B,C}$ denotes joint survival and amounts use the reporting currency
with the corresponding pricing weights. The reference term applies to each
trade's **full** clean mark, even below a threshold. The actual term uses
settled VM at the start of the interval. The MPOR freeze affects close-out
only. Perfect matching margin cancels the reference term. Infrequent calls
or settlement lags can leave gaps even with a single eligible currency.
The unsecured residual goes to FVA. Segregated received cash assumes
investment at the currency funding rate and gives no FVA relief.

### Simulation conventions

Cash remuneration spreads and optional all-in floors use continuously
compounded Act/365 decimals. Floors apply per simulation interval. The
poster ranks projected carry over the next settlement period using the
state at the call, with the floor applied to projected interest. Realized
interest accrues only after settlement. This is a myopic choice with
symmetric funding, no fees and no inventory constraints.

- `FULL` permits switching the entire balance at each call.
- `INCREMENTAL_ONLY` chooses new postings and returns the lowest-ranked balances first.
- `NONE` uses the first asset only.

The single cash asset ledger uses native units for calls, thresholds and
balances. With bonds or multiple active assets these totals and terms use reporting
currency. `ledger.asset_balances` always records native units by date, path
and active asset. Precomputed valuations require ungrouped clean
`collateral_indices`, preserved by `ScenarioValuation.select`.

The raw simulated interest and funding accounts have separate Gaussian
curve shifts. For the pricing spread $q=c-f$, the engine recenters their
integrated factor difference for FX quanto drift and fits the combined
domestic rate to the clean curve. For centered integrated factors $X$,
the drift correction to the initial integrated forward basis is
$[\operatorname{Var}(X_d+X_c-X_f)-\operatorname{Var}(X_d)]/2$.
This preserves the single-currency discount benchmark in expectation.
It leaves actual remuneration accounts and existing market curves unchanged.
This model requires deterministic or shifted Gaussian rate curves and
excludes stochastic Heston quanto drift on relevant factors. Use Q paths
and Q credit curves.

### Bond collateral

A single CSA can list cash and any bond accepted by `BondPosition`, including
`CLBond` in UF and `InternationalBond` with fixed, floating, mixed or amortizing
payments. Provide the bond's discount curve and the relevant FX or inflation
dynamics. The grid includes collateral fixings, payments and maturity when
you pass the CSA to `from_portfolio`.

For a USD bond called `bond`, the following setup permits the posting party
to choose between cash remunerated at SOFR and a security financed at 4.5%.

```python
from dataclasses import replace
from fintoolsom.risk import EligibleBondCollateral, ExposureCalculator, XVACosts

security = EligibleBondCollateral(
    bond, haircut=0.08, repo_rate=0.045, repo_haircut=0.03,
)
full = CSA(
    eligible_collateral=(usd, security), call_days=7,
    substitution_mode="FULL", ctd_funding_spread=0.012,
)
increments = replace(full, substitution_mode="INCREMENTAL_ONLY")
grid = SimulationGrid.from_portfolio(book, market.t, agreements=[full, increments])
paths = MarketSimulator(models).simulate(market, grid, 4000, measure="Q", seed=42)
marks = book.valuate_scenarios(paths, Currency.CLP)
for terms in (full, increments):
    group = NettingSet(book.ids, close_out_netting=True, csa=terms)
    profile = ExposureCalculator.calculate(marks, group, simulation=paths)
    ledger = profile.collateral[0]
    result = XVACalculator.calculate(profile, costs=XVACosts(borrowing_spread=0.012))
    print(terms.substitution_mode, result.collva, result.fva)
```

#### Haircuts, calls and returns

- The credit fraction for each asset is $v=(1-h)(1-h_{FX})$. Specify
  `fx_haircut` only where the agreement calls for an additional FX haircut.
  Both inputs are fractions. A common `CSA.haircut` multiplies the credit
  fraction by another $1-h_{CSA}$. With an 8% haircut and no other reductions,
  USD 100 of cover requires USD 108.70 of dirty market value.
- The poster maximizes the projected local return less currency funding
  and `ctd_funding_spread`, per unit of coverage. This assumes the same
  decision rule on both sides, unrestricted purchases and fractional face.
  The spread affects the choice only. Set `XVACosts` separately for FVA.
- `FULL` permits a replacement even when the net transfer falls below the
  MTA. In `INCREMENTAL_ONLY`, unchanged exposure can still require a top-up
  after a price drop or coupon. A change of sign releases the old holdings
  before the new posting. A security maturing by settlement cannot cover that
  settlement. Include a fallback asset if the exposure can outlast the bond.
- `ledger.asset_calls` records signed transfer instructions in original face
  or native cash. `asset_balances` holds settled units and `asset_values`
  their gross reporting-currency values. With bonds or multiple assets,
  `calls`, `settled` and `pending` use reporting units after asset haircuts,
  while `balance` is gross. `effective` uses all haircuts and reprices
  frozen units at close-out, including changes in dirty price and FX.
- Coupons, amortization and redemption belong to the poster. Received bonds
  relieve funding only if `reuse_received=True` and repo financing is
  specified. A 3% `repo_haircut` makes 97% of the dirty value available as
  cash. The receiver pays the repo spread on those proceeds. The poster
  funds the full purchase. The residual funding requirement enters FVA.

#### Choosing the bond return

Use `discount_curve_key` and optional `z_spread_bps` for issuer pricing,
or a Q `survival` curve with risk-free discounting. The separate
`repo_curve_key` specifies a financing curve in the bond currency.
Alternatively `repo_rate` sets a flat continuous Act/365 rate. Rates and
return forecasts use annual decimals.

| `BondCollateralMethod` | Information used for selection | Poster return in the running adjustment |
| --- | --- | --- |
| `FORWARD_CARRY` (default) | Repo rate or projected repo curve | Locked financing return rolled each simulation step |
| `YIELD_CARRY` | Continuous Act/365 yield implied by today's dirty price and projected promised payments | Opening yield on each step, for indicative analysis |
| `TOTAL_RETURN` | Explicit `expected_return` or projected repo return | Realized local dirty-price change plus payments, relative to the opening price |

For the forward hedge, `bond_forward_price(security, market, delivery)`
returns the dirty forward per 100 original principal. Delivery is ex payment.
With financing and reinvestment on the same repo curve,

$$
F_{t,T}=\frac{P_t-\sum_{t<u\le T}C_u D_{repo}(t,u)}{D_{repo}(t,T)}.
$$

Adding reinvested payments back gives a gross return of $1/D_{repo}(t,T)$.
The running calculation uses this identity and subtracts the corresponding
currency financing return. A unit CTD curve supports only symmetric forward
carry with zero repo haircut and no explicit issuer default events.

Yield includes credit compensation and assumes the projected payments are
made. Treat it as indicative. For realized issuer losses, use `TOTAL_RETURN`
with a Q survival curve and `default_rows` from `DefaultScenarios.sample`
on the same grid and paths. The owner receives recovery and the defaulted
security loses all collateral value. A survival curve alone prices the
surviving security without generating default events. Realized price moves
and future default events never enter the current decision.

## Central counterparties (CCPs) and trade lineage

Every `Position` and `BondPosition` preserves both its commercial and legal risk-bearing identity through optional keyword-only lineage fields: `counterparty` (executing dealer), `ccp` (clearing house, `None` when bilateral), `clearing_account` (segregated house or client account), and `clearing_status` (`BILATERAL`, `PENDING_NOVATION`, or `CLEARED`). `Portfolio` exposes both views without workarounds:

- `by_executing_counterparty()` groups trades by executing dealer (commercial view).
- `by_risk_bearer()` groups cleared trades by `( "CCP", ccp_id, account_id )` and bilateral or pending-novation trades by `( "COUNTERPARTY", counterparty_id )` (legal netting view).

Clearing houses are modeled natively via `CCP` and `ClearingAccount`:

- **Multilateral netting and settlement style.** Cleared trades executed with different dealers novate into the same `ClearingAccount` netting set (zero threshold, daily variation margin, `mpor_days` typically 5 for house accounts or 10 for client accounts). `SettlementStyle.STM` (Settled-to-Market) resets MTM daily via cash settlement; `SettlementStyle.CTM` (Collateralized-to-Market) posts variation margin as collateral.
- **Initial Margin and Default Fund.** Plug an `InitialMarginModel` (`QuantileMPORMarginModel` or `ScheduleMarginModel`) into a `ClearingAccount` to compute dynamic pathwise IM and MVA. Direct clearing members (`ClearingRole.DIRECT_MEMBER`) may specify a `default_fund` and `default_fund_spread`, producing **DFVA**; client clearing (`ClearingRole.CLIENT`) forbids direct default fund postings.
- **QCCP regulatory capital.** Pass a `CCPCapitalModel` alongside bilateral `CounterpartyCapitalModel` hooks in `XVACosts(capital=...)`. Qualified CCPs (`is_qccp=True`) are automatically exempted from bilateral `CounterpartyCapitalModel` (e.g., BA-CVA) and routed exclusively to `CCPCapitalModel`.
- **Topology resolution and novation analytics.** `resolve_clearing_topology(book, counterparties, ccps)` automatically partitions a portfolio into bilateral netting sets and per-account CCP netting sets while rejecting inconsistent assignments. `XVACalculator.portfolio(..., ccps=[...])` populates `by_counterparty`, `by_ccp`, `by_clearing_account` and `dfva`, and `XVACalculator.clearing_impact(book, trade_ids, ccp, ...)` evaluates the exact before/after CVA, FVA, MVA, DFVA, KVA and total xVA impact of novating a subset of trades.

## Portfolio sensitivities, market risk and stress testing

`fintoolsom.risk` provides deterministic bump-and-revalue sensitivities, tail-risk attribution and unified reporting across mixed portfolios (swaps, forwards, NDFs, options, bonds, CDS, repos and pactos):

- **Interest-rate DV01 and key-rate DV01.** `portfolio_dv01` bumps each active curve by ±1 bp (with optional convexity and `ModelSet` spread propagation so shifting a base curve like `ICP` shifts derived spread curves like `BTP` while keeping spreads fixed). `portfolio_key_rate_dv01` partitions rate risk across tenor buckets using `"zero_tent"` or `"forward_bucket"` weights that sum cleanly to parallel DV01. `portfolio_quote_dv01` computes market-quote DV01 and hedge ratios via `"rebootstrap"` or `"jacobian"`.
- **FX delta, credit, and vega.** `portfolio_fx_delta` reports currency sensitivity, FX gamma and spot-equivalent notional per pair (including optional UF shocks). `portfolio_cs01` and `portfolio_jtd` measure credit spread DV01 and jump-to-default P&L for `BondPosition` and `CDS`. `portfolio_vega` computes parallel and bucketed vega across FX volatility surfaces, cap/floor surfaces and swaption cubes.
- **xVA sensitivities.** `xva_cs01` bumps counterparty and own survival curves directly on cached exposure profiles; `xva_sensitivities` computes common-random-number (CRN) rate and FX sensitivities of CVA, DVA, FVA, MVA and total xVA.
- **Market risk, attribution and stress testing.** `portfolio_risk(valuation, alpha, horizon=...)` and `tail_risk(...)` compute empirical **VaR** and exact **Expected Shortfall (ES)** on total P&L. `portfolio_risk_attribution` decomposes portfolio VaR and ES into exact additive `component_es` and `component_var` contributions alongside standalone and incremental metrics. `stress_test(book, market, currency, scenarios, models=...)` revalues every position under `StressScenario` curve and FX shocks via shallow market cloning.
- **Unified report.** `build_portfolio_risk_report` assembles MTM, DV01, KRD, FX delta, CS01, JTD, vega, VaR/ES, risk attribution, exposures and xVA into a single serializable `PortfolioRiskReport`.

Run the [Monte Carlo and xVA walkthrough](../recipes/simulation_xva.md) or the [Portfolio risk, Repos and CCPs walkthrough](../recipes/portfolio_risk.md), or see the [simulation](../api/simulation.rst) and [risk/xVA](../api/risk.rst) API pages.
