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

## Credit curves and wrong-way risk

`SurvivalCurve` uses Act/365 time, piecewise-constant nonnegative hazard rates and flat terminal hazard:

- Fit risk-neutral curves from CDS spreads (`build_survival_curve`, `CDSQuote`, `cds_cs01`), bond dirty prices (`survival_curve_from_bonds`), Z-spreads (`survival_curve_from_z_spread`), or peer pools (`proxy_curve`).
- Derive physical curves from credit ratings via `TransitionMatrix.survival_curve`.
- Model **wrong-way risk** with `wrong_way_risk(curve, dates, score, beta)`: a lagged log-linear score rescales path hazard rates while refitting each interval's baseline intensity so the marginal survival curve is preserved.

## Bilateral xVA and capital models

`XVACalculator.calculate` accepts a single derivative, a `Position`, a `Portfolio`, a `ScenarioValuation`, or an `ExposureProfile`, and computes bilateral credit, funding, margin and capital valuation adjustments:

$$
\text{total} = \text{DVA} - \text{CVA} + \underbrace{(\text{FBA} - \text{FCA})}_{\text{FVA}} - \text{MVA} - \text{KVA}.
$$

| Component | Sign convention | Pathwise driver |
|---|---|---|
| **CVA** | Positive loss charge | Discounted positive exposure weighted by counterparty first-to-default intensity |
| **DVA** | Positive benefit | Discounted negative exposure weighted by own first-to-default intensity |
| **FCA / FBA** | `FVA = FBA - FCA` | Clean MTM net of reusable settled collateral times `borrowing_spread` / `lending_spread` |
| **MVA** | Positive charge | Posted segregated `initial_margin` times `margin_spread` |
| **KVA** | Positive charge | Outstanding regulatory or economic `capital` times `cost_of_capital` |

Funding, margin and capital parameters live in `XVACosts`. Balances and spreads accept scalars, date/interval vectors, path matrices, deterministic `Curve` objects, simulated `CurveKey` accounts, or dynamic callbacks. For regulatory methodologies that inspect contracts, ratings or cross-counterparty netting (such as SA-CCR or BA-CVA), subclass `InstrumentCapitalModel`, `CounterpartyCapitalModel`, or `PortfolioCapitalModel` and pass one or more models to `XVACosts(capital=...)`.

Use `XVACalculator.incremental(...)` to measure the marginal xVA impact of adding a single trade (including its effect on netting, CSA calls and dynamic capital), and `XVACalculator.portfolio(...)` to aggregate across multiple counterparties.

## Market risk and stress testing

- `portfolio_risk(valuation, alpha, horizon=...)` and `tail_risk(...)` compute empirical **VaR** and exact **Expected Shortfall (ES)** on total P&L.
- `stress_test(book, market, currency, scenarios, models=...)` revalues every position under `StressScenario` curve and FX shocks, propagating independent shocks through the `ModelSet` dependency graph.

Run the [Monte Carlo and xVA walkthrough](../recipes/simulation_xva.md) to execute these steps on a CLP/USD market, or see the [simulation](../api/simulation.rst) and [risk/xVA](../api/risk.rst) API pages.
