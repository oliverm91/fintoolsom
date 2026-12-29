## v5.2.0 (2026-12-29)

### Added

- **Secured financing (`Repo` & `Pacto`).** Added `Repo` (1..N `InternationalBond` collaterals), `Pacto` (1..N `CLBond` or `Deposit` collaterals; CLP monthly linear Act/30 default and USD/CLF annual linear Act/360 default, configurable via `Rate`), `RepoSide` (`ASSET`/`LIABILITY`), `CollateralItem`, `AgreementMarginSummary` and `agreement_margin_summary` in `fintoolsom.fixedIncome`. Integrated into `Calculator.valuate`, `Portfolio`, `SimulationGrid.from_portfolio` and `ScenarioValuation` with FX-only accrued mode (`valuation_mode="accrued"`, `fx_mode="spot"`), optional discounted MTM mode (`valuation_mode="discounted"`) and open repos (`is_open=True`, `notice_days`).
- **Native CCP modeling & trade lineage.** Added `ClearingStatus` (`BILATERAL`, `PENDING_NOVATION`, `CLEARED`) and optional keyword-only lineage fields (`counterparty`, `ccp`, `clearing_account`, `clearing_status`, `is_cleared`) on `Position` and `BondPosition`, plus commercial vs. risk-bearer views on `Portfolio` (`by_executing_counterparty`, `by_risk_bearer`, `cleared_ids`, `bilateral_ids`). Added `CCP`, `ClearingAccount`, `ClearingRole` (`DIRECT_MEMBER`/`CLIENT`), `SegregationType`, `SettlementStyle` (`STM`/`CTM`), `InitialMarginModel` (`QuantileMPORMarginModel`, `ScheduleMarginModel`), `CCPCapitalContext`, `CCPCapitalModel`, `ClearingTopology`, `resolve_clearing_topology` and `ClearingImpactResult` in `fintoolsom.risk`. Extended `Counterparty.default_csa`, `ExposureCalculator.calculate`, `XVAResult` (`dfva`, `dfva_steps`, `by_ccp`, `by_clearing_account`), `XVACalculator.portfolio` (multilateral CCP netting, DFVA and QCCP exemption from bilateral `CounterpartyCapitalModel`) and `XVACalculator.clearing_impact`.
- **Portfolio sensitivities, risk attribution & unified reporting.** Added `portfolio_dv01` (with optional convexity and `ModelSet` spread propagation), `portfolio_key_rate_dv01` (`"zero_tent"` and `"forward_bucket"`), `portfolio_fx_delta` (with optional FX gamma, spot-equivalent notional and UF shocks), `portfolio_cs01`, `portfolio_jtd`, `portfolio_vega` (FX, cap/floor and swaption surfaces), `portfolio_quote_dv01` (`"rebootstrap"` and `"jacobian"`), `portfolio_risk_attribution` (exact additive `component_es` and `component_var`, standalone and incremental VaR/ES), `xva_cs01`, `xva_sensitivities` (common-random-number rate and FX xVA sensitivities) and `build_portfolio_risk_report` (`PortfolioRiskReport`) in `fintoolsom.risk`. Added curve segment bumping (`PillarCurve.bump_segment_bps`) and volatility surface bump helpers (`VolatilitySurface.parallel_bump`/`bump_tenor`/`with_foreign_curve`, `CapFloorVolSurface.parallel_bump`/`bump_expiry`, `SwaptionVolCube.parallel_bump`/`bump_slice`).

### Performance

- **Stress testing & sensitivities.** Replaced full deep copies in `StressScenario.apply` with shallow market cloning (`_shallow_clone_market`) and reused `ValuationBatch` across bumped valuations in portfolio sensitivity routines.

### Docs

- Added runnable walkthrough [Portfolio sensitivities, Repos, Pactos and CCPs](docs/recipes/portfolio_risk.md), updated [Monte Carlo & xVA methodology](docs/methodology/simulation-xva.md), [International bonds & risk methodology](docs/methodology/bond-risk.md), [glossary](docs/glossary.md), [cookbook](docs/cookbook.md), API references (`fixedIncome`, `portfolio`, `risk`) and `README.md`.
- Added [notebook 07](quantlib-comparison/07_risk_sensitivities_ccp_ore.ipynb) and `quantlib-comparison/ore_helpers.py` cross-validating parallel/key-rate DV01, FX delta, CS01, vega, `Repo`/`Pacto` and native CCP multilateral netting against Open Source Risk Engine (ORE 1.8).

## v5.1.0 (2026-12-29)

### Added

- **Bond collateral.** Added `EligibleBondCollateral` for `CLBond` and `InternationalBond`, with pathwise dirty prices, coupon and principal payments, issuer default scenarios and separate contractual, FX and repo haircuts. Choose forward carry, indicative yield or realized total return.
- **CSA substitution.** Added `FULL`, `INCREMENTAL_ONLY` and `NONE` policies, per-asset calls, settled balances and market values. The ledger accounts for settlement lags, maturity and collateral revaluation during the margin period of risk.
- **Cash CollVA and CTD.** Added opt-in cash collateral schedules, deterministic repricing, risk-neutral cheapest-to-deliver curves and signed CollVA in standalone, portfolio and incremental xVA. Existing single-index CSAs retain their clean discounting and zero CollVA.
- **Stochastic models & risk factors.** Added `OrnsteinUhlenbeck`, `SquareRoot`, `GBM`, `PiecewiseVol`, `Vasicek`, `CIR`, `CIRPlusPlus`, `HullWhite1F`, `G2PlusPlus`, `GaussianSpreadModel`, `InflationModel`, `MertonJumpDiffusion`, `HestonFX`, `SABRModel` (Obloj 2008), and Bachelier / Shifted Black pricing, greeks and implied-vol helpers in `fintoolsom.models`. Added `AdditiveSpread` and `InflationSpread` in `fintoolsom.risk_factors` for derived spread curves.
- **Rate options & volatility surfaces.** Added `Caplet`, `Floorlet`, `CapFloorOption`, `Cap`, `Floor`, `Collar`, `Swaption`, `SwaptionSettlement` and builders (`cap`, `floor`, `collar`) in `fintoolsom.derivatives`, with valuation, greeks (`RateOptionGreeks`) and implied vols on `Calculator`. Added `CapFloorVolQuote`, `SwaptionVolQuote`, `strip_caplet_vols`, `CapFloorVolSurface` and `SwaptionVolCube` in `fintoolsom.market` (stored via `Market.set_cap_floor_vol_surface` / `set_swaption_vol_cube`).
- **Market histories, named curves & deterministic carry.** Added point-in-time `MarketHistory`, `MarketHistoryView` (`as_of`), `CurveHistory` (including `PCAResult`), `DiscountCurveKey`, `QuoteHistory` and `VolatilitySurfaceHistory`, plus `Market(t, history=...)`. Added `CurveKey(name, currency)` for named spread curves, `Market.age(u)` for deterministic carry of curves, fixings, FX, UF and volatility surfaces, and `OvernightRateHistory.set_realised_discounts`.
- **Calibration.** Added `fintoolsom.calibration` with `HistoricalCalibrator` (`ols`, `mle`, `covariance`, `kalman`, `realized`), `MarketCalibrator`, `HybridCalibrator`, `estimate_correlation`, `fx_total_log_variance`, `CalibrationResult` and option calibration targets (`BondOption`, `CapFloor`, `Swaption`, `FXOption`).
- **Joint market simulation.** Added `fintoolsom.simulation` with `ModelSet` (linked rate, derived spread, FX and inflation drivers plus physical `P` drift overrides via `set_physical` and `set_physical_fx`), `SimulationGrid` (`from_portfolio`), `MarketSimulator` (`simulate`, `simulate_blocks`) and `Simulation` (`get_market`, `rebootstrap`, and FX surface policies `forward_variance`, `sticky_delta`, `sticky_strike`, `model`).
- **Portfolio valuation.** Added `fintoolsom.portfolio` with `Position`, `BondPosition` (named spread curves, residual Z-spreads and explicit default simulation), `Portfolio`, `ScenarioValuation` and `valuate_scenarios`, and extended `Calculator.valuate` to `Position` and `BondPosition`.
- **Credit & risk / xVA.** Added `fintoolsom.credit` (`SurvivalCurve`, `proxy_curve`, `survival_curve_from_z_spread`, `survival_curve_from_bonds`, `DefaultScenarios`, `wrong_way_risk`, `RatingScale`, `CreditRating`, `TransitionMatrix`, and simplified spot `CDS` pricing/bootstrapping with `cds_cs01`) and `fintoolsom.risk` (`CSA`, `CollateralAgreement`, `CollateralLedger`, `CollateralSimulator`, `Counterparty`, `NettingSet`, `ExposureProfile`, `ExposureCalculator`, `TailRisk`, `tail_risk`, `portfolio_risk`, `StressScenario`, `stress_test`, `XVACosts`, `XVAResult`, `XVACalculator` covering CVA, DVA, BCVA, FCA, FBA, FVA, CollVA, MVA and KVA, and pluggable `InstrumentCapitalModel`, `CounterpartyCapitalModel` and `PortfolioCapitalModel` hooks).

### Performance

- **Calibration & simulation.** Added scalar fast-paths (`math.expm1`), symmetric variance evaluation, precomputed shift integrals and root caching in Gaussian processes, plus cached Gauss-Hermite nodes and a vectorized log-space Newton-Raphson solver in `Swaption` calibration.
- **Scenario valuation & memory.** Added vectorized option scenario pricers (`Option`, `Caplet`/`Cap`/`Floor`/`Collar`, `Swaption`) and pre-compiled swap kernels (BLAS `gemv`, O(1) OIS telescoping and matured-trade skipping) in `valuate_scenarios`, vectorized `SABRModel` and rate volatility surface evaluation, eliminated unnecessary 3D array copies in `ExposureCalculator` and `ScenarioValuation.select`, restricted `UFPaths.offsets` to requested dates, and added optional `n_workers` parallelism to `MarketSimulator.simulate_blocks`.

### Docs

- Added a [Monte Carlo walkthrough](docs/recipes/simulation_xva.md) and [collateral methodology](docs/methodology/simulation-xva.md) covering simulation, funding, collateral choice and the xVA sign conventions.
- Extended [notebook 06](quantlib-comparison/06_montecarlo_valuation_scenarios.ipynb) with SOFR and CollVA checks, coupon-bearing bond forwards and pathwise repricing. An independent funding calculation on QuantLib paths compares FCA, FBA and FVA across 12 scenarios, including asymmetric thresholds, minimum transfers, settlement lag, reuse and bond haircuts.
- Added the `quantlib-comparison/` cross-validation suite (6 notebooks benchmarking `fintoolsom` against QuantLib from day counts and international bonds through curves, derivatives, SABR, Nelson-Siegel-Svensson, stochastic models and Monte Carlo exposure/XVA).
- Added portfolio valuation and xVA workflows in `dev_data/` (`portfolio_valuation.ipynb`, `xva_portfolio.ipynb`, `portfolio_widgets.py`, `bloomberg.py`) backed by the synthetic `dev_data/data-fake.csv` and `dev_data/uf_spot.csv` datasets, and added `ipywidgets>=8.1,<9` to the `docs` dependency group.
- Added package guides `src/fintoolsom/calibration/README.md` and `src/fintoolsom/portfolio/README.md`, and updated `README.md`, `src/fintoolsom/market/README.md` and `src/fintoolsom/models/README.md`.

## v5.0.1 (2026-12-23)

### Docs

- Updated `README.md` to fix the `CLBond` quick-start `RateConvention` snippet (`RateConvention(Linear(), ThirtyE360())`), align the `Bond.get_swapped_yield` description with fixed-rate bonds, and mention `InternationalBond.get_risk`.
- Documented the `ThirtyE360` aliases (`Thirty360ICMA`, `Thirty360ISMA`, `ThirtyS360`, `Thirty360EU`) in `src/fintoolsom/dates/README.md`.

## v5.0.0 (2026-12-23)

### Breaking changes

- Removed the 18 pairwise conversion methods on `InternationalBond` (`get_dirty_price_from_clean_price`, `get_clean_price_from_dirty_price`, `get_present_value_from_dirty_price`, `get_present_value_from_clean_price`, `get_dirty_price_from_present_value`, `get_clean_price_from_present_value`, `get_dirty_price`, `get_clean_price`, `get_irr_from_dirty_price`, `get_irr_from_clean_price`, `get_amount_from_present_value`, `get_present_value_from_amount`, `get_amount_value`, `get_amount_from_dirty_price`, `get_amount_from_clean_price`, `get_dirty_price_from_amount`, `get_clean_price_from_amount`, and `get_irr_from_amount`). Use `InternationalBond.valuate(...)` instead; pass `compute_irr=False` to skip the yield solver when converting between prices, present value and cash amount.
- Removed `InternationalBond.get_yield_dv01`, `get_projection_dv01`, `get_discount_dv01` and `get_spread_dv01`. Use `get_dv01(date, irr, market=...)` for yield DV01 and `get_risk(date, market, ...)` for the full market DV01 breakdown.
- `BondValuation.irr` is now `Rate | None` (it is `None` when `compute_irr=False` and `irr` is not the input quote).

### Added

- Added `BondRisk` (`dv01`, `projection_dv01`, `discount_dv01`, `spread_dv01`), exported from `fintoolsom.fixedIncome`, and `InternationalBond.get_risk` to compute all four market sensitivities in a single pass.
- Added `compute_irr: bool = True` to `InternationalBond.valuate` and `InternationalBond.valuate_from_market`.
- Added market aliases `Thirty360ICMA`, `Thirty360ISMA`, `ThirtyS360` and `Thirty360EU` for `ThirtyE360` in `fintoolsom.dates`.
- Added Python 3.15 support.

## v4.0.1 (2026-12-22)

### Fixes

- `Bond.get_swapped_yield` now computes mid-coupon elapsed accrual fractions using the current coupon's own accrual day-count convention (instead of calendar days), ensuring exact par clean price alignment (`100.0`) in `PAR_COUPON_SWAP` and consistent accrued interest in `PAR_ASSET_SWAP` on mid-coupon dates.

## v4.0.0 (2026-12-22)

### Breaking changes

- `Bond.get_swapped_yield` signature changed to `(market, irr, target_currency, yield_convention=None, method=SwappedYieldMethod.PAR_COUPON_SWAP)`.
- Removed the `settlement_date` parameter from `Bond.get_swapped_yield`; conversion always settles on `market.t`.
- `Bond.get_swapped_yield` now only supports fixed-rate bonds (`CLBond` or `InternationalBond` without floating coupons) and requires `target_currency` to differ from the bond's currency.
- Default methodology changed to `SwappedYieldMethod.PAR_COUPON_SWAP`. Pass `method=SwappedYieldMethod.FX_FORWARD` to keep the previous FX-forward strip behavior.

### Added

- Added `SwappedYieldMethod` (`PAR_COUPON_SWAP`, `PAR_ASSET_SWAP`, `FX_FORWARD`), exported from `fintoolsom.fixedIncome`, supporting fixed-fixed cross-currency swap yield conversions alongside FX-forward cash-flow hedging.

## v3.0.0 (2026-12-19)

### Breaking changes

- Use `Rate(rc, rate=y)` and `r.rate` in place of the deprecated `rate_value` keyword and attribute.
- Construct conventions with a time fraction, for example `RateConvention(Linear(), Actual360())`. For a custom day count, pass `FixedBasis(day_count, base)` as the second argument. Read `rc.time_fraction` and, for fixed bases, its `day_count` and `base` attributes.
- Import `TimeFraction` and concrete fractions such as `Actual360`, `Actual36525`, `Actual365L` and `Thirty360BondBasis` in place of `TimeFractionBase` and the old `TF_*` aliases. Call `get_time_fraction()` in place of `get_coupon_factor()`.
- Import swap coupons and legs from `fintoolsom.cashflows.coupons` and `fintoolsom.cashflows.legs`. The symbols exported directly by `fintoolsom.derivatives.swaps` remain available.
- Use `fintoolsom.dates.last_known_uf_date(t)` in place of `market.uf.last_published_date(t)`.
- Removed the unused `Market.index_to_interest_rate_map` and `Market.interest_rate_to_index_map` fields. Omit the former constructor argument and use named arguments for the remaining market data.

## v2.0.0 (2026-12-18)

This release adds international bond pricing, floating-rate notes and FX-hedged yields. It also changes how rates are updated and how FX settlement dates enter valuations.

### Breaking changes and migration from v1.0.0

- **Rates are immutable.** Replace `r.rate = y` or `r.rate_value = y` with `r = r.with_rate(y)`. Use `r.bump_bps(1)` for a new quote one basis point higher. Construct a new `RateConvention` to change compounding or day count.
- **Conversion returns a new rate.** Replace `r.convert_rate_convention(rc, start, end)` with `r = r.convert_to(rc, start, end)`. Conversion preserves the accumulation factor for those dates. To reuse a number under a different convention, construct `Rate(rc, r.rate)`.
- **Market curves must match the valuation date.** Roll earlier curves to `market.t` before inserting them. Store the risk-free curve under the risk-free index and avoid a second key for its currency.
- **FX settlement affects valuation.** Use `market.get_fx_rate(t, pair)` for quoted spot and `market.get_cash_fx_rate(pair)` for immediate delivery. Provide both funding curves when the spot lag is nonzero. Low-level FX option pricing expects cash FX. Recheck forward points, cross-currency PVs and option values against the new settlement basis.

### Added

- **Bonds.** `InternationalBond.valuate` reconciles clean price, dirty price, accrued interest, yield, present value and settlement amount, including amortizing schedules. `CLBond` and `InternationalBond` share cash flows, yield inversion and risk calculations through `Bond`.
- **Floating notes.** Build fixed, term-rate, overnight and mixed schedules. Project payments from historical fixings and market curves, solve for a discount margin and separate projection, discount and margin DV01. Use `bond.coupons[i]`, `bond.spread` and `bond.index` to inspect contractual terms, or `bond.spreads` and `bond.indexes` when terms vary.
- **Hedging.** `Bond.get_swapped_yield` converts the purchase and each remaining payment at its delivery FX rate. It returns a `Rate` in the requested yield convention. Floating coupons use the current market projection.
- **Rates and dates.** Added periodic compounding, schedule-aware time fractions, discount-factor derivatives and preset conventions for deposits, bonds and overnight rates. Use `ICP_CONVENTION` and `SOFR_CONVENTION` for rate quotes. ICP and SOFR indexes still identify market observations.
- **Documentation.** The English manual includes an executable Chilean Treasury bond valuation, worked examples, valuation methodology, a Python API reference and an interactive USD/CLP forward calculation.

### Fixes and performance

- Deposit DV01 follows the quoted rate convention, including the monthly CLP basis. UF and USD deposit presets use simple annual Act/360.
- Overnight and fixed legs share coupon and projection logic. Fixed swap legs reuse the accrual context across coupons.
- The sample CLP/USD calibration applies the quoted cross-currency basis spread on the specified leg and represents ICP as a price index.

## v1.0.0 (2026-11-25)

First stable release since v0.7.1. It consolidates the changes of v1.0.0b1 to v1.0.0b21, which keep their detailed entries below. This section lists the net result: items a later beta replaced or removed are not repeated. **v1.0.0 is a major release with many breaking changes; read the migration notes under BREAKING CHANGE.**

### BREAKING CHANGE
#### Curves
- **rates**: `ZeroCouponCurve`, `ZeroCouponCurvePoint`, `LegacyCurve`, `InterpolationMethod.LogLinear`, `Market.zero_coupon_curve_mapper` and `get_zero_coupon_curve` are removed. Use `PillarCurve` (`PiecewiseConstant` is the log-linear shape; `PillarCurve.from_dfs` builds a curve from discount factors).
- **rates**: `IndexCurve` and `DiscountCurve` are one class, `PillarCurve(curve_date, knot_dates, forward_rates, interpolation_method, spot_rate=None)`. A curve carries no identity. `forward_rates[i]` is the average forward over segment `i` for every method. A curve needs at least 3 knots; `get_aged_curve` raises `ValueError` on or after the second-to-last knot. `Curve` declares the abstract `get_aged_curve`.
- **rates**: `InterpolationMethod.Linear` is renamed `PiecewiseLinear`.
- **market**: `Market.curves` is keyed by `Index` or `Currency` instead of id strings (`"ICP"`, `"USD_ICP"`), with `set_curve`, `get_index_curve`, `get_df` and `get_dfs`.
- **curve_builder**: `build_curves` takes one `interp_method` instead of `discount_interp_method` and `index_interp_method`, and raises `InsufficientQuotesError` when a build would leave a curve with a single segment.
#### Instruments, swaps and valuation
- **derivatives**: instruments only hold data; valuation moved to `Calculator` (`Forward.get_mtm`, `NDF.get_mtm`, `Option.get_mtm`, greeks, strikes from delta, ...). The FX option functions take the market and currency explicitly.
- **derivatives**: swaps are redesigned around typed legs and coupons. `DefaultSwap` and `FXCompensatedSwap` are replaced by `Swap`, and the `*SwapLeg` classes by `SwapLeg`, `FixedLeg`, `FloatingLeg`, `OvernightLeg`, `TermRateLeg`, ... `IndexedNDF` is removed: a UF forward is a CLF/CLP `NDF`.
- **derivatives**: `Calculator.get_leg_pv`, `get_leg_duration` and `get_leg_dv01` take a `LegSide` instead of a leg; `get_leg_dv01` raises `NotImplementedError` for a floating leg.
- **swaps**: a `SwapLeg` raises `ValueError` at construction when its coupons are out of order, a start date is not before its end date, an end date is after its payment date, or an FX fixing date is after its payment date. A deliverable `Swap` with a `CLF` leg raises `ValueError` (use `is_deliverable=False, payment_currency=...`).
- **market**: `LegSpec.time_fraction` is removed (it was never read).
#### Market, quotes and indexes
- **market**: index definitions are split from their data. `IborRateIndex`, `IborRateIndexData`, `IndexData` and `OvernightIndexData` are replaced by `OvernightRateIndex`, `OvernightInterestPriceIndex`, `TermRateIndex`, ... and their histories. `Market.add_index` takes a history; `Market.get_index` no longer takes a date. `RateIndex` takes a keyword-only `rate_convention`.
- **market**: `quote_date` is a required keyword-only field of every `InstrumentQuote`. `ForwardPriceQuote.to_outright` is removed. FX forward quotes default `spot_lag` to `CurrencyPair.spot_lag` (T+1 for USD/CLP and USD/CAD) instead of 2. Quotes on a pair holding `CLF` must be NDFs.
- **market**: `Locality` is an enum, and `Locality.EU` is the TARGET2 calendar (`"XECB"`) instead of German holidays, so EUR dates roll on TARGET2.
- **market**: `VolatilitySurface` and its interpolation classes move to `market.volatility_surface`, take `(days, deltas, vols, foreign_curve, interpolation_method)`, and are renamed `VolatilitySurfaceInterpolationMethod` / `VolatilitySurfaceInterpolationModel`. `DoubleCubicSpline` is replaced by `DoubleMonotoneCubic`; the two-step methods interpolate total variance, so values between tenors change.
- **market**: `uf.last_published_date` no longer takes a `calendar` (the CPI release calendar is the Chilean one).
#### Fixed income and models
- **fixedIncome**: `CLBond.get_present_value_zc`, `get_z_spread` and `get_irr_with_zcc` take any `Curve`; `get_duration` is renamed `get_duration_from_rate`. `Coupon.validate_inputs` and `Coupons.validate_residuals` are private.
- **models**: `NelsonSiegelSvensson.get_curve` and `calibrate` are removed (use `get_rate` / `get_df` and `calibrate_from_bonds`). `calibrate_from_bonds` and `calibrate_from_curve` are bounded least squares with analytic Jacobians and drop `method=`; `calibrate_from_bonds` weighs errors by duration by default (`duration_weighted=True`). `calibrate_from_curve` takes a `PillarCurve`. `lambda_` and `mu_` are the years to each hump, and the first hump calibrates down to 0.25 years.
#### Dates, rates and other
- **dates**: `ScheduleGenerator.generate_schedule` has a new `end_date` parameter before `stub_first`. `Days30EISDADayCountConvention` follows 2006 ISDA 4.16(h).
- **rates**: rate conventions print as `lin/act/360`, `lin`, `comp`, `exp` instead of `lact360`, `l`, `c`, `e`.
- **deps**: pandas is no longer a dependency; `holidays` floor raised to 0.88.

### Feat
- **curve_builder**: new `build_curves` bootstraps discount and index curves from market quotes in dependency order, with `report_currency`, `reprice_tol`, `sweep_tol` and `group_tol`. It raises `InsufficientQuotesError` and `RepricingError` and warns with `RedundantQuoteWarning`. New `build_curve_from_instruments` bootstraps a `PillarCurve` from instruments.
- **rates**: new `Curve` interface with `PillarCurve`, `ModelCurve` (a curve backed by any term-structure model), `parallel_bump_bps` and `get_aged_curve`. Interpolation: `PiecewiseConstant`, `PiecewiseLinear`, `CubicSpline`, `HermiteCubicSpline` and `ConvexMonotone`.
- **market**: quote family with `get_instrument()`: `IRSQuote`, `IRBasisQuote`, `CrossCurrencyFixedFloatQuote`, `CrossCurrencyFloatFloatQuote`, `ForwardPointsQuote`, `ForwardPriceQuote` and `UFForward`.
- **market**: the UF is a currency (`Currency.CLF`) quoted against CLP; UF/CPI helpers in `market.uf` and `last_known_uf_date`. New currencies `PEN` and `CAD`, `Locality.PE` and `Locality.CA`, `CurrencyPair.spot_lag`, `Market.get_accrual`, `Market.get_future_fx_rate`.
- **market**: volatility surfaces gain `VannaVolga` and `SVI` smiles and grid validation.
- **derivatives**: `Calculator.get_swap_mtm`, `get_leg_pv`, `get_leg_duration`, `get_leg_dv01` and `valuate_many`; `valuate(option, market, currency)` reports in any currency. Started swaps are valued exactly (realised plus projected fixings).
- **derivatives**: swaps support deliverable and non-deliverable settlement, cross-currency notional exchange (including `initial_exchange`), payment lags, `collateral_index` (also on `Forward` and `NDF`), `SimplifiedSwap`, and leg builders `fixed_leg`, `floating_leg`, `overnight_leg`, `term_rate_leg`, `xccy_floating_leg`. `LegSide` and `Swap.leg(side)`; compact `str(swap)`.
- **models**: `NelsonSiegel` (one hump) next to `NelsonSiegelSvensson`; `calibrate_from_instruments`, `calibrate_many_from_bonds`, `calibrate_many_from_curves`, `humps` / `estimate_humps`, and per-point fit errors in bps.
- **fixedIncome**: `CLBond.get_duration_from_curve` (Fisher-Weil).
- **dates**: `Term`, `TermUnit`, `get_calendar`, `get_joint_calendar`; calendars accept market codes such as `"XECB"` and `"XNYS"`; adjustment conventions accept a country code; `termination_date` for 30E/360 ISDA.

### Fix
- **dates**: Act/Act ISDA (infinite loop across year ends), Act/Act ICMA, Act/365L, NL/360, NL/365 (29 February), 30U/360 end-of-month and the Chilean Monday-holiday rule (Law 19.668); `ScheduleGenerator` dropped a date with `stub_first=False` and shifted dates after a short month; countries without a bank holiday category no longer fail.
- **market**: `Market(t=...)` could not be instantiated; `accrue_rates_custom_reset_days` did not accumulate periods; overnight fixings no longer depend on arrival order; `UFForward` settlement date; `Currency(CurrencyName.CLF)` default settlement currency.
- **fixedIncome**: `CLBond.get_z_spread` ignored `maxiter`; `tera_value` scaled by notional in `get_irr_from_amount`; `get_irr` tolerance scales with notional (>= 1e6); `get_dv01` is per bp of IRR; `Coupons.adjust_to_notional` also scales interest and flows.
- **curve_builder**: deterministic builds regardless of `PYTHONHASHSEED`; every non-local method gets the final joint solve; groups reading past a curve's built end are ordered correctly.
- **derivatives**: floating legs with payment lag value every started, unpaid coupon; unfixed term-rate coupons project over their fixing window; CLF/NDF and cross-currency leg sizing.
- **models**: Nelson-Siegel fits use a rank-truncated SVD and recover the curves bonds were priced on; empty or matured bond lists raise a clear `ValueError`; the caller's bond list is no longer sorted in place.

### Perf
- **models**: calibrations are 4-18x faster (least squares with analytic Jacobians, variable projection).
- **dates**: `Calendar` business-day tables make `is_business_day` and `add_business_days` lookups (`add_business_days(250)` 222 -> 0.50 us); legs share one calendar per country.
- **market**: faster overnight history updates and closest-past-rate lookups (bisection); FX history tracks its last date.
- **rates / curve_builder**: cached interpolators, curve discount factors precomputed, and the repricing check reuses each group's compiled `ValuationBatch`.

### Docs
- READMEs for `derivatives.swaps` and `curve_builder`; notebooks for curve methods.

### Tests
- Suite runs on 4 workers by default (`pytest-xdist`; `-n 0` for serial).
