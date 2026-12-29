# Stochastic models and calibration

Use `fintoolsom.models` and `fintoolsom.calibration` to move from static yield curves to joint dynamics for interest rates, spreads, FX and inflation. All rates and volatilities are annual decimals, and model times are Act/365 years from the valuation date.

<div class="ft-flow"><span>Build<br>curves</span><b>→</b><span>Choose<br>models</span><b>→</b><span>Calibrate<br>(P, Q or hybrid)</span><b>→</b><span>Link in<br>ModelSet</span></div>

## Short-rate and spread models

Every shifted rate model fits the initial discount curve exactly via `fit_curve(curve)` and exposes conditional discount factors `bond_price(t, T, state)` and conditional pricing curves `get_curve(day, state)`.

| Model | Factors | Initial curve fit | Typical role |
|---|---|---|---|
| `HullWhite1F` | 1 Gaussian factor | Exact (deterministic shift) | Foreign or single-factor OIS curve (e.g., SOFR) |
| `G2PlusPlus` | 2 correlated Gaussian factors | Exact (deterministic shift) | Domestic curve with curve-twist dynamics (e.g., ICP) |
| `Vasicek` | 1 Gaussian factor | Unshifted (least-squares fit) | Stationary academic or physical benchmark |
| `CIR` / `CIRPlusPlus` | 1 square-root factor | Unshifted / exact shift | Nonnegative short-rate dynamics |
| `GaussianSpreadModel` | 1 Gaussian factor on zero spread | Exact on initial spread | Basis (`USD` under `ICP`), inflation compensation, issuer spreads |

In `HullWhite1F`, the short rate is $r(t) = x(t) + \varphi(t)$ with $dx = -a x\,dt + \sigma(t)\,dW_t$. Volatility $\sigma(t)$ may be constant or piecewise constant via `PiecewiseVol`. In `G2PlusPlus`, $r(t) = x(t) + y(t) + \varphi(t)$ with two Ornstein–Uhlenbeck factors correlated by $\rho$. Both models support exact joint Gaussian transitions of the factor state and the integrated short rate $\int_t^u r(s)\,ds$.

## FX, inflation and SABR

- **FX models.** `GBM` provides constant-volatility lognormal spot dynamics. `MertonJumpDiffusion` adds compensated lognormal jumps with a Poisson mixture pricer. `HestonFX` adds stochastic variance with a Lewis Fourier pricer and quadratic-exponential (QE) simulation with martingale correction.
- **Inflation (`InflationModel`).** Combines a Gaussian expectation factor (fitted to nominal-minus-real spreads via `InflationSpread`) with monthly log CPI surprises and optional seasonal patterns (`InflationModel.from_history`). Published UF levels follow geometric daily reajuste rounded to cents, with log-linear interpolation between monthly nodes.
- **SABR and rate options.** `SABRModel` implements the Obloj (2008) smile expansion for both normal (`RateVolType.NORMAL`) and shifted Black (`RateVolType.SHIFTED_BLACK`) conventions. `CapFloorVolSurface` and `SwaptionVolCube` store stripped caplet and swaption smiles on `Market`, priced through `Calculator` (`Cap`, `Floor`, `Collar`, `Swaption`).

## Derived curves and risk factors

Instead of simulating every funding or credit curve independently, `ModelSet` builds derived curves from parent curves through `fintoolsom.risk_factors`:

- `AdditiveSpread`: extracts a continuous zero spread from the ratio of discount factors—for example `USD` discounting under `ICP` minus `SOFR`, or an issuer `CurveKey` minus its sovereign benchmark.
- `InflationSpread`: extracts nominal minus real zero rates so UF discounting stays linked to nominal rates and inflation expectations.

Calling `models.extract(market)` decomposes the market into independent factors and `models.reconstruct(factors)` round-trips every curve in dependency order.

## Historical, market and hybrid calibration

`fintoolsom.calibration` separates three calibration workflows, each returning a `CalibrationResult` with parameter sources, residuals and diagnostics.

| Calibrator | Inputs | What it fits |
|---|---|---|
| `HistoricalCalibrator` | `MarketHistoryView`, `CurveHistory`, FX or index history | Physical (`P`) dynamics via `ols`, `mle`, `covariance`, `kalman` or `realized` (for Heston) |
| `MarketCalibrator` | Initial curve and optional `BondOption`, `CapFloor`, `Swaption` or `FXOption` targets | Risk-neutral (`Q`) shift and volatility/reversion parameters (including piecewise-constant vols) |
| `HybridCalibrator` | Historical panel + today's curve + optional market options | Historical priors first, then exact initial curve and selected `market_parameters` with optional regularization |

Use `MarketHistory.as_of(t)` before extracting calibration panels so backtests never look ahead. `estimate_correlation(models, view, tenors, collateral=...)` projects historical yield changes onto fitted Gaussian loadings and FX log returns, returning a positive-semidefinite correlation matrix that preserves within-model `G2PlusPlus` correlations.

See the [Monte Carlo and xVA walkthrough](../recipes/simulation_xva.md) to calibrate, simulate and price a swap end to end, and the [calibration API](../api/calibration.rst) for full signatures.
