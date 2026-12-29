# Calibration and market scenarios

A `Market` contains data at one close. A [MarketHistory](../market/README.md#point-in-time-histories)
keeps dated curves, quotes, surfaces and fixing vintages. A `ModelSet` assigns
stochastic drivers and curve dependencies for a particular application.
`MarketSimulator` returns arrays and can materialize individual pricing markets.

## Historical dynamics with today's curve

Run this example from the repository root after preparing the local Bloomberg
history. [Market data setup](../../../dev_data/README.md#cierres-de-bloomberg)

```python
from datetime import timedelta

from dev_data.build_markets import build_markets
from market_checks.build_quotes import ICP, SOFR
from fintoolsom.calibration import HybridCalibrator, estimate_correlation
from fintoolsom.market import MarketHistory, Currency, CurrencyPair
from fintoolsom.models import G2PlusPlus, HullWhite1F, GaussianSpreadModel, GBM
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import ModelSet, MarketSimulator

history = MarketHistory.from_markets(build_markets())
t = history.dates[-1]
view = history.as_of(t)
market = view.get_market()
tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10]
usdclp = CurrencyPair(Currency.USD, Currency.CLP)
icp = view.get_curve_history(ICP)
sofr = view.get_curve_history(SOFR)
basis = view.get_curve_history(Currency.USD, ICP).get_spread_history(sofr)
hybrid = HybridCalibrator()

def fit(model, panel):
    result = hybrid.calibrate(model, panel, panel[t], tenors=tenors)
    print(result.parameter_sources, result.diagnostics["historical_at_bounds"])
    return result.model

models = ModelSet()
models.add_curve(ICP, fit(G2PlusPlus(), icp))
models.add_curve(SOFR, fit(HullWhite1F(), sofr))
models.add_derived_curve(Currency.USD, SOFR, AdditiveSpread(),
                         fit(GaussianSpreadModel(), basis))
fx = hybrid.calibrate(GBM(), view.get_fx_history(usdclp), as_of=t)
models.add_fx(usdclp, fx.model)
models.set_correlation(estimate_correlation(models, view, tenors, collateral=ICP))

dates = [t + timedelta(days=n) for n in (30, 90, 180, 365)]
paths = MarketSimulator(models).simulate(market, dates, 1000, seed=42)
scenario = paths.get_market(dates[0], path=7)
forward = scenario.get_future_fx_rate(dates[1], usdclp)
```

## Choosing an estimator

| Estimator | Data and assumptions |
|---|---|
| `HistoricalCalibrator("ols")` | Fits exact conditional means for OU and square-root models. Estimates diffusion from the scaled residuals. |
| `HistoricalCalibrator("mle")` | Uses Gaussian OU or noncentral chi-square transitions. GBM uses log returns over actual calendar intervals. |
| `HistoricalCalibrator("covariance")` | Fits annualized yield-change covariance to Gaussian factor loadings. This is a short-step approximation. |
| `HistoricalCalibrator("kalman", measurement_noise=0.0001)` | Fits a centered yield panel with a stationary Gaussian prior and independent measurement errors. The noise is an annual yield standard deviation. |
| `MarketCalibrator()` | Fits initial discount factors and optional price targets. |
| `HybridCalibrator()` | Estimates historical parameters first, then fits the current curve and any explicitly selected option parameters. |

For scalar calibration, pass a dated mapping, an index history or FX data.
ICP level ratios become realized rates in the index convention. Automatic
gap fills are omitted. A scalar Hull-White fit treats the series as a rate
proxy with a fitted mean. A scalar CIR++ fit requires the positive component
after removing the shift. For step-like overnight rates prefer constant-tenor
panels. The covariance and Kalman fits use the same reversion speeds for the
loadings and the historical dynamics. A fitted speed can reflect curve shape
and measurement noise. Inspect the sample, bound hits and the sensitivity to
the tenor set before transferring speeds to Q.

All fits return a `CalibrationResult` with the fitted model, period, parameter
sources, residuals and diagnostics. In a hybrid result the original fit is
available as `diagnostics["historical"]`. The transfer assumes unchanged
volatilities, correlations and any unselected reversions across measures.
It does not estimate a market price of risk. Shifted models match the initial
curve exactly. Unshifted Vasicek and CIR approximate it by least squares,
refitting the initial level and long-run mean by default in a hybrid fit.

## Price targets

Prices are PVs per unit notional. Times start at the valuation date.
`CapFloor` and European `Swaption` use a single curve and accept explicit
accruals. Swaptions exercise on the first schedule date and use nonnegative
coupons. For a market with an FX smile, `FXOption.from_market(market, pair,
expiry, strike)` builds a Black price for expiry-day delivery. A GBM fit
returns a constant volatility. This standalone FX price fit treats funding
curves as deterministic.

```python
from fintoolsom.calibration import BondOption, MarketCalibrator

quote = BondOption(expiry=1, maturity=3, strike=0.91, price=0.011)
q = MarketCalibrator().calibrate(HullWhite1F(), icp[t], [quote], fixed={"a": 0.2})
mixed = hybrid.calibrate(HullWhite1F(), icp, icp[t], tenors=tenors,
                         instruments=[quote], market_parameters=["sigma"],
                         regularization={"sigma": 0.1})
```

With just an initial curve the shifted Q fit retains supplied dynamics.
Use `fixed` for known parameters. In a hybrid fit, use `market_parameters`
to choose which dynamics to refit. A regularization weight multiplies the
parameter difference in the least-squares residual. For a standalone market
fit supply `(target, weight)` for each penalty. Instrument weights multiply
price errors. Inspect residuals and Jacobian rank when targets are scarce.

## Derived curves, FX and inflation

- `AdditiveSpread` extracts USD under ICP minus SOFR, using the ratio of DFs.
  `InflationSpread` extracts nominal minus real. `models.extract(market)` and
  `models.reconstruct(factors)` round trip the curves. `extract_history` gives
  the corresponding historical panels. USDCLP forward points follow from the
  spot settlement date and the two funding curves.
- Drivers follow `models.drivers`. The default matrix keeps each G2 correlation
  and assumes independence between models. `estimate_correlation` aligns closes,
  projects changes onto fitted Gaussian loadings and normalizes each block to
  preserve the within-model correlations. FX uses log spot changes. This
  short-step estimate ignores carry. An explicit matrix must be positive
  semidefinite and preserve each G2 correlation.
- The default measure is domestic Q. Quote FX in the currency of the funding
  index. The simulator integrates Gaussian rates jointly, includes cross
  variance in the shift of a derived curve and adjusts foreign drifts when
  correlated with FX. Under P it uses the supplied dynamics and GBM drift.
  Shifted rate scenarios under P retain the initial curve shift. CIR drivers
  are independent, with exact end states and trapezoidal integration. Refine
  the grid to check the integrated-rate error. Joint spread dynamics require
  shifted Gaussian curves.
- `models.add_inflation(ICP, inflation)` requires a CLF discount curve and
  published daily UF through `last_known_uf_date(t)`. Fit the expectation
  factor to the nominal minus real panel and pass it to
  `InflationModel.from_history(levels, expectations=factor, forecasts=forecasts)`.
  Forecasts are prior CPI decimal changes keyed by the first day of the CPI
  month. Without forecasts the residual also includes predictable changes.
  Use `as_of` for a cutoff. Seasonality starts at 24 observed months.
- Q starts from market forwards on monthly ninths. P uses the annual log
  trend and seasonal pattern. Independent log surprises arrive at releases
  even on a sparse simulation grid. Published levels follow geometric daily
  reajustes rounded to cents. Future real DFs interpolate log-linearly
  between monthly nodes. A worked example is in
  [the development check](../../../dev_data/stochastic_check.py).

`paths.states[day]` has shape (paths, drivers). `paths.discounts[key][day]`
holds realized path discount factors for rate curves. `paths.cash_fx[pair][day]`
is for immediate delivery. `get_market` converts to quoted spot and populates
overnight and FX observations at requested dates. Include all fixing dates
needed for pricing. Existing gap-fill conventions apply between grid dates.
Unassigned curves roll deterministically. Scenario markets omit volatility
surfaces and only simulate registered FX pairs. `paths.rebootstrap(day, quotes,
path=0)` accepts a full set of externally generated scenario quotes to run
the usual `build_curves` on that path.
