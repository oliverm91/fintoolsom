# Curve construction and repricing

A curve's key determines which cash flows it projects or discounts. The builder uses the same valuation rules as the trades it calibrates. To investigate a surprising rate, first check the price of the instrument that determined it.

## Choose the inputs

| Available data | Entry point | Target |
|---|---|---|
| Discount factors on known dates | `PillarCurve.from_dfs` | Recover the supplied knots |
| Bond yields and deposit quotes | `build_curve_from_instruments` | Match each instrument's value on one curve |
| Swap, basis and FX quotes | `build_curves` | Reprice fitted trades near zero in a common currency |
| Zero rates for a smooth factor model | `NelsonSiegelSvensson.calibrate_from_curve` | Fit continuous zeros and inspect residuals |

`build_curves(quotes, market)` fills the supplied market in place. Start with the valuation date, risk-free index, fixing histories, spot data and any existing curves. Check that cross-currency basis is on the intended leg and distinguish outright forwards from points.

## How a quote sets a pillar

A pillar is a date at which the solver can adjust a curve. A CLP overnight swap under ICP can constrain a single index curve. A cross-currency basis swap can read both index curves and the USD funding curve. Solving the latter requires enough independent quotes for the unknowns.

1. Identify the projection and funding keys read by each quote. Build the calibration instruments using their own schedules and collateral.
2. Group dependent curves and assign free pillars. A new curve needs at least two pillars. A group with insufficient independent inputs raises `InsufficientQuotesError`.
3. Solve for the pillar values that make the target trades reprice. A date-by-date sweep can be followed by a joint solve when repricing errors exceed `sweep_tol`.
4. Reprice the fitted instruments against the completed market. The default absolute limits are 0.01 per quote and 1.0 for the sum of absolute errors within a group, in `report_currency` (CLP by default). Breaching a limit raises `RepricingError`. These tolerances are in cash units, so changing position size matters.

A quote that owns no free pillar is reported through `RedundantQuoteWarning`. Its residual is a diagnostic and is excluded from fitted-quote checks. In the [73-quote snapshot](../recipes/hedging.md#inspect-the-calibration-inputs), five short basis quotes are redundant. Treating all 73 as exactly fitted would overstate the calibration.

## From factors to rates

The default `PiecewiseConstant` method holds the instantaneous forward constant between adjacent knots. Equivalently, interpolate the logarithm of the discount factor linearly. With positive factors $D(a)$ and $D(b)$, the continuous Act/365 rate between the dates is

$$
f(a,b) = \frac{\log[D(a)/D(b)]}{(b-a)/365}.
$$

A zero rate uses the curve date as $a$. For another quotation convention, convert the same growth factor with the requested day count and compounding. Averaging the endpoint zero rates generally produces a different forward.

## Diagnose a mismatch

If a calibration trade is off market, check the leg direction and spread units, spot settlement, payment lags, collateral and any missing fixings. If instrument prices match but interpolated rates differ, compare the interpolation method and rate convention. A fitted Nelson–Siegel–Svensson curve can smooth away an individual knot. Measure that error before substituting it for the original market curve.

[Build three curves](../recipes/market.md) · [Recover a forward and fit a model](../recipes/foundations.md#recover-discount-factors-from-a-curve) · [Builder API](../api/curve_builder.rst)
