# fintoolsom.rates

Interest rates and the curves used for pricing.

## Rates (`Rates.py`)

- `RateConvention(interest_convention, day_count_convention, time_fraction_base)`.
  The default is compounded Act/365.
- Interest conventions: `LinearInterestConvention`, `CompoundedInterestConvention`
  and `ExponentialInterestConvention` (continuous).
- `Rate(rate_convention, value)` gives wealth factors, discount factors, accrued
  interest and conversion to another convention. Every method takes a date or a
  list of dates.

Use `Linear()`, `Compounded(frequency=2)` or `Continuous()`. For a nominal
annual rate y with m compounding periods the wealth factor is
`(1 + y/m) ** (m * tau)`. The default frequency is annual.
`get_df_derivative(y, tau)` and `get_df_second_derivative(y, tau)` differentiate
the discount factor with respect to the decimal quote.

`RateConvention(Linear(), Actual360())` and
`RateConvention(LinearInterestConvention, ActualDayCountConvention, 360)`
are equivalent. Conventions are immutable. Use `rc.time_fraction` and
`rc.compounding` for all conventions. The legacy day-count and base attributes
only apply to fixed bases. `Rate.from_discount_factor`, `Rate.from_wealth_factor`
and `rate.convert_to` accept a keyword `context` for schedule-based fractions.

The presets in `rates.conventions` are also exported by `rates`. `CLP_DEPOSIT`
is linear Act/30. `UF_DEPOSIT`, `USD_DEPOSIT`, `ICP_CONVENTION` and `SOFR_CONVENTION` are linear
Act/360. `CL_BOND_YIELD` is annual Act/365. `US_BOND_YIELD` and `USD_CORPORATE`
are semiannual Act/Act ICMA and 30/360 Bond Basis respectively. `CONTINUOUS`
uses Act/365. These are rate conventions, independent of settlement and payment rules.

The presets formerly imported as `ICP` and `SOFR` are now `ICP_CONVENTION`
and `SOFR_CONVENTION`. Index names in the market remain unchanged.

### Migrating mutable rates

`Rate` and `RateConvention` are immutable. Replace `r.rate = y` with
`r = r.with_rate(y)`, or use `r = r.bump_bps(1)` for one quoted basis point.
Replace `r.convert_rate_convention(rc, start, end)` with
`r = r.convert_to(rc, start, end)`. This preserves the wealth factor.
To reinterpret the same number in a different convention use `Rate(rc, r.rate)`.
The deprecated constructor keyword and read-only attribute `rate_value` still work.

## Curves

`Curve` (`Curve.py`) is the base of everything a `Market` stores. Every curve can
discount: `get_df(s)`, `get_df_fwd`, `get_wealth_factor`, `get_zero_rate`,
`get_forward_rate`, and projects: `get_accrual` (wealth factor - 1).
`parallel_bump_bps` returns a bumped copy that shifts every continuously compounded
zero rate. Bonds take any curve: `CLBond.get_present_value_zc`, `get_z_spread`,
`get_irr_with_zcc` and `get_duration_from_curve`.

A curve has no role of its own. The `Market` key it is stored under gives it one:
under an `Index` it projects that index (and discounts the index's currency when the
index is the risk-free one), under a `Currency` it discounts that currency under the
market's risk-free index.

There are two curves: `PillarCurve`, defined at dates, and `ModelCurve`, backed by a
term-structure model.

### `PillarCurve`

`PillarCurve` (`PillarCurve.py`) is the curve defined at dates:
`PillarCurve(curve_date, knot_dates, forward_rates, interpolation_method, spot_rate=None)`.
Its parameters are one forward rate per segment between knots, and discount factors
are only a result of them.

The curve takes its own read-only copy of `forward_rates`. To change a scenario,
edit a copy and construct a new curve. This also refreshes the daily discount grid.

```python
rates = curve.forward_rates.copy()
rates[0] += 0.0001
scenario = curve.with_forward_rates(rates)
```

- `df(d) = df(first knot) · exp(−∫ f)`, with Act/365 continuous forwards from the
  first knot. When the first knot is after the curve date (the next business day for
  an overnight index, the spot lag of a term index), `spot_rate` discounts up to it
  in its own convention; without one, the first forward is extended back.
- `PillarCurve.from_dfs(curve_date, dates, dfs, method)` and
  `PillarCurve.from_zero_rates(curve_date, dates, rates, method)` build one from
  pillars; each zero `Rate` is read in its own convention.
- The last forward is extended flat past the last knot.
- Every pillar curve needs at least 2 segments (3 knots).
- `InterpolationMethod` only chooses the function integrated between knots, and every
  pillar curve accepts every method. `PiecewiseConstant` is log-linear in the dfs.
- `PiecewiseLinear` forwards zig-zag: each knot forward is `2 * segment average -
  previous knot forward`, so a change in one segment reaches every later knot without
  decaying. Hagan & West (2006), "Interpolation Methods for Curve Construction",
  p. 97, reject the method for this reason. The first curve created with it in a
  process issues a `UserWarning`.
- `ConvexMonotone` keeps forwards continuous without that zig-zag: a knot moves only
  the segments next to it. It is the monotone convex method of Patrick S. Hagan and
  Graeme West, with Simon Ibbotson's QuantLib enhancements at quadraticity 0.3 and
  monotonicity 0.7. Forwards can go negative between knots, because QuantLib's
  `forcePositive` floor is not included.

### `ModelCurve`

`ModelCurve(curve_date, model, horizon, spread=0.0, model_date=None)` (`ModelCurve.py`)
takes its dfs
from a `TermStructureModel`: any object with `get_df(t)` at Act/365 year fractions,
such as `models.NelsonSiegel` or `models.NelsonSiegelSvensson`. It is a `Protocol`,
so a model qualifies without inheriting from `rates`.

```python
from fintoolsom.models import NelsonSiegelSvensson
from fintoolsom.rates import ModelCurve

nss = NelsonSiegelSvensson()
errors = nss.calibrate_from_bonds(t, bonds_and_irrs)  # per bond: term and error_bps
curve = ModelCurve(t, nss, horizon=last_maturity)     # usable in a Market or by CLBond
bond.get_duration_from_curve(t, curve)                # a bond's term in errors
```

- The curve copies the model, so recalibrating `nss` later does not move `curve`.
- `horizon` is its `last_date`, e.g. the last maturity fitted. Past it the model keeps
  evaluating its own formula.
- `parallel_bump_bps` adds to `spread`, a continuous Act/365 shift of every zero rate.
  `get_aged_curve(d)` keeps the model and its t = 0 (`model_date`) and divides by the
  df at `d`, so it is exact.

## Example

```python
from datetime import date

from fintoolsom.dates import ActualDayCountConvention
from fintoolsom.market import Currency, Market, OvernightInterestPriceIndex
from fintoolsom.rates import InterpolationMethod, LinearInterestConvention, PillarCurve, Rate, RateConvention

t, one_year, ten_years = date(2024, 7, 8), date(2025, 7, 8), date(2034, 7, 8)
r = Rate(RateConvention(LinearInterestConvention, ActualDayCountConvention, 360), 0.05)
r.get_wealth_factor(t, one_year)  # 1 + 0.05 * 365 / 360

pc = InterpolationMethod.PiecewiseConstant
icp_curve = PillarCurve(t, [t, one_year, ten_years], [0.05, 0.045], pc)
usd_curve = PillarCurve.from_dfs(t, [one_year, ten_years], [0.961, 0.69], pc)
icp_curve.get_forward_rate(date(2025, 1, 8), one_year)  # Rate, compounded Act/365 by default
icp_curve.get_accrual(date(2025, 1, 8), one_year)       # wealth factor - 1
usd_curve.parallel_bump_bps(1).get_df(date(2030, 1, 8))

icp = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
market = Market(t, risk_free_index=icp, curves={icp: icp_curve, Currency.USD: usd_curve})
```
