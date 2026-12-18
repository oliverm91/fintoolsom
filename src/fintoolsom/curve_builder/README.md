# fintoolsom.curve_builder

Bootstraps the curves of a `Market` from instrument quotes, so that every quote
that pins a pillar reprices to zero MTM.

```python
from fintoolsom.curve_builder import build_curves
from fintoolsom.market import Currency
from fintoolsom.rates import InterpolationMethod

build_curves(quotes, market)  # fills market.curves in place
build_curves(quotes, market, interp_method=InterpolationMethod.HermiteCubicSpline)
build_curves(
    quotes,
    market,
    interp_method=InterpolationMethod.PiecewiseConstant,
    report_currency=Currency.CLP,  # the defaults
    reprice_tol=1e-2,
    sweep_tol=1e-4,
    group_tol=1.0,
)
```

## Options

| Keyword | Default | Meaning |
|---|---|---|
| `interp_method` | `PiecewiseConstant` | Interpolation of the curves the build creates |
| `report_currency` | `CLP` | Currency of repricing tolerances and redundant quote MTMs. The market needs the FX to it. |
| `reprice_tol` | `1e-2` | Largest \|MTM\|, in `report_currency`, a fitted quote may have after the whole build; above it, `RepricingError`. Absolute, so it depends on the notionals and the currency |
| `sweep_tol` | `1e-4` | Largest \|MTM\| a date-by-date sweep may leave before its group is solved again jointly. Keep it below `reprice_tol` |
| `group_tol` | `1` | Largest sum of \|MTM\|, in `report_currency`, of the fitted quotes of one solve group after the whole build; above it, `RepricingError`. Quotes that owned no pillar are not counted |

## What it builds

- **Index curves.** Every index a quote reads (collateral, floating legs) gets a
  `PillarCurve` under the index in `market.curves`, such as `icp` or `sofr`.
- **Discount curves.** Every currency other than the risk-free index's gets a
  `PillarCurve` under the currency, such as `Currency.USD` (USD under ICP).
- **Interpolation.** New curves, discount and index alike, use `interp_method`:
  `PiecewiseConstant` forwards by default, or any other pillar-curve method. A
  curve already in the market keeps its own method when the build extends it past
  its last date.
- **Minimum quotes.** A curve needs at least 2 pillars. A solve that would leave a
  curve with one segment raises `InsufficientQuotesError`.

## What the market needs

- `market.t` equal to the quotes' `quote_date`. A mismatch raises `ValueError`.
- `market.risk_free_index`: the numeraire every discount curve is built under.
- FX spot for every pair a quote converts, and index histories for:
  - fixings that started coupons read;
  - the short end of overnight curves: today's fixing, or the last level ratio for
    ICP.

Forward points and cross-currency notionals use the quoted spot. Projected FX
is anchored on the spot value date. Present values use cash FX, so conversion
requires both funding curves for pairs with a nonzero lag. A single-currency
group can solve at par before those curves exist. The solver uses its own
currency and scales the sweep tolerance by quoted spot. Final checks use cash
FX when the curves are available. For an isolated foreign curve, the final
check also uses the local currency and spot-scaled tolerances. To report
redundant quotes in that case, set `report_currency` to the local currency.

## Example: feeding quotes to the builder

A quote is a dataclass holding one instrument's conventions and its market level.
Fill the market with fixings and spot, list the quotes in any order, and call
`build_curves`. The builder works out which pillar each quote pins, so you don't
assign them. Besides the two types below there are `IRBasisQuote`,
`CrossCurrencyFixedFloatQuote`, `CrossCurrencyFloatFloatQuote` and
`ForwardPriceQuote`. An FX forward quote starts its term from the pair's spot
date (`CurrencyPair.spot_lag`: T+1 for USD/CLP) unless it is given `spot_lag`.

```python
from datetime import date

from fintoolsom.curve_builder import build_curves
from fintoolsom.dates import ActualDayCountConvention, ModifiedFollowingConvention
from fintoolsom.dates.time_fractions import TF_Actual360
from fintoolsom.market import (
    Currency, CurrencyPair, FixedLegSpec, FloatingLegSpec, ForwardPointsQuote, FX_Rate, IRSQuote, Market,
    OvernightInterestPriceHistory, OvernightInterestPriceIndex, OvernightRateHistory, OvernightRateIndex,
    PaymentFrequency, QuotedSide, Term, TermUnit,
)
from fintoolsom.rates import InterpolationMethod, LinearInterestConvention, Rate, RateConvention

t = date(2026, 11, 6)
icp = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
sofr = OvernightRateIndex("SOFR", currency=Currency.USD)
usdclp = CurrencyPair(Currency.USD, Currency.CLP)
convention = RateConvention(LinearInterestConvention, ActualDayCountConvention, 360)
cl, us = ModifiedFollowingConvention("CL"), ModifiedFollowingConvention("US")

market = Market(t, risk_free_index=icp)
market.add_index(OvernightInterestPriceHistory(icp, {date(2026, 11, 5): 100.0, t: 100.0125}))
market.add_index(OvernightRateHistory(sofr, {t: Rate(convention, 0.0365)}))
market.add_fx_rate(t, FX_Rate(usdclp, 945.0))

def ois(years, level, currency, adj, index, frequency, collateral):
    specs = (currency, frequency, adj, TF_Actual360())
    return IRSQuote(
        QuotedSide.RECEIVE, Term(years, TermUnit.Y, adj), adj, quote_date=t, collateral_index=collateral,
        fixed_leg=FixedLegSpec(*specs, Rate(convention, level)),
        floating_leg=FloatingLegSpec(*specs, index, Rate(convention, 0.0)),
    )

quotes = [ois(y, r, Currency.CLP, cl, icp, PaymentFrequency.SEMIANNUAL, None) for y, r in [(1, 0.046), (2, 0.047), (3, 0.048)]]
quotes += [ois(y, r, Currency.USD, us, sofr, PaymentFrequency.ANNUAL, sofr) for y, r in [(1, 0.036), (2, 0.035), (3, 0.0355)]]
quotes += [
    ForwardPointsQuote(currency_pair=usdclp, value=points, is_buy=True, term=Term(months, TermUnit.M, cl), quote_date=t)
    for months, points in [(3, 2.0), (6, 3.5), (12, 6.0)]
]

build_curves(
    quotes, market,
    interp_method=InterpolationMethod.PiecewiseConstant,
)
list(market.curves)  # [icp, sofr, Currency.USD]
```

## How it works

The build is split in private modules, driven by `builder._CurveBuilder`.

1. **Grouping.** Quotes that read the same set of curves form a group.
2. **Pillars.** Each quote pins at most one pillar, its maturity, on the first of
   its candidate curves where that date is still open. A quote with no open pillar
   is left out and reported in a `RedundantQuoteWarning`.
3. **Order.** A group solves once no other group still owns a pillar on a curve it
   reads. Groups waiting on each other are merged into one joint solve.
4. **Solving.** The unknowns are log discount factors on discount curves and segment
   forwards on index curves. With local interpolation a group is bootstrapped date
   by date, each date's block by Newton steps (falling back to `hybr`), and solved
   again jointly if the sweep leaves a residual above `sweep_tol`. A spline curve is
   solved jointly with `scipy.optimize.root` given the analytic Jacobian, and with a
   `CubicSpline` every pillar is re-solved jointly at the end. The residuals are
   valued through a `ValuationBatch` compiled once per instrument list.

## Errors and warnings

| Name | When |
|---|---|
| `InsufficientQuotesError` | A group has more free pillars than quotes, reads a curve nobody builds, or a term index has no rate history |
| `RepricingError` | A pinning quote no longer reprices after the whole build (`reprice_tol`), or the pinning quotes of a group add up past `group_tol` |
| `RedundantQuoteWarning` | Quotes owned no pillar. `.ditched` holds `(quote, mtm, mtm_pct, mtm_bp)` |

## Notes

- **Quote order.** The order of the quotes changes neither ownership nor the
  resulting curves. Tests check this to `1e-9`.
- **Pillar dates.** Pillar dates are quote maturities, not a fixed grid. Two
  quotes of one group with the same maturity and no other open candidate both keep
  that pillar: the system is over-determined and the build fails. Drop one of them.
- **Bumping.** Bump a built curve with `market.set_curve(key, curve.parallel_bump_bps(1))`.
  Rebuilding from bumped quotes is the alternative for a quote-level risk view.
- **Not built.** No synthetic numeraire curves (such as `CLP_SOFR`) and no
  discounting on term indexes.

## Building from bonds and deposits (`build_curve_from_instruments`)

Bootstraps a standalone `PillarCurve` from `(CLBond | Deposit, Rate)` pairs, with one
pillar per instrument maturity (at least 2 instruments, distinct maturities, in any
order):

```python
from fintoolsom.curve_builder import build_curve_from_instruments
from fintoolsom.rates import InterpolationMethod

curve = build_curve_from_instruments(
    curve_date,
    [(deposit_30d, rate_30d), (bond_2y, irr_2y), (bond_5y, irr_5y)],
    interp_method=InterpolationMethod.PiecewiseConstant,  # default
)
```

A `Deposit` is valued as a single flow of 100 at its payment date in its `Rate`
convention; a `CLBond` is valued at its base-100 PV. `PiecewiseConstant` is
bootstrapped sequentially (closed form per single-flow segment, Newton-Raphson per
multi-flow bond segment); non-piecewise-constant methods warm-start from the
piecewise-constant forwards and solve jointly with `scipy.optimize.root` (`hybr`).
Raises `InsufficientQuotesError` for fewer than 2 instruments, `ValueError` for
matured instruments or duplicate maturities, and `RepricingError` if any base-100 PV
residual exceeds `reprice_tol` (`1e-6` by default).
