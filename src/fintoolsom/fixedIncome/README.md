# fintoolsom.fixedIncome

Chilean and international bonds, deposits and a generic IRR solver.

## Contents

| Name | What it is |
|---|---|
| `Bond` | Shared cash flows, IRR, curve valuation, z-spread, duration, DV01 and convexity. |
| `InternationalBond` | Clean price, dirty price, yield, PV and settlement amount. |
| `BondYieldConvention` | Yield convention, nominal coupon frequency and optional reference dates. |
| `BondValuation` | Immutable result of `InternationalBond.valuate`. |
| `BondRisk` | Immutable DV01 breakdown returned by `InternationalBond.get_risk`. |
| `CLBond` | Chilean bond defined by its coupon table. Valued on base 100, then scaled to `notional`. |
| `Coupons`, `Coupon` | Coupon table: amortization, interest, residual, dates and the accrual `RateConvention`. |
| `Deposit` | Chilean time deposit (single payment): value, DV01 and duration at a given rate. |
| `get_irr` | IRR (YTM) of dated cash flows by Newton-Raphson, compounded Act/`base`. |

`Deposit.get_value` and `get_dv01` accept a decimal quote or a `Rate`.
The defaults are linear Act/30 for CLP and Act/360 for UF (CLF) and USD.
DV01 is the derivative per bp of the quoted rate, monthly for a CLP deposit.
Duration remains in years. `Coupon` accepts a keyword `context` for schedule-based accruals.

## Coupon access

Both `Coupons` and floating schedules support indexing, slicing, iteration and
`len`. For example, `bond.coupons[0]` gives the first contractual coupon.
The existing `bond.coupons.coupons` list is still available.

- `bond.spreads`, `bond.indexes` and `bond.fixed_rates` are tuples aligned
  with the coupons. Inapplicable entries are `None`. A fixed cash amount
  implies an accrual rate for its own period.
- `bond.spread` (also `bond.coupons.spread`), `bond.index` and
  `bond.fixed_rate` return the uniform value, including `None` when the
  field never applies. Mixed values raise `ValueError`. A stepped spread
  can still have a single index.
- `note.with_spread(rate)` replaces every floating spread on a new
  `InternationalBond`. `note.bump_spread_bps(10)` adds 10 bp to each
  spread while retaining the steps. Both preserve fixed coupons and
  discard any old projection. These methods change contractual cash flows.
  The discount margin is a separate valuation input.

## FX-hedged yield

`bond.get_swapped_yield(market, irr, target_currency, yield_convention=None,
method=SwappedYieldMethod.PAR_COUPON_SWAP)` returns a `Rate` for fixed-rate
bonds (`CLBond` or fixed-rate `InternationalBond`) converted into a different
currency as of `market.t`. Three methodologies are available via
`SwappedYieldMethod`:

- `PAR_COUPON_SWAP` (default): shifts every coupon rate equally so the bond
  trades at clean price 100 at `irr`, then solves for the target leg's fixed
  rate on a fixed-fixed cross-currency swap at `MTM = 0`.
- `PAR_ASSET_SWAP`: enters a fixed-fixed cross-currency swap with the bond's
  actual cash flows on the source leg and solves for the target leg's fixed
  rate so the swap MTM equals `(par - pv_mkt) * fx_cash`.
- `FX_FORWARD`: no swap; converts the dirty purchase PV at cash FX and each
  remaining payment at its delivery FX forward, then solves for the flat IRR.
  UF conversions use CLP as the settlement currency.

By default the returned rate keeps the input yield convention. Contractual
payments on `market.t` are excluded. A `CLBond` quoted on an ICMA basis uses
nominal dates rolled back from maturity with the compounding frequency
(semiannual for `US_BOND_YIELD`).

After running `market_checks/main.py`, the following example prices a five-year
USD bullet with a 5% annual coupon paid semiannually.

```python
from dateutil.relativedelta import relativedelta

from fintoolsom.fixedIncome import (
    Coupon,
    Coupons,
    InternationalBond,
    SwappedYieldMethod,
)
from fintoolsom.market import Currency
from fintoolsom.rates import Rate, USD_CORPORATE, US_BOND_YIELD, CL_BOND_YIELD

dates = [t + relativedelta(months=6 * i) for i in range(11)]
table = Coupons([
    Coupon(100 if end == dates[-1] else 0, 2.5, 100, start, end, USD_CORPORATE)
    for start, end in zip(dates, dates[1:])
])
bond = InternationalBond(table, "usd", 1_000_000)
irr = Rate(US_BOND_YIELD, 0.05)
clp = bond.get_swapped_yield(market, irr, Currency.CLP, method=SwappedYieldMethod.FX_FORWARD)
annual = bond.get_swapped_yield(
    market, irr, Currency.CLP, CL_BOND_YIELD, SwappedYieldMethod.FX_FORWARD
)
```

The 2026-06-29 data give 5.93944% on the original semiannual basis
and 6.02390% on annual Act/365. For a rough comparison the five-year
basis swap receives ICP and pays SOFR plus 9.5 bp. The CLP par swap rate
less SOFR and that basis gives a pickup of about 89.38 bp. The actual
cash-flow calculation gives 93.94 bp on the original basis.

## InternationalBond

### Fixed cash amounts

```python
from datetime import date

from fintoolsom.fixedIncome import Coupon, Coupons, InternationalBond
from fintoolsom.rates import Rate, US_BOND_YIELD, USD_DEPOSIT

start, mid, end = date(2024, 1, 1), date(2024, 7, 1), date(2025, 1, 1)
coupons = Coupons([
    Coupon(0, 3, 100, start, mid, USD_DEPOSIT),
    Coupon(100, 3, 100, mid, end, USD_DEPOSIT),
])
bond = InternationalBond(coupons, "usd", 1_000_000, yield_convention=US_BOND_YIELD)
t = date(2024, 4, 1)
v = bond.valuate(t, clean_price=100)
assert v.accrued_interest == 1.5
assert v.dirty_price == 101.5
assert v.amount == 1_015_000
w = bond.valuate(t, amount=v.amount)
quoted = bond.valuate(t, irr=Rate(US_BOND_YIELD, 0.05))
```

Pass exactly one of `clean_price`, `dirty_price`, `irr`, `present_value` or
`amount`. The input `irr` is a decimal `Rate` in the bond's yield convention.
All five fields and accrued interest are available on the result. The date is
settlement, from issue inclusive to maturity exclusive. A payment on settlement
has already been made. Prices and amounts are unrounded.

- Clean and dirty prices and accrued interest are per 100 outstanding.
  Dirty price equals clean price plus the accrued portion of the current
  contractual coupon, measured with its accrual day count.
- Present value is per 100 of **original** principal, so after an amortization
  the dirty price is PV divided by the fraction of principal outstanding.
  The cash amount is `present_value * notional / 100 * fx`. FX defaults to 1.
- Pass `compute_irr=False` to `valuate` or `valuate_from_market` to skip
  the yield solver when converting between prices, PV and settlement amount
  (`irr` is returned as `None`).
- `get_present_value_zc` discounts to settlement for international bonds.
  For `CLBond` it retains the original curve date as the discount origin.

The default yield is nominal semiannual Act/Act ICMA. For a different market,
pass e.g. `USD_CORPORATE` for semiannual 30/360 Bond Basis. The coupon's
accrual convention is independent. For a plain `RateConvention`, the nominal
schedule uses the compounding frequency (twice yearly for continuous or
linear rates). `BondYieldConvention(rate_convention, frequency=2,
reference_dates=...)` sets it independently. Without explicit dates the
schedule rolls backward by whole months from maturity. Supply the complete
nominal boundaries for other roll rules or irregular final periods, including
any nominal boundaries outside the actual coupon period. Coupon periods must
be contiguous. This is a periodic yield model with proportional accrual.
Special auction formulas, ex-coupon windows and separate payment lags are
outside this model.

## Floating and mixed bonds

This example uses the SOFR index, market and date built by `market_checks/main.py`.
The contractual coupon pays compounded SOFR plus 150 bp each quarter.
`SOFR_CONVENTION` is the linear Act/360 convention of the spread. The index
`sofr` selects the history and projection curve.

```python
from fintoolsom.cashflows import OvernightLeg
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.fixedIncome import InternationalBond, BondYieldConvention
from fintoolsom.rates import Rate, SOFR_CONVENTION, US_BOND_YIELD

adj = ModifiedFollowingConvention("US")
leg = OvernightLeg.from_term(
    100, t, Term(2, TermUnit.Y, adj), "QUARTERLY", adj,
    index=sofr, spread=Rate(SOFR_CONVENTION, 0.015),
)
note = InternationalBond(
    leg, "usd", 1_000_000,
    yield_convention=BondYieldConvention(US_BOND_YIELD, frequency=4),
)
v = note.valuate(t, market=market, discount_margin_bps=175)
back = note.valuate(t, market=market, clean_price=v.clean_price)
assert abs(back.discount_margin_bps - 175) < 1e-7
fair = note.valuate_from_market(t, market)
```

Use `TermRateLeg` for an index fixed once per period. For mixed or amortizing
bonds pass a contiguous list of `FixedCoupon`, `TermRateCoupon` and
`OvernightCoupon` from `fintoolsom.cashflows`. Set `index` and `spread` on
each floating coupon. Residuals must decrease by the principal paid and
the final payment must repay the balance. Payment dates can lag accrual ends.
Earned unpaid interest is included in accrued interest until payment.

The market date determines which observations are known. The settlement
date determines which payments remain. Overnight interest compounds
realised fixings with the forward accrual. The contractual spread accrues
separately. Term coupons use their fixing once set, otherwise the index
forward over its fixing window. The overnight implementation follows the
swap engine's observation dates without lookback or lockout.

- Provide one of the five standard quotes or `discount_margin_bps` with
  `market=...`. The returned IRR holds projected flows fixed.
- The discount curve defaults to the market funding curve for the currency.
  Supply `discount_curve=...` to override it. `valuate_from_market` uses zero
  margin. The discount margin is an annual additive spread on each simple
  forward. Each growth factor is `DF(start) / DF(end) + margin_bps * 1e-4 * tau`,
  starting at settlement. Set `discount_margin_basis` to change the default
  `Actual360()`. The z-spread remains a continuous zero-rate shift.
- `note.project(t, market)` resolves the outstanding payments once, for use
  with the existing price, yield, curve and duration methods at that settlement.
  Reproject the original bond when the market changes.
- `get_dv01(t, market=market)` bumps both curves jointly, while
  `get_dv01(t, v.irr, market=market)` uses the analytical yield derivative at
  a fixed projection. `get_risk(t, market, ...)` returns a `BondRisk` with
  `dv01`, `projection_dv01`, `discount_dv01` and `spread_dv01` in one pass,
  holding any supplied discount margin fixed except for `spread_dv01`. Each
  uses half the difference between +1 and -1 bp in bond currency on the
  original notional.

## CLBond

- `get_accrued_interest`, `get_par_value` and `calculate_tera` (the TERA, used for
  the par value).
- `get_present_value(date, irr)` and `get_price(date, irr)` give the PV and the
  Chilean price (percent of par value, rounded as the market rounds it).
- `get_irr_from_present_value(date, pv, rate_convention)` inverts the price.
- `get_amount_value` and `get_irr_from_amount` work on the traded amount.
- `get_duration_from_rate(date, irr)` (Macaulay, flows discounted at the IRR) and
  `get_dv01(date, irr)` are risk measures at an IRR.
- `get_duration_from_curve(date, curve)` is the duration on any `rates.Curve`:
  Σ t·flow·df / Σ flow·df (Fisher-Weil). On a flat continuous curve it equals
  `get_duration_from_rate` at that rate; `date` need not be the curve date. Both
  durations are in Act/365 years by default (`day_count_convention`,
  `time_fraction_base`), and a matured bond raises `ZeroDivisionError`.
- `get_present_value_zc`, `get_z_spread` and `get_irr_with_zcc` value the bond on
  any `rates.Curve`, e.g. a `PillarCurve` or `market.get_discount_curve(ccy)`. The
  z-spread is a parallel shift of the curve's continuously compounded Act/365 zero
  rates (`Curve.parallel_bump_bps`).

## Example

```python
from datetime import date

from fintoolsom.fixedIncome import get_irr

flows = [5.0, 5.0, 105.0]
dates = [date(2025, 1, 2), date(2026, 1, 2), date(2027, 1, 2)]
get_irr(flows, dates, valuation_date=date(2024, 1, 2), pv=100.0)  # about 0.05
```

## Notes

- **Strings, not `Currency`.** Currencies are plain strings here (stored
  lowercased), not `fintoolsom.market.Currency` objects.
- **Calibration input.** `models.NelsonSiegel` and `models.NelsonSiegelSvensson`
  `calibrate_from_bonds` take a list of `(Bond, Rate)` pairs, and return per bond
  its `get_duration_from_curve` on the fitted curve and its IRR error in bp.
