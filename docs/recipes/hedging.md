---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# A USD bond in CLP

Work through a five-year hedge with the 29 June 2026 quotes. Run this notebook **inside a checkout of the repository** so it can read [the original inputs](https://github.com/oliverm91/fintoolsom/tree/main/notebooks).

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/hedging.ipynb">Download notebook ↓</a>

## 15 · Inspect the calibration inputs

The repository script builds ICP, SOFR and USD funding curves. Capture its full listing and display the calibration warning separately.

```{code-cell} python
from contextlib import redirect_stdout
from io import StringIO
from math import isclose
from pathlib import Path
from runpy import run_path
from warnings import catch_warnings, simplefilter

from fintoolsom.curve_builder import RedundantQuoteWarning
from fintoolsom.market import Currency, CurrencyPair, CrossCurrencyFloatFloatQuote

root = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "notebooks" / "quotes.json").exists())
with redirect_stdout(StringIO()), catch_warnings(record=True) as messages:
    simplefilter("always", RedundantQuoteWarning)
    data = run_path(str(root / "notebooks" / "main.py"))

m, quotes, sofr = data["market"], data["quotes"], data["sofr"]
t = m.t
usd, clp = Currency.USD, Currency.CLP
pair = CurrencyPair(usd, clp)
assert len(quotes) == 73 and len(m.curves) == 3
for msg in messages:
    if issubclass(msg.category, RedundantQuoteWarning):
        print(str(msg.message).splitlines()[0])
print(t, " / ", len(quotes), "quotes")
```

Five short basis quotes own no pillar. The other instruments already determine those maturities. A residual on a redundant quote is useful diagnostic information.

## 16 · Reprice a cross-currency swap

Select the five-year basis swap and construct it using the market so the initial notionals match at spot.

```{code-cell} python
from fintoolsom.derivatives import Calculator

basis = next(q for q in quotes
             if isinstance(q, CrossCurrencyFloatFloatQuote) and str(q.term) == "5Y")
trade = basis.get_instrument(m)
mtm = Calculator.valuate(trade, m, clp)
assert abs(mtm) < 0.01
assert basis.pay_leg.index == sofr
assert isclose(basis.pay_leg.spread.rate, 0.00095)
print(f"Receive ICP   Pay SOFR + {basis.pay_leg.spread.rate*10_000:.1f} bp")
print(f"Repriced MTM   {mtm:.8f} CLP")
```

The basis is on the USD payment leg. A rough estimate for the USD-to-CLP yield increase is the CLP swap rate less the USD swap rate and the basis.

## 17 · Hedge the payments of a five-year bullet

Use ten semiannual interest payments of 2.5 per 100. Only the last payment returns principal. Keep the original yield convention for the first comparison.

```{code-cell} python
from dateutil.relativedelta import relativedelta
from fintoolsom.fixedIncome import Coupon, Coupons, InternationalBond
from fintoolsom.rates import CL_BOND_YIELD, US_BOND_YIELD, USD_CORPORATE, Rate

dates = [t + relativedelta(months=6*i) for i in range(11)]
table = Coupons([
    Coupon(100 if b == dates[-1] else 0, 2.5, 100, a, b, USD_CORPORATE)
    for a, b in zip(dates, dates[1:])
])
bond = InternationalBond(table, "usd", 1_000_000)
irr = Rate(US_BOND_YIELD, 0.05)
hedged = bond.get_swapped_yield(m, clp, irr)
annual = bond.get_swapped_yield(m, clp, irr, yield_convention=CL_BOND_YIELD)
assert isclose(hedged.rate, 0.05939437549, abs_tol=1e-9)
assert isclose(annual.rate, 0.06023904333, abs_tol=1e-9)
print(f"USD {irr.rate:.5%}   CLP {hedged.rate:.5%}   CLP annual {annual.rate:.5%}")
print(f"Pickup {(hedged.rate-irr.rate)*10_000:.2f} bp")
```

The 93.94 bp pickup differs from the 89.38 bp par-rate approximation. The full calculation discounts individual payments. The two CLP yields quote the same converted cash flows.

## 18 · Recover the same z-spread in CLP

Independently convert every payment, shift the CLP zero curve and solve for the spread. Compare with a second USD calculation on the SOFR curve.

```{code-cell} python
from scipy.optimize import brentq

funding = m.get_discount_curve(usd)
local = m.get_discount_curve(clp)
z_usd = bond.get_z_spread(t, irr, funding)
cash = m.get_cash_fx_rate(pair).value
cost = cash * bond.get_present_value(t, irr)
payments = [c.flow * m.get_future_fx_rate(c.end_date, pair).value
            for c in bond.coupons]

def error(bp):
    shifted = local.parallel_bump_bps(bp)
    return sum(f * shifted.get_df(d) for f, d in zip(payments, dates[1:])) - cost

z_clp = brentq(error, -500, 500)
z_sofr = bond.get_z_spread(t, irr, m.get_index_curve(sofr))
assert abs(z_usd - z_clp) < 1e-8
assert isclose(z_usd, 89.184652, abs_tol=1e-5)
print(f"USD funding {z_usd:.4f} bp   CLP {z_clp:.4f} bp")
print(f"USD on SOFR {z_sofr:.4f} bp")
```

The equality depends on holding the forwards fixed and discounting on the curves used to construct them. See the [derivation](../methodology.md#why-the-z-spread-survives-the-hedge).

## 19 · Invert a floating-rate discount margin

Construct a quarterly note paying compounded SOFR plus 150 bp. The contractual spread stays unchanged when pricing at a 175 bp discount margin.

```{code-cell} python
from fintoolsom.cashflows import OvernightLeg
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.fixedIncome import BondYieldConvention
from fintoolsom.rates import SOFR_CONVENTION

adj = ModifiedFollowingConvention("US")
leg = OvernightLeg.from_term(
    100, t, Term(2, TermUnit.Y, adj), "QUARTERLY", adj,
    index=sofr, spread=Rate(SOFR_CONVENTION, 0.015),
)
note = InternationalBond(leg, "usd", 1_000_000,
                         BondYieldConvention(US_BOND_YIELD, frequency=4))
v = note.valuate(t, market=m, discount_margin_bps=175)
back = note.valuate(t, market=m, clean_price=v.clean_price)
assert abs(back.discount_margin_bps - 175) < 1e-7
assert isclose(note.spread.rate, 0.015)
print(f"Clean {v.clean_price:.6f}   Recovered margin {back.discount_margin_bps:.3f} bp")
```

The contractual amount comes from the projected index and coupon spread. The discount margin changes the value assigned to those cash flows.

## 20 · Separate the two curve risks

Hold the 175 bp margin fixed when bumping curves. For margin risk, bump only the margin and compare with direct repricing.

```{code-cell} python
kwargs = {"discount_margin_bps": 175}
projection = note.get_projection_dv01(t, m, **kwargs)
discount = note.get_discount_dv01(t, m, **kwargs)
joint = note.get_dv01(t, market=m, **kwargs)
spread = note.get_spread_dv01(t, m, **kwargs)
def amount(bp):
    return note.valuate(t, market=m, discount_margin_bps=bp).amount

assert isclose(spread, (amount(176)-amount(174))/2, abs_tol=1e-6)
assert projection > 0 and discount < 0 and spread < 0
print(f"Projection {projection:+.2f}   Discount {discount:+.2f} USD")
print(f"Joint {joint:+.2f}   Margin {spread:+.2f} USD")
```

The projection and discount effects largely offset on this reset date. A small joint DV01 can coexist with substantial discount margin risk.
