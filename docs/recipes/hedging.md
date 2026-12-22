---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# A USD bond in CLP

You will receive dollars but report your return in pesos. Start with one USD 100,000 payment, then hedge the ten payments of a five-year bond. Finally replace the fixed coupon with SOFR plus a spread to see which risks remain.

Use the 29 June 2026 market snapshot. Run this notebook **inside a checkout of the repository** so it can read [the original inputs](https://github.com/oliverm91/fintoolsom/tree/main/market_checks).

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/hedging.ipynb">Download notebook ↓</a>

## Inspect the calibration inputs

The repository script loads 73 quotes, sets up the index and FX histories, then calls `build_curves`. Use the returned market as the common input throughout this notebook. The [synthetic market](market.md) walks through each construction step. Here we capture the full listing so we can focus on the calibration warning.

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
            if (p / "market_checks" / "quotes.json").exists())
with redirect_stdout(StringIO()), catch_warnings(record=True) as messages:
    simplefilter("always", RedundantQuoteWarning)
    data = run_path(str(root / "market_checks" / "main.py"))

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

### How much CLP can you lock in?

Suppose a customer pays you USD 100,000 in five years. Selling that amount forward fixes the pesos you receive at delivery. A spot conversion would ignore the difference between USD and CLP funding over those five years.

Set `months` to the term of the receivable. This example uses the exact calendar anniversary, with no holiday roll.

```{code-cell} python
from dateutil.relativedelta import relativedelta
from fintoolsom.rates import CONTINUOUS

months = 60
delivery = m.t + relativedelta(months=months)
fx = m.get_future_fx_rate(delivery, pair)
pesos = 100_000 * fx.value

usd_df = m.get_discount_curve(usd).get_df(delivery)
clp_df = m.get_discount_curve(clp).get_df(delivery)
cash_fx = m.get_cash_fx_rate(pair).value
assert isclose(fx.value, cash_fx * usd_df / clp_df)
print(f"Delivery {delivery}    Forward {fx.value:.4f} CLP/USD")
print(f"Locked proceeds    CLP {pesos:,.0f}")
```

At five years the forward is about 943.31 CLP/USD. Multiplying the unrounded rate by the dollars gives **CLP 94,331,138** at delivery. The forward fixes the exchange rate for delivery. The actual spot rate in five years can differ.

### Read the three zero rates

The forward uses the CLP and USD discount factors under ICP. The third curve projects SOFR coupons. Compare all three in the same continuous Act/365 convention to isolate the funding basis.

```{code-cell} python
curves = {
    "ICP": m.get_discount_curve(clp),
    "SOFR": m.get_index_curve(sofr),
    "USD under ICP": m.get_discount_curve(usd),
}
for label, curve in curves.items():
    zero = curve.get_zero_rate(delivery, CONTINUOUS)
    assert isclose(zero.get_discount_factor(t, delivery), curve.get_df(delivery))
    print(f"{label:14} {zero.rate:.3%}")
```

The CLP zero rate exceeds USD funding at five years. The CLP discount factor is therefore smaller, making the forward higher than cash FX. Use the funding curve for a USD payment under ICP even when the coupon itself references SOFR.

## Reprice a cross-currency swap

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

## Hedge the payments of a five-year bullet

A single forward locks in one payment. To compare a USD bond with a CLP investment you need a forward for every interest payment and the final principal. Build ten semiannual payments of 2.5 per 100. Only the last returns principal. Start with a USD yield of 5%.

```{code-cell} python
from fintoolsom.fixedIncome import (
    Coupon,
    Coupons,
    InternationalBond,
    SwappedYieldMethod,
)
from fintoolsom.rates import CL_BOND_YIELD, US_BOND_YIELD, USD_CORPORATE, Rate

dates = [t + relativedelta(months=6*i) for i in range(11)]
table = Coupons([
    Coupon(100 if b == dates[-1] else 0, 2.5, 100, a, b, USD_CORPORATE)
    for a, b in zip(dates, dates[1:])
])
bond = InternationalBond(table, "usd", 1_000_000)
irr = Rate(US_BOND_YIELD, 0.05)
assert len(bond.coupons) == 10
print(f"Final payment per 100    {bond.coupons[-1].flow:.2f}")
```

`get_swapped_yield` translates a fixed-rate bond's yield into another currency on `market.t`. Its result is a `Rate`. Use `SwappedYieldMethod.FX_FORWARD` to convert the purchase at cash FX and each remaining payment at its delivery forward (the default `SwappedYieldMethod.PAR_COUPON_SWAP` instead prices a fixed-fixed cross-currency swap at MTM = 0 after shifting coupons to clean price 100). Keep the original semiannual convention to isolate the currency effect. Request an annual Act/365 quote separately for comparison with a Chilean bond.

```{code-cell} python
hedged = bond.get_swapped_yield(m, irr, clp, method=SwappedYieldMethod.FX_FORWARD)
annual = bond.get_swapped_yield(
    m, irr, clp, CL_BOND_YIELD, SwappedYieldMethod.FX_FORWARD
)
assert isclose(hedged.rate, 0.05939437549, abs_tol=1e-9)
assert isclose(annual.rate, 0.06023904333, abs_tol=1e-9)
print(f"USD {irr.rate:.5%}   CLP {hedged.rate:.5%}   CLP annual {annual.rate:.5%}")
print(f"Pickup {(hedged.rate-irr.rate)*10_000:.2f} bp")
```

The pickup is **93.94 bp**. The five-year par swap shortcut gives 495 − 396.12 − 9.5 = 89.38 bp because it ignores the timing of individual payments. The two CLP yields describe the same converted amounts.

## Recover the same z-spread in CLP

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

The equality depends on holding the forwards fixed and discounting on the curves used to construct them.

## Invert a floating-rate discount margin

Now the coupon resets quarterly. The issuer promises compounded SOFR plus 150 bp. You require 175 bp over the discount curve. Which spread goes where? Put the contractual spread on `OvernightLeg` as a decimal `Rate`. Supply the required discount margin separately in basis points to `valuate`. The market supplies fixings and projections.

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
assert note.index == sofr and note.coupons[0].spread == note.spread
print(f"Coupon index {note.index.name}   Spread {note.spread.rate:.2%}")
print(f"Clean {v.clean_price:.6f}   Recovered margin {back.discount_margin_bps:.3f} bp")
```

The clean price comes out below par at **99.472128**. Solving back from that price recovers a discount margin of 175 bp. The contractual spread remains 150 bp throughout. For a floating bond, a swapped yield is conditional on the projected coupons at the valuation date. Later resets can change those payments.

| Inspect | Uniform schedule | Per coupon |
|---|---|---|
| Contractual spread | `bond.spread` | `bond.spreads` |
| Reference index | `bond.index` | `bond.indexes` |
| Fixed coupon rate | `bond.fixed_rate` | `bond.fixed_rates` |

A uniform accessor raises `ValueError` if terms vary. Index directly with `bond.coupons[0]` for the first period. A fixed coupon has no floating spread. To reprice a contractual spread change, `InternationalBond.bump_spread_bps` creates a modified copy. For market risk, shock projection, discounting and margin separately.

## Separate the two curve risks

If SOFR rises, the projected payments increase. If discount rates rise, those payments are worth less today. Hold the 175 bp margin fixed and shock each curve separately to see the offset. For margin risk, leave both curves unchanged and compare with direct repricing.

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
