---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Curves, swaps and FX

Build a small synthetic CLP/USD market. Nine quotes determine three curves. Then use the same market to price trades and check their risk.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/market.ipynb">Download notebook ↓</a>

## 10 · Build ICP and SOFR curves

Give each index its own history. The ICP input is a published level, while the SOFR input is a rate. The fixed legs below quote simple annual Act/360.

```{code-cell} python
from datetime import date
from math import isclose

from fintoolsom.curve_builder import build_curves
from fintoolsom.dates import ModifiedFollowingConvention
from fintoolsom.derivatives import Calculator
from fintoolsom.market import (
    Currency, CurrencyPair, FixedLegSpec, FloatingLegSpec, ForwardPointsQuote,
    FX_Rate, IRSQuote, Market, OvernightInterestPriceHistory,
    OvernightInterestPriceIndex, OvernightRateHistory, OvernightRateIndex,
    PaymentFrequency, QuotedSide, Term, TermUnit,
)
from fintoolsom.rates import ICP_CONVENTION, SOFR_CONVENTION, Rate

t = date(2026, 11, 6)
clp, usd = Currency.CLP, Currency.USD
icp = OvernightInterestPriceIndex("ICP", currency=clp)
sofr = OvernightRateIndex("SOFR", currency=usd)
pair = CurrencyPair(usd, clp)
cl, us = ModifiedFollowingConvention("CL"), ModifiedFollowingConvention("US")
m = Market(t, risk_free_index=icp)
m.add_index(OvernightInterestPriceHistory(icp, {date(2026, 11, 5): 100, t: 100.0125}))
m.add_index(OvernightRateHistory(sofr, {t: Rate(SOFR_CONVENTION, 0.0365)}))
m.add_fx_rate(t, FX_Rate(pair, 945))

def ois(years, level, ccy, adj, index, frequency, csa):
    spec = (ccy, frequency, adj)
    rc = ICP_CONVENTION if index == icp else SOFR_CONVENTION
    return IRSQuote(
        QuotedSide.RECEIVE, Term(years, TermUnit.Y, adj), adj,
        quote_date=t, collateral_index=csa,
        fixed_leg=FixedLegSpec(*spec, Rate(rc, level)),
        floating_leg=FloatingLegSpec(*spec, index, Rate(rc, 0)),
    )

semi, annual = PaymentFrequency.SEMIANNUAL, PaymentFrequency.ANNUAL
local = [ois(y, r, clp, cl, icp, semi, None)
         for y, r in [(1, 0.046), (2, 0.047), (3, 0.048)]]
foreign = [ois(y, r, usd, us, sofr, annual, sofr)
           for y, r in [(1, 0.036), (2, 0.035), (3, 0.0355)]]
assert len(local + foreign) == 6
print("OIS quotes", len(local), "CLP and", len(foreign), "USD")
```

The six swaps define two index curves. Add FX quotes before calling the builder so the USD discount curve is available for cross-currency trades.

## 11 · Infer USD discounting under ICP

Supply forward **points** in CLP per USD. Check the three curve keys and the distinction between overnight projection and currency funding.

```{code-cell} python
fx_quotes = [
    ForwardPointsQuote(currency_pair=pair, value=pts, is_buy=True,
                       term=Term(months, TermUnit.M, cl), quote_date=t)
    for months, pts in [(3, 2.0), (6, 3.5), (12, 6.0)]
]
build_curves(local + foreign + fx_quotes, m)
assert set(m.curves) == {icp, sofr, usd}
pay = date(2027, 5, 6)
funding = m.get_discount_curve(usd)
projection = m.get_index_curve(sofr)
assert funding is not projection
assert isclose(m.get_df(usd, pay, collateral=sofr), projection.get_df(pay))
print(f"USD under ICP  {funding.get_df(pay):.8f}")
print(f"USD under SOFR {projection.get_df(pay):.8f}")
```

Changing collateral changes the discount factors. The index used to project a SOFR coupon stays SOFR.

## 12 · Reprice a swap and shock the curve

Pick the two-year receive-fixed CLP swap. Assess its fixed leg under a one-basis-point shift and keep the original market intact.

```{code-cell} python
from dataclasses import replace
from fintoolsom.derivatives.swaps import LegSide

trade = local[1].get_instrument()
assert abs(Calculator.valuate(trade, m, clp)) < 0.01
shifted = replace(m, curves={**m.curves, icp: m.curves[icp].parallel_bump_bps(1)})
def fixed_pv(market):
    return Calculator.get_leg_pv(trade, LegSide.RECEIVE, market, clp)

bump = fixed_pv(shifted) - fixed_pv(m)
dv01 = Calculator.get_leg_dv01(trade, LegSide.RECEIVE, m, clp)
assert dv01 < 0 and isclose(dv01, bump, rel_tol=0.001)
print(f"Fixed leg DV01   {dv01:,.3f} CLP")
print(f"Repriced change  {bump:,.3f} CLP")
```

This is the fixed leg in isolation. Reprice both legs for the net exposure because a curve can also change projected floating payments.

## 13 · Set a fair FX strike and price an NDF

For a buy-USD trade, set the strike to the projected fixing. Compare that with buying at one peso below the fair rate and settling a day after fixing.

```{code-cell} python
from fintoolsom.derivatives import Forward, NDF

fair = m.get_future_fx_rate(pay, pair).value
at_market = Forward(100_000, fair, pay, True, pair)
assert abs(Calculator.valuate(at_market, m, clp)) < 1e-6
cash_date = date(2027, 5, 7)
ndf = NDF(100_000, fair - 1, cash_date, True, pair, fixing_date=pay)
value = Calculator.valuate(ndf, m, clp)
assert isclose(value, 100_000 * m.get_df(clp, cash_date))
print(f"Forward {fair:.4f} CLP per USD   NDF PV {value:,.2f} CLP")
```

The fixing determines the amount. The payment date determines its discount factor.

## 14 · Verify FX option parity

Use a flat 12% volatility input for one strike. The low-level pricer accepts immediate delivery FX and the quote-currency curve first.

```{code-cell} python
from fintoolsom.derivatives import Call, Put

cash = m.get_cash_fx_rate(pair).value
strike = 950
domestic = m.get_discount_curve(clp)
args = (t, cash, 0.12, domestic, funding)
call = Call(100_000, strike, pay, pair)
put = Put(100_000, strike, pay, pair)
c = Calculator.get_option_mtm(call, *args)
p = Calculator.get_option_mtm(put, *args)
parity = 100_000 * (cash * funding.get_df(pay) - strike * domestic.get_df(pay))
assert isclose(c - p, parity, abs_tol=1e-6)
print(f"Call {c:,.2f}   Put {p:,.2f}   Difference {c-p:,.2f} CLP")
```

The option difference matches the cash value of the corresponding forward position. The spot quote for the pair has a settlement lag, so using it directly would change this check.
