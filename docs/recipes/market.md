---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Curves, swaps and FX

A CLP desk needs to value a USD payment collateralized in pesos. Which USD curve should it use? Build a synthetic market from six overnight swaps and three FX forwards, then use it to test a swap, an NDF and a currency option.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/market.ipynb">Download notebook ↓</a>

## Build ICP and SOFR curves

Set the valuation date and choose ICP as the default collateral index. Enter USD/CLP in pesos per dollar. A published ICP observation is an accumulated **level**, while a SOFR observation is an overnight **rate**. Histories supply realized observations for coupons already in progress.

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

assert m.t == t
print("Valuation date", m.t)
```

Each quote below receives a fixed simple Act/360 rate and pays the overnight index. A rate convention describes the quote. An index identifies the observations to project. Use semiannual payments for the CLP swaps and annual payments for the USD swaps, with explicit SOFR collateral for the latter.

```{code-cell} python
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

## Infer USD discounting under ICP

In this CLP/USD market, ICP is the market's risk-free index. The three keys in `market.curves` represent three economic roles.

| Key | What it determines | How to retrieve it |
|---|---|---|
| ICP index | ICP projection and CLP discounting under ICP | `get_index_curve(icp)` |
| SOFR index | SOFR projection and USD discounting under SOFR | `get_index_curve(sofr)` |
| USD currency | USD discounting under ICP | `get_discount_curve(usd)` |

For an explicit collateral index, request `get_df` or `get_dfs` with `collateral=`. The market adjusts the currency factor by the ratio of the collateral index factor to the funding factor in the collateral currency. Changing collateral can affect PV without changing the contract.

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
clp_factor = m.get_df(clp, pay)
clp_sofr = m.get_df(clp, pay, collateral=sofr)
assert isclose(clp_sofr, clp_factor * projection.get_df(pay) / funding.get_df(pay))
difference = 100_000 * (m.get_df(usd, pay, collateral=sofr) - m.get_df(usd, pay))
assert isclose(difference, 100_000 * (projection.get_df(pay) - funding.get_df(pay)))
assert round(difference, 2) == 135.46
print(f"Difference on USD 100,000  {difference:+.2f} USD")
print(f"USD under ICP  {funding.get_df(pay):.8f}")
print(f"USD under SOFR {projection.get_df(pay):.8f}")
```

See the [collateral calculation](../methodology/derivatives.md#select-the-discount-factors). Under SOFR collateral the USD factor equals the SOFR projection factor. Under ICP the currency curve also reflects the FX inputs. This is why using SOFR to discount every USD payment can misprice a cross-currency trade.

If calibration looks wrong, check the units of forward points, collateral, spot lag and payment calendars first. The [larger market](hedging.md) illustrates what happens when several quotes compete for the same curve pillar.

## Reprice a swap and shock the curve

A newly calibrated two-year CLP swap should have zero value at the input fixed rate. Recreate the trade and check this before measuring risk. For the fixed receiver, a rise in ICP zero rates lowers the value of the promised payments. Replace one curve in a separate market to verify the sign and magnitude.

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

## Set a fair FX strike and price an NDF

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

The favorable strike contributes one CLP for each of the 100,000 dollars. The amount is fixed on 6 May but paid on 7 May. Discounting to the fixing date would overstate the proceeds here. Once the fixing is observed, use the historical value for the cash settlement.

## Verify FX option parity

A long call and a short put with the same strike and expiry replicate a forward. Test this identity with 12% annual volatility and the same pair on both sides. For USD/CLP the domestic curve is CLP, and the foreign curve is USD under ICP. Pass the domestic curve first to `get_option_mtm`.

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
