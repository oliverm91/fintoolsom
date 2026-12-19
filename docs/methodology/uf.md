---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# UF, inflation and settlement

The Unidad de Fomento (UF) is an indexed unit of account. The library represents it as `Currency.CLF`. A CLF/CLP rate is the number of pesos per UF. A BTU can be denominated in UF even though the buyer pays pesos.

<a class="ft-download" download href="../_static/notebooks/uf.ipynb">Download notebook ↓</a>

## From monthly CPI to a daily level

In the library's adjustment calendar, May inflation determines the UF levels from 10 June through 9 July. The anchor is the UF on 9 June. Calendar days include weekends and holidays. If the two ninths are $n$ days apart and $d$ days have elapsed, `UFConvention.reajuste` applies

$$
U_d = \operatorname{round}\left(U_0(1+\pi)^{d/n}, 2\right).
$$

Use the monthly CPI change as a decimal. With an illustrative starting level of CLP 40,000 and 0.4% inflation, 24 June is halfway through the 30-day period.

```{code-cell} python
from datetime import date
from math import isclose
from fintoolsom.market import UFConvention
from fintoolsom.market.uf import extend_with_cpi, monthly_inflation

base, today, last = date(2026, 6, 9), date(2026, 6, 24), date(2026, 7, 9)
levels = extend_with_cpi({base: 40_000.0}, 0.004)
assert levels[today] == UFConvention.reajuste(40_000, 0.004, 15, 30) == 40_079.92
assert levels[last] == 40_160.00
assert isclose(monthly_inflation(levels, 2026, 5), 0.004)
print(f"24 June    CLP {levels[today]:,.2f} per UF")
print(f"9 July     CLP {levels[last]:,.2f} per UF")
```

`extend_with_cpi` fills missing dates in a copy and preserves supplied levels. Each new date uses the original ninth as its base. Compounding yesterday's rounded level would accumulate rounding error. For a full period the implied CPI is $U_n/U_0-1$. For a partial period `implied_monthly_cpi_between` raises the level ratio to $n/d$ before subtracting one. Early in the period the two-decimal rounding can materially affect that estimate.

## Which future levels are already known?

`last_known_uf_date` assumes a CPI release one Chilean business day before the ninth. Before that release it returns the current month's ninth. On the release date and afterwards it returns the next month's ninth. `next_cpi_publication_date` looks strictly ahead. These functions use a calendar rule and do not download published levels.

`Market.get_fx_known_until` instead looks at the FX history supplied to the market. It takes the later of the market date and the last loaded date. Supply every published day needed by the trade. A missing fixing inside the known window raises an error. Loading a forecast as history makes the pricer treat it as fixed.

```{code-cell} python
from fintoolsom.dates import last_known_uf_date, next_cpi_publication_date
from fintoolsom.market import Currency, CurrencyPair, Market
from fintoolsom.market.uf import uf_rate_data

pair = CurrencyPair(Currency.CLF, Currency.CLP)
market = Market(today, fx_history={pair: uf_rate_data(levels)})
assert last_known_uf_date(today) == market.get_fx_known_until(pair) == last
assert market.get_fx_rate(today, pair).value == levels[today]
assert market.get_future_fx_rate(last, pair).value == levels[last]
print("Next CPI publication", next_cpi_publication_date(today))
print("Last loaded UF date", market.get_fx_known_until(pair))
```

This example needs no curves to read the 9 July level, even though it falls after the valuation date. For dates through today use `get_fx_rate`. For future dates use `get_future_fx_rate`.

## Project beyond the last fixing

CLF/CLP has zero spot lag. For a date $T$ after the last known level $U_L$, the market projects from that anchor using funding discount factors relative to $L$.

$$
F(T) = U_L\,
\frac{D_{\mathrm{CLF}}(T)/D_{\mathrm{CLF}}(L)}
     {D_{\mathrm{CLP}}(T)/D_{\mathrm{CLP}}(L)}.
$$

Here are two illustrative two-point curves. ICP funds CLP and the CLF curve funds UF. The quoted levels through 9 July should remain unchanged after adding the curves.

```{code-cell} python
from fintoolsom.market import OvernightInterestPriceIndex
from fintoolsom.rates import InterpolationMethod, PillarCurve

end = date(2026, 8, 9)
icp = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)

def curve(factors):
    return PillarCurve.from_dfs(
        today, [last, end], factors, InterpolationMethod.PiecewiseConstant
    )

market = Market(
    today, risk_free_index=icp, fx_history={pair: uf_rate_data(levels)},
    curves={icp: curve([0.998, 0.994]), Currency.CLF: curve([0.999, 0.997])},
)
forward = market.get_future_fx_rate(end, pair).value
expected = levels[last] * (0.997 / 0.999) / (0.994 / 0.998)
assert isclose(forward, expected)
assert market.get_future_fx_rate(last, pair).value == levels[last]
print(f"9 August forward    CLP {forward:,.4f} per UF")
```

The projected forward can have more than two decimals. The two-decimal rounding rule belongs to CPI-based daily levels. For a [BTU settlement](chilean-bonds.md#price-and-settle) pass the applicable peso level as `fx`. For a UF swap, the [derivatives calculator](derivatives.md) uses each payment's contractual FX fixing date.
