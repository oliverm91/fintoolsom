---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Your first valuation

Buy a 90-day deposit that pays USD 10,000 at maturity. Given a 4% simple
annual rate on Act/360, how much would you pay today?

<a class="ft-download" download href="_static/notebooks/start.ipynb">Download notebook ↓</a>

## Install

Use Python 3.11 or later. In a project managed by uv, install the released
package with `uv add fintoolsom`. For the full set of examples in this
manual, use a checkout of the matching source.

```sh
git clone https://github.com/oliverm91/fintoolsom.git
cd fintoolsom
uv sync --locked --group docs
uv run --group docs python
```

## Price a deposit

The payment is the amount due at maturity. The input rate is a decimal.
The discount period runs from January 1 to April 1, 2025.

```{code-cell} python
from datetime import date
from math import isclose

from fintoolsom.fixedIncome import Deposit
from fintoolsom.rates import Rate, USD_DEPOSIT

today = date(2025, 1, 1)
payment = date(2025, 4, 1)
deposit = Deposit("USD90", "usd", payment, 10_000)
quote = Rate(USD_DEPOSIT, 0.04)
pv = deposit.get_value(today, quote)
assert isclose(pv, 10_000 / (1 + 0.04 * 90 / 360))
print(f"Present value   USD {pv:,.2f}")
```

A 90-day period is one quarter of a 360-day year. The deposit therefore
earns 1% over the period. Multiplying today's price by 1.01 recovers the
payment.

## Check the sign of risk

A higher yield lowers the value of a fixed payment. One basis point
changes a decimal quote by 0.0001. Keep the original rate and compare
the bumped position with its analytical sensitivity.

```{code-cell} python
change = deposit.get_value(today, quote.bump_bps(1)) - pv
dv01 = deposit.get_dv01(today, quote)
assert change < 0 and isclose(change, dv01, abs_tol=0.00001)
assert quote.rate == 0.04
print(f"Repriced change  USD {change:.5f}")
print(f"Signed DV01      USD {dv01:.5f}")
```

For the same deposit in CLP, the default quote is **monthly** Act/30.
Always state the convention alongside a rate. The same numeric quote can
produce a very different price.
