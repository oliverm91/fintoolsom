---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Your first valuation

A dealer offers you a Chilean Treasury bond (BTP) at a yield of **5.1919%**. You want CLP 380 million of face value. How many pesos will you pay on 24 June 2026?

<a class="ft-download" download href="_static/notebooks/start.ipynb">Download notebook ↓</a>

## Install

Use Python 3.11 or later. For the version used in this manual, work from a checkout. If your environment already has a compatible release installed, skip to the coupon schedule.

```sh
git clone https://github.com/oliverm91/fintoolsom.git
cd fintoolsom
uv sync --locked --group docs
uv run --group docs python
```

## Describe the bond

This example uses a bullet bond issued on 1 March 2018. Every six months the holder receives 2.35 per 100 of principal. On 1 September 2030 the last payment also returns the full 100.

<div class="ft-flow"><span>Mar 2018<br>Issue</span><b>→</b><span>Mar 2026<br>2.35 paid</span><b>→</b><span>Jun 2026<br>Settlement</span><b>→</b><span>Sep 2030<br>102.35 due</span></div>

Give `CLBond` the full schedule, including the past coupons. It uses the issue terms to calculate the annual issue rate (TERA). Each `Coupon` takes principal paid, interest, opening balance, start and end dates and an accrual convention. Keep amounts per 100 separate from the size of your position.

```{code-cell} python
from datetime import date
from dateutil.relativedelta import relativedelta
from fintoolsom.dates import ThirtyE360
from fintoolsom.fixedIncome import CLBond, Coupon, Coupons
from fintoolsom.rates import CL_BOND_YIELD, Linear, Rate, RateConvention

issue = date(2018, 3, 1)
dates = [issue + relativedelta(months=6*i) for i in range(26)]
accrual = RateConvention(Linear(), ThirtyE360())
coupons = Coupons([
    Coupon(100 if end == dates[-1] else 0, 2.35, 100, start, end, accrual)
    for start, end in zip(dates, dates[1:])
])
btp = CLBond(coupons, "clp", 380_000_000)
assert btp.coupons[-1].flow == 102.35
print(f"Annual issue rate   {btp.tera.rate:.4%}")
```

## Turn the dealer's yield into pesos

The TERA determines the bond's par value between coupon dates. The dealer's yield discounts the remaining payments. Quote the latter as a decimal with annual compounding and Act/365, independently of the coupon's 30E/360 accrual rule.

```{code-cell} python
settlement = date(2026, 6, 24)
yield_quote = Rate(CL_BOND_YIELD, 0.051919)
price, par = btp.get_price(settlement, yield_quote)
cash = btp.get_amount_value(settlement, yield_quote)
assert btp.tera.rate == 0.047503
assert par == 101.4729514
assert price == 98.4054
assert cash == round(btp.notional * par * price / 10_000) == 379_448_482
print(f"Par per 100        {par:.8f}")
print(f"Price (% of par)   {price:.4f}")
print(f"Settlement         CLP {cash:,.0f}")
```

You pay **CLP 379,448,482**. A price of 98.4054 means 98.4054% of **current par**. Multiplying that percentage by face value alone misses the accrued component in par. For settlement use `get_amount_value`, which applies the Chilean rounding sequence.

## Check a settlement ticket

Suppose the ticket shows only a peso amount. Recover the yield and verify that it reproduces the payment. Then raise the quote by one basis point to see how much less a buyer would pay.

```{code-cell} python
recovered = btp.get_irr_from_amount(settlement, cash)
change = btp.get_amount_value(settlement, recovered.bump_bps(1)) - cash
assert btp.get_amount_value(settlement, recovered) == cash
assert change < 0
print(f"Recovered yield    {recovered.rate:.4%}")
print(f"Change at +1 bp    CLP {change:+,.0f}")
```

The higher yield reduces the settlement amount by CLP 136,887. Quoted prices round to four decimals, so this cash difference can differ slightly from the analytical DV01.

**Next** · [Settle a UF bond and compare international prices](recipes/bonds.md) · [Settlement equations](methodology/chilean-bonds.md#price-and-settle) · [Bond API](api/fixedIncome.rst)
