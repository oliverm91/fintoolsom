---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# From coupon to settlement

Check debt instruments using contractual amounts. First apply Chilean rounding rules and then examine the effect of amortization on international prices.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/bonds.ipynb">Download notebook ↓</a>

## 06 · Settle a BTP and a BTU

Construct two Chilean government bonds on a base of 100. Each repays principal in September 2030. The UF level below is a sample conversion input for the settlement date.

```{code-cell} python
from datetime import date
from math import isclose
from dateutil.relativedelta import relativedelta

from fintoolsom.dates import ThirtyE360
from fintoolsom.fixedIncome import CLBond, Coupon, Coupons
from fintoolsom.rates import CL_BOND_YIELD, Linear, Rate, RateConvention

def bullet(start, n, interest):
    dates = [start + relativedelta(months=6*i) for i in range(n+1)]
    basis = RateConvention(Linear(), ThirtyE360())
    return Coupons([
        Coupon(100 if b == dates[-1] else 0, interest, 100, a, b, basis)
        for a, b in zip(dates, dates[1:])
    ])

issue, settlement = date(2018, 3, 1), date(2026, 6, 24)
btp = CLBond(bullet(issue, 25, 2.35), "clp", 380_000_000)
btu = CLBond(bullet(issue, 25, 0.95), "clf", 3_000)
for bond, y, fx, expected in [
    (btp, 0.051919, 1, 379_448_482),
    (btu, 0.023138, 40_804, 121_179_146),
]:
    irr = Rate(CL_BOND_YIELD, y)
    price, par = bond.get_price(settlement, irr)
    cash = bond.get_amount_value(settlement, irr, fx)
    assert abs(cash - expected) <= 1
    print(f"{bond.currency.upper()}  Par {par:.6f}  Price {price:.4f}  CLP {cash:,.0f}")
```

The BTU principal is in UF. Pass the CLP value of one UF exactly once when converting the settlement amount.

## 07 · Go from clean price to yield and back

The first coupon repays 40% of the original principal. Settle halfway through the second coupon period and solve from a clean price of 99.

```{code-cell} python
from fintoolsom.fixedIncome import InternationalBond
from fintoolsom.rates import USD_DEPOSIT

a, b, c = date(2024, 1, 1), date(2024, 7, 1), date(2025, 1, 1)
table = Coupons([
    Coupon(40, 3, 100, a, b, USD_DEPOSIT),
    Coupon(60, 1.8, 60, b, c, USD_DEPOSIT),
])
note = InternationalBond(table, "usd", 1_000_000)
s = date(2024, 10, 1)
v = note.valuate(s, clean_price=99)
back = note.valuate(s, irr=v.irr)
assert isclose(v.dirty_price, 100.5)
assert isclose(v.present_value, 60.3)
assert isclose(back.amount, 603_000)
print(f"Accrued {v.accrued_interest:.2f}   Yield {v.irr.rate:.5%}")
print(f"Dirty {v.dirty_price:.2f}   USD {v.amount:,.2f}")
```

The dirty price is per 100 outstanding. The cash amount uses only the USD 600,000 still outstanding.

## 08 · Check duration, DV01 and convexity

Hold payments fixed and shift the quoted yield by one basis point in either direction. Compare the central difference in cash to the analytical derivative.

```{code-cell} python
from fintoolsom.rates import US_BOND_YIELD

s = date(2025, 1, 15)
fixed = InternationalBond(bullet(s, 10, 2.5), "usd", 1_000_000)
y = Rate(US_BOND_YIELD, 0.05)
amounts = [fixed.get_amount_value(s, y.bump_bps(bp)) for bp in (-1, 0, 1)]
down, base, up = amounts
duration = fixed.get_duration_from_rate(s, y)
dv01 = fixed.get_dv01(s, y)
convexity = fixed.get_convexity(s, y)
assert isclose(base, 1_000_000)
assert isclose(dv01, (up - down) / 2, rel_tol=1e-6)
assert isclose(convexity, (up + down - 2*base) / (base*1e-8), rel_tol=1e-5)
print(f"Duration {duration:.3f} years   DV01 USD {dv01:.2f}")
print(f"Convexity {convexity:.3f}")
```

The signed DV01 is negative for these long, positive cash flows. Duration uses Act/365 by default, while the derivatives follow the yield convention.

## 09 · Bootstrap a bond and a deposit

Use the same bullet bond as the long instrument and a six-month deposit as the short instrument. Check the resulting curve against both target present values.

```{code-cell} python
from fintoolsom.curve_builder import build_curve_from_instruments
from fintoolsom.fixedIncome import Deposit

dep = Deposit("USD6M", "usd", fixed.coupons[0].end_date, 100)
short = Rate(USD_DEPOSIT, 0.041)
fitted = build_curve_from_instruments(s, [(fixed, y), (dep, short)])
assert isclose(fixed.get_present_value_zc(s, fitted), 100, abs_tol=1e-7)
assert isclose(100*fitted.get_df(dep.payment_date), dep.get_value(s, short))
print(f"5Y discount factor   {fitted.get_df(fixed.get_maturity_date()):.6f}")
```

This produces one stand-alone curve. The [market cookbook](market.md) builds coupled projection and discount curves from swap and FX quotes.
