---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Dates, rates and curves

A desk needs to agree on a payment date, compare three deposit quotes and estimate a rate between quoted maturities. The examples below separate the three decisions that drive the answer — the schedule, the rate convention and the curve shape.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/foundations.ipynb">Download notebook ↓</a>

## Roll a Chilean payment date

A Chilean trade made on 17 September 2024 settles one business day later. Adding one calendar day would put delivery on a holiday. Use a local calendar for a peso payment and a joint calendar for a payment requiring both Chile and the US to be open.

For a coupon schedule, apply the tenor first and then roll each boundary. Modified Following moves a closed date forward unless that crosses a month boundary, in which case it moves backward.

```{code-cell} python
from datetime import date, timedelta
from math import isclose

from fintoolsom.dates import (
    ModifiedFollowingConvention, ScheduleGenerator, get_calendar,
)

cl = get_calendar("CL")
joint = cl + get_calendar("US")
next_day = cl.add_business_days(date(2024, 9, 17), 1)
assert next_day == date(2024, 9, 23)
assert joint.add_business_days(date(2024, 7, 3), 1) == date(2024, 7, 5)
t = date(2025, 1, 15)
roll = ModifiedFollowingConvention("CL")
schedule = ScheduleGenerator.generate_schedule(t, "2Y", "6M", roll)
assert len(schedule) == 5 and all(not cl.is_holiday(d) for d in schedule)
print(next_day, [d.isoformat() for d in schedule])
```

Five boundaries define four periods. The first boundary is the start of accrual.

## Convert a rate without changing value

A dealer quotes 5% simple Act/360. Your reporting system stores continuous Act/365 rates. For a 180-day deposit, preserve the payment due at maturity. Merely relabeling 5% changes today's value.

`Rate` takes a convention first and a decimal second. `convert_to` returns a new rate for the given pair of dates. See the [preset conventions](../methodology.md#rate-conventions).

```{code-cell} python
from fintoolsom.rates import CONTINUOUS, USD_DEPOSIT, Rate

end = t + timedelta(days=180)
r = Rate(USD_DEPOSIT, 0.05)
rc = r.convert_to(CONTINUOUS, t, end)
df = r.get_discount_factor(t, end)
assert isclose(df, 1 / 1.025)
assert isclose(rc.get_discount_factor(t, end), df)
print(f"Simple {r.rate:.5%}   Continuous {rc.rate:.5%}   DF {df:.8f}")
```

The accrued factor is 1.025 under both conventions. Only the annualized quote changes.

## Compare CLP, UF and USD deposits

Suppose each deposit matures at 100,000 in its own units. `Deposit` takes this final payment, so its value today is the amount to invest. The 0.4% CLP quote covers a 30-day month. Over 180 days it earns six times 0.4% under simple interest. The UF and USD quotes use 360 days instead.

Pass a decimal to let the deposit choose its market convention. Check that a higher quoted rate reduces today's cost of each fixed payment.

```{code-cell} python
from fintoolsom.fixedIncome import Deposit

for ccy, rate, base in [("CLP", 0.004, 30), ("UF", 0.02, 360), ("USD", 0.05, 360)]:
    deposit = Deposit(ccy + "-180", ccy, end, 100_000)
    pv = deposit.get_value(t, rate)
    risk = deposit.get_dv01(t, rate)
    assert isclose(pv, 100_000 / (1 + rate * 180 / base))
    assert risk < 0
    print(f"{ccy:3}   PV {pv:10,.2f}   DV01 {risk:8.3f}")
```

A one-basis-point change in a monthly quote has a different meaning from a one-basis-point change in an annual quote. Each result is in its own currency.

## Recover discount factors from a curve

You have six discount factors but need a rate for borrowing from year one to year two. Build a `PillarCurve` with a constant forward rate between adjacent input dates. Every input discount factor should be recovered before you use the curve for a new trade.

The one-year loan must turn one unit at the first date into the ratio of the two discount factors at the second. That ratio gives an independent check on `get_forward_rate`.

```{code-cell} python
import numpy as np
from fintoolsom.rates import InterpolationMethod, PillarCurve

years = [0.5, 1, 2, 5, 10, 30]
knots = [t + timedelta(days=round(365 * y)) for y in years]
dfs = [0.9775, 0.9522, 0.8998, 0.7524, 0.5552, 0.1848]
curve = PillarCurve.from_dfs(t, knots, dfs, InterpolationMethod.PiecewiseConstant)
np.testing.assert_allclose(curve.get_dfs(knots), dfs, rtol=1e-12)
forward = curve.get_forward_rate(knots[1], knots[2], CONTINUOUS)
assert isclose(forward.rate, np.log(dfs[1] / dfs[2]))
print(f"1Y forward starting in 1Y   {forward.rate:.4%}")
```

The period is exactly 365 days here. Divide the log ratio by the year fraction for other lengths.

## Fit Nelson–Siegel–Svensson

A risk report may need a smooth term structure rather than a different forward rate on each interval. Fit the same continuous zero rates with four coefficients for level, slope and two curvatures. Fix the curvature peaks at 1.5 and 10 years to make the fit linear in those coefficients.

```{code-cell} python
from fintoolsom.models import NelsonSiegelSvensson

model = NelsonSiegelSvensson()
errors = model.calibrate_from_curve(curve, humps=[1.5, 10.0])
residuals = np.array([e["error_bps"] for e in errors])
assert len(residuals) == len(knots)
assert np.isfinite(residuals).all() and abs(residuals).max() < 50
print(f"Maximum fit error   {abs(residuals).max():.3f} bp")
print(f"Fitted 5Y zero      {model.get_rate(5.0):.4%}")
```

The largest residual measures the cost of smoothing in basis points. Inspect the errors by tenor when a position is concentrated in one maturity. Use the original pillars when matching every input is essential. The model's hump parameters are times to curvature peaks in years, which may differ from the decay constants used by other implementations.

[Rates API](../api/rates.rst) · [Model API](../api/models.rst)
