---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Dates, rates and curves

Start with a holiday calendar and end with a calibrated zero curve. This notebook uses only the installed package.

Run the cells in order. <a class="ft-download" download href="../_static/notebooks/foundations.ipynb">Download notebook ↓</a>

## 01 · Roll a Chilean payment date

Move one business day from September 17 and generate a semiannual schedule. The joint calendar closes whenever either country observes a holiday.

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

## 02 · Convert a rate without changing value

Convert a simple USD quote to a continuous rate for one specific period. A different maturity generally gives a different equivalent rate.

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

## 03 · Compare CLP, UF and USD deposits

Set the same payment in each unit of account. Rates are decimals. The CLP quote is monthly, while the UF and USD quotes are annual.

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

## 04 · Recover discount factors from a curve

Fit a piecewise-constant forward curve to six discount factors. Check each input and compute the forward between two future dates.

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

## 05 · Fit Nelson–Siegel–Svensson

Fit four coefficients while keeping the two curvature peaks fixed at 1.5 and 10 years. Measure the largest absolute error in basis points.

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

The fit smooths the observed zero rates. Keep the original pillar curve when exact knot repricing is required. See [model calibration](../guide/models.md).
