# Rates and cash flows

`Rate(convention, value)` takes a `RateConvention` first and a decimal second. A convention combines an interest rule with a time fraction. An index identifies a fixing series. The same convention can serve several distinct indexes.

| Preset in `fintoolsom.rates` | Interest | Day count |
|---|---|---|
| `CLP_DEPOSIT` | Simple monthly | Act/30 |
| `UF_DEPOSIT`, `USD_DEPOSIT` | Simple annual | Act/360 |
| `ICP_CONVENTION`, `SOFR_CONVENTION` | Simple annual | Act/360 |
| `CL_BOND_YIELD` | Annual compounding | Act/365 |
| `US_BOND_YIELD` | Semiannual compounding | Actual/Actual ICMA |
| `USD_CORPORATE` | Semiannual compounding | 30/360 Bond Basis |
| `CONTINUOUS` | Continuous | Act/365 |

A simple overnight quote can feed a compounded overnight coupon. The coupon's observation rules determine how daily fixings accumulate.

## Accrual periods and reference dates

Actual/Actual ICMA needs reference periods and a coupon frequency. Supply the schedule context through `AccrualContext` or let the bond construct it. For an irregular first coupon, check the reference period against the security's terms. The 30/360 variants also differ near month ends.

To compare quotes, call `convert_to` with both dates. Reusing the same decimal under a different convention generally changes the discount factor. `bump_bps(1)` returns a new rate one basis point higher in the original convention.

## Discount factors and forwards

Let $u$ be the accrual fraction for the selected day count, $r$ the decimal rate and $m$ the number of compounding periods per year. A discount factor is the reciprocal of the accumulation factor.

$$
D(u) =
\begin{cases}
(1+ru)^{-1} & \text{simple}\\
(1+r/m)^{-mu} & \text{periodic}\\
\exp(-ru) & \text{continuous}
\end{cases}
$$

To convert a quote between conventions, hold $D$ fixed at both dates and solve for the new rate with the new fraction. A forward accumulation factor from $a$ to $b$ is $D(a)/D(b)$.

[Compare CLP, UF and USD deposits](../recipes/foundations.md#compare-clp-uf-and-usd-deposits) · [Rates API](../api/rates.rst)
