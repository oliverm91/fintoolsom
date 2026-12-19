# Methodology

The following identities explain the checks in the [cookbook](cookbook.md). All discount factors refer to a common valuation date unless a settlement date is specified.

## Rate conventions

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

## Select the right fraction

Actual/Actual ICMA needs reference periods and a coupon frequency. Supply the schedule context through `AccrualContext` or let the bond construct it. For an irregular first coupon, check the reference period against the security's terms. The 30/360 variants also differ near month ends.

To compare quotes, call `convert_to` with both dates. Reusing the same decimal under a different convention generally changes the discount factor. `bump_bps(1)` returns a new rate one basis point higher in the original convention.

## Accumulation and discounting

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

## Settlement and price

For remaining cash flows $C_i$ per 100 original principal, the settlement value at yield $y$ is

$$
V(s,y)=\sum_{t_i>s} C_i D_y(s,t_i).
$$

### Chilean bonds

For a BTP or BTU, par $P_s$ is outstanding principal plus interest accrued on that principal at TERA. The quoted price is $100V/P_s$. For a CLP position of original face value $N$, the settlement amount uses both the rounded quote $Q$ and par.

$$
Q=\operatorname{round}(100V/P_s,4),\qquad
A=\operatorname{round}(NQ P_s/10\,000,0)
$$

The [first valuation](start.md) gives a price below 100 but par above 100. The two effects nearly cancel. For a BTU, compute the UF amount before applying the CLP value of one UF. Use `CLBond.get_amount_value` to reproduce the intermediate rounding.

### International bonds

For an international bond with $B_s$ principal still outstanding per 100 original, dirty price is $100V/B_s$. Clean price subtracts accrued interest on the same outstanding basis. With original notional $N$, cash settlement before FX is $NV/100$. In [the amortizing note](recipes/bonds.md#go-from-clean-price-to-yield-and-back), $B_s=60$ and $V=60.3$, so the dirty price is 100.5.

With a market curve, discount from settlement by dividing each payment factor by the settlement factor. When comparing valuations check the value date. `CLBond.get_present_value_zc` discounts eligible payments to the curve date. `InternationalBond.get_present_value_zc` returns a settlement value.

## Projection, discounting and FX

For a floating coupon, observed fixings determine the realized part of accrual. An index curve supplies the remaining accrual. The funding curve then discounts the whole payment. Under ICP collateral, USD funding can differ from SOFR projection even though both are denominated in USD.

If $D_c$ discounts currency $c$ under the market's default collateral, switching to collateral index $k$ gives

$$
D_{c|k}(t)=D_c(t)\frac{D_{\mathrm{index}\,k}(t)}{D_{\mathrm{currency}\,k}(t)}.
$$

Use consistent collateral on both sides of an FX forward. The [three-curve market](recipes/market.md#infer-usd-discounting-under-icp) checks the special case where USD discounting under SOFR equals the SOFR index factor.

## Why the z-spread survives the hedge

Consider settlement today. Quote FX as target currency per unit of source. Let $X$ be cash FX and let $D_S$ and $D_T$ be the funding factors under the same collateral. Covered forwards exchange one unit of source for $F_i=X D_S(t_i)/D_T(t_i)$ units of target.

Lock those forwards. For a continuous spread $z$ in decimal units and Act/365 times $u_i$, the converted value is

$$
\begin{aligned}
V_T(z)&=\sum_i C_i F_i D_T(t_i)e^{-zu_i}\\
      &=X\sum_i C_i D_S(t_i)e^{-zu_i}\\
      &=X V_S(z).
\end{aligned}
$$

The price paid also scales by $X$. The same spread solves both equations. For forward settlement, use settlement FX and discount factors relative to settlement throughout. Recomputing forwards after a shock, changing the collateral basis or applying different spread conventions changes the comparison.

[The USD hedge](recipes/hedging.md#recover-the-same-z-spread-in-clp) recovers **89.1847 bp** on both sides. Discounting USD on SOFR instead gives **98.7452 bp**. The difference reflects the choice of funding curve.

## Yield pickup and basis sign

For the five-year example, receive ICP and pay SOFR plus 9.5 bp. The rough par-rate pickup is $495-396.12-9.5=89.38$ bp. The cash-flow calculation gives **93.94 bp**. Par swap quotes summarize different schedules. The hedge uses one forward for each payment and solves a single yield on those converted amounts.

## Risk units

For a position value $A$ and rate shift $h=10^{-4}$, a signed one-basis-point change is approximately

$$
\mathrm{DV01} \approx \frac{A(y+h)-A(y-h)}{2}.
$$

For normalized convexity divide the second difference by $A(y)h^2$. Quote the currency, the variable shifted and the assumptions held fixed. A projection shock can change coupon amounts even when discount factors stay unchanged.

See the [floating note risk decomposition](recipes/hedging.md#separate-the-two-curve-risks) and the [fixed bond finite differences](recipes/bonds.md#check-duration-dv01-and-convexity).

```{toctree}
:maxdepth: 1

glossary
```
