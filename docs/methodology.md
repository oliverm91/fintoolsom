# Valuation methodology

The following identities explain the checks in the [cookbook](cookbook.md). All discount factors refer to a common valuation date unless a settlement date is specified.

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

For an international bond with $B_s$ principal still outstanding per 100 original, dirty price is $100V/B_s$. Clean price subtracts accrued interest on the same outstanding basis. With original notional $N$, cash settlement before FX is $NV/100$. In [example 07](recipes/bonds.md), $B_s=60$ and $V=60.3$, so the dirty price is 100.5.

With a market curve, discount from settlement by dividing each payment factor by the settlement factor. When comparing valuations check the value date. `CLBond.get_present_value_zc` discounts eligible payments to the curve date. `InternationalBond.get_present_value_zc` returns a settlement value.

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

[Example 18](recipes/hedging.md) recovers **89.1847 bp** on both sides. Discounting USD on SOFR instead gives **98.7452 bp**. The difference reflects the choice of funding curve.

## Yield pickup and basis sign

For the five-year example, receive ICP and pay SOFR plus 9.5 bp. The rough par-rate pickup is $495-396.12-9.5=89.38$ bp. The cash-flow calculation gives **93.94 bp**. Par swap quotes summarize different schedules. The hedge uses one forward for each payment and solves a single yield on those converted amounts.

## Risk units

For a position value $A$ and rate shift $h=10^{-4}$, a signed one-basis-point change is approximately

$$
\mathrm{DV01} \approx \frac{A(y+h)-A(y-h)}{2}.
$$

For normalized convexity divide the second difference by $A(y)h^2$. Quote the currency, the variable shifted and the assumptions held fixed. A projection shock can change coupon amounts even when discount factors stay unchanged.
