# International bonds and risk

`InternationalBond.valuate` accepts one quote and returns the other measures on a consistent basis. For floating terms, supply a market to resolve the future coupons before solving for yield or price.

## Original versus outstanding principal

Let $V$ be settlement value per 100 original principal, $B$ the remaining balance on that scale, $N$ original face and $A$ accrued interest per 100 outstanding. Then

$$
P_{\rm dirty}=100V/B,\qquad
P_{\rm clean}=P_{\rm dirty}-A,\qquad
\mathrm{cash}=NV/100.
$$

The [amortizing note](../recipes/bonds.md#go-from-clean-price-to-yield-and-back) has repaid 40% of its principal. A clean quote of 99 and accrued interest of 1.5 give a dirty quote of 100.5. Multiplying by 60% gives a value of 60.3 per 100 original. Both routes give USD 603,000 on USD 1 million original face. An optional FX conversion scales the cash amount alone.

## Three different spreads

| Input | What it changes | Units |
|---|---|---|
| `bond.spread` | Interest paid on a floating coupon | `Rate` with a decimal value |
| `discount_margin_bps` | Growth factors between payment dates, holding projected coupons fixed | Basis points |
| `get_z_spread` result | Parallel shift of continuous Act/365 zero rates needed to match the price | Basis points |

For the discount margin, let $t_0$ be settlement, $t_i$ successive payment dates and $D$ the base curve. For each period the code constructs $G_i=D(t_{i-1})/D(t_i)$. With margin $m$ in basis points and year fractions $\tau_i$ from `discount_margin_basis` (Act/360 by default), the discount factor to payment $j$ is

$$
D_m(t_j)=\prod_{i=1}^j\left(G_i+10^{-4}m\tau_i\right)^{-1}.
$$

The first period starts at settlement. A zero margin recovers $D(t_j)/D(t_0)$. Every adjusted growth factor must stay positive. When given a price, the solver brackets the margin on that domain. This is why adding a margin to every zero rate can give a different result.

## Currency-hedged yield

`get_swapped_yield` converts the purchase at cash FX for settlement today or at the settlement forward for a future purchase. It converts each remaining payment with its own delivery forward. The method solves the yield on those unrounded amounts, using the original yield convention unless you request another. For a floating bond the answer is conditional on the projection at the market date.

[Hedge a USD bond](../recipes/hedging.md#hedge-the-payments-of-a-five-year-bullet) · [Separate projection and discount risk](../recipes/hedging.md#separate-the-two-curve-risks)
