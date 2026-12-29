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

`get_swapped_yield` converts a fixed-rate bond's yield into a different currency on `market.t` without price or cash rounding, using the input yield convention unless you request another. Select the methodology with `SwappedYieldMethod`: `PAR_COUPON_SWAP` (default) shifts every coupon equally so the bond trades at clean price 100 at `irr` and solves for the target leg's fixed rate on a zero-MTM fixed-fixed cross-currency swap; `PAR_ASSET_SWAP` keeps the bond's actual cash flows and solves for the fixed target leg rate such that the swap MTM offsets `par - pv_mkt`; `FX_FORWARD` hedges each remaining cash flow with its delivery FX forward (no swap) and solves for the flat IRR on those converted flows.

## Secured financing: Repo and Pacto

`Repo` and `Pacto` represent collateralized cash lending (`RepoSide.ASSET`, reverse repo) and borrowing (`RepoSide.LIABILITY`, repo) backed by one or more securities wrapped in `CollateralItem(security, quantity, haircut)`:

- **`Repo`** accepts one or more `InternationalBond` collaterals and defaults to USD Act/360 linear financing (`USD_DEPOSIT`).
- **`Pacto`** models Chilean secured financing backed by one or more `CLBond` or `Deposit` collaterals. By default, CLP pactos use monthly linear Act/30 (`CLP_DEPOSIT`), while USD and CLF pactos use annual linear Act/360 (`USD_DEPOSIT`). Pass a `Rate(custom_convention, value)` to override any convention.

By default (`valuation_mode="accrued"`, `fx_mode="spot"`), valuation returns the signed accrued cash leg translated at spot FX—matching treasury desks that track secured financing purely for FX exposure with zero interest-rate DV01. Set `valuation_mode="discounted"` to discount the repurchase price on the currency discount curve, or `is_open=True` with `notice_days` for open repos. `collateral_value`, `coverage_ratio`, `margin_excess` and `encumbrance_summary` inspect the underlying basket, and `agreement_margin_summary` aggregates net cash exposure and margin calls across trades sharing a `master_agreement_id` (such as a GMRA or local pacto master agreement, which is legally separate from an ISDA CSA).

[Hedge a USD bond](../recipes/hedging.md#hedge-the-payments-of-a-five-year-bullet) · [Separate projection and discount risk](../recipes/hedging.md#separate-the-two-curve-risks) · [Portfolio risk, Repos and CCPs](../recipes/portfolio_risk.md)
