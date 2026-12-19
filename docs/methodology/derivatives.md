# Derivative valuation and collateral

`Calculator.valuate(trade, market, currency)` returns the signed present value in the requested reporting currency. To reproduce it, identify the index that determines each coupon, the currency actually paid and the collateral terms of the trade.

<div class="ft-flow"><span>Project<br>the coupon</span><b>→</b><span>Apply the<br>FX fixing</span><b>→</b><span>Discount<br>the payment</span><b>→</b><span>Report at<br>cash FX</span></div>

## What risk_free_index controls

The constructor keyword is `risk_free_index`. It sets the market's default funding basis. In the [CLP/USD example](../recipes/market.md) the market uses ICP. A USD coupon can still reference SOFR and a trade can specify its own collateral index.

`Market.curves` assigns a role to each curve by its **key**. These three entries suffice for the example.

| Key | Used for | Typical call |
|---|---|---|
| `icp` | ICP accrual and default CLP funding | `m.get_discount_curve(clp)` |
| `sofr` | SOFR accrual and USD discounting under SOFR | `m.get_index_curve(sofr)` |
| `Currency.USD` | Default USD funding under ICP | `m.get_discount_curve(usd)` |

Do not add a separate CLP curve when ICP is the risk-free index. `set_curve` rejects that duplicate role. All curves must share `market.t`. Resolving a default funding curve without a risk-free index raises an error. A history-only operation, such as reading a published UF, can work without one.

## Select the discount factors

A swap or forward carries `collateral_index`. Pass that index as `collateral=` to `Market.get_df` or `get_dfs`. Let $D_c$ denote the default discount factor for currency $c$, $I_k$ the index factor for collateral $k$ and $b$ its currency. All factors below refer to the payment date.

| Condition | Factor used for a payment in $c$ |
|---|---|
| `collateral=None` | $D_c$ |
| Collateral currency equals payment currency | $I_k$ |
| Collateral is in another currency | $D_c I_k / D_b$ |

For a CLP payment under SOFR collateral the calculator uses $D_{\rm CLP} I_{\rm SOFR}/D_{\rm USD}$. A USD payment under that same agreement uses $I_{\rm SOFR}$ directly. Under explicit ICP collateral the adjustment for USD cancels because $I_{\rm ICP}=D_{\rm CLP}$.

In the [synthetic market](../recipes/market.md#infer-usd-discounting-under-icp), the USD factor for 6 May 2027 is about 0.98101573 under ICP and 0.98237029 under SOFR. A fixed USD 100,000 payment changes value by roughly USD 135.46. This isolates discounting. A SOFR coupon still uses the SOFR index to determine its amount in either case.

## Project the coupon amount

- **Fixed coupon.** Use its contractual interest and principal repayment.
- **Term rate.** If the fixing date is on or before the valuation date, read the published rate. Otherwise advance the fixing date by the index spot lag and project over the index tenor. Apply that rate to the actual coupon period. A short stub can therefore use a three-month rate even when the coupon lasts only two months.
- **Overnight rate.** Compound observed rates through the valuation date and multiply the realized factor by the projected factor for the remaining period. For ICP, realized growth is the ratio of published index levels. For an unstarted period project the whole factor from the index curve.

For an overnight coupon already accruing, let $B$ be its opening balance and $G_{\rm obs}$ and $G_{\rm proj}$ the two growth factors. The index interest is $B(G_{\rm obs}G_{\rm proj}-1)$. The spread accrues separately under its own rate convention. Add principal due on the coupon. A missing required observation raises `KeyError`. A coupon that has stopped accruing can still be unpaid.

## Settle and value a swap

1. Drop payments dated on or before `market.t`. For a deliverable swap each leg settles in its own currency. For a non-deliverable swap convert the payment into `payment_currency` at the contractual FX fixing. A UF leg settles in CLP.
2. Discount each unpaid amount from its **payment date** using the settlement currency and the trade's collateral. A deliverable swap with `initial_exchange=True` also includes the opposite initial principal flow while its start date is still in the future.
3. Convert each leg PV to the reporting currency at cash FX. `get_swap_mtm` subtracts the pay leg from the receive leg. `get_leg_pv` lets you reconcile the two amounts separately.

The calculator can use a shorter par formula on eligible floating legs when nothing has fixed or accrued and the discount and projection curve coincide. In the general case it values each unpaid flow. [Reprice a swap and check fixed-leg DV01](../recipes/market.md#reprice-a-swap-and-shock-the-curve).

## Spot, cash and forward FX

For a traded pair quote $S$ in units of quote currency per unit of base. USD/CLP is pesos per dollar. Its spot convention is one joint business day. If $s$ is the spot date, the cash rate $X$ and delivery forward $F(T)$ follow

$$
X=S\frac{D_{\rm quote}(s)}{D_{\rm base}(s)},\qquad
F(T)=X\frac{D_{\rm base}(T)}{D_{\rm quote}(T)}.
$$

At $T=s$ the forward recovers spot. Add quoted forward points to spot. For a present value conversion use `get_cash_fx_rate`. Both default funding curves are needed when spot has a lag. The common collateral adjustment cancels in the forward ratio. For [UF published in advance](uf.md#project-beyond-the-last-fixing), start at the last known fixing instead.

## Forward, NDF or option?

A deliverable purchase of $N$ base units at strike $K$ has quote-currency value $N[X D_{\rm base|k}(T)-K D_{\rm quote|k}(T)]$. Selling reverses the sign. Both terms use the trade's collateral.

An NDF first determines $N(F_{\rm fix}-K)$ for the buyer. A fixing on or before today comes from history. A future fixing uses an already published value when available, otherwise the forward. Discount the net amount in quote currency from the payment date. Paid forwards and NDFs return zero.

For the low-level FX option pricer use cash FX, annual volatility in decimal units, the domestic (quote) curve and the foreign (base) curve, in that order. A call minus a put at the same strike and expiry should reproduce the forward value. [Check both settlements and put–call parity](../recipes/market.md#set-a-fair-fx-strike-and-price-an-ndf).
