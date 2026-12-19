# Chilean bonds and TERA

A BTP ticket quotes a percentage of **valor par**. To reproduce the peso payment, separate the issue rate used to build par from the market yield used to price the remaining payments.

<div class="ft-flow"><span>Full schedule<br>Issue yield</span><b>→</b><span>Settlement date<br>Current par</span><b>→</b><span>Market yield<br>Quoted price</span><b>→</b><span>Position size<br>Cash due</span></div>

## Start with the original schedule

`CLBond` copies the coupons and rescales the first outstanding balance to 100. Interest and principal repayments scale in the same proportion. `notional` is the original position size. For a BTU it is expressed in UF.

The [first valuation](../start.md) uses a BTP issued on 1 March 2018. It pays 2.35 every six months per 100 original principal and repays principal on 1 September 2030. There are 25 payments, the last for 102.35. Past coupons still matter when reconstructing the issue rate.

## Solve the issue yield

If the constructor receives a `tera`, it uses that rate directly. Otherwise `calculate_tera()` calls `get_irr_from_present_value` at the first accrual date $t_0$ with a target of 100. Write $C_i$ for interest plus principal due on $t_i$. The rate $r$ solves

$$
100 = \sum_i C_i (1+r)^{-(t_i-t_0)/365}.
$$

`CL_BOND_YIELD` uses annual compounding and actual calendar days divided by 365. The solver tries a secant iteration and can fall back to a bracketed root. The computed TERA is rounded to **six decimal places in decimal rate units** and stored on the bond.

For this BTP the root is about 0.0475031861. The stored rate is 0.047503, or **4.7503%**. Doubling the 2.35 semiannual payment gives 4.70%. That shortcut misses both compounding and the actual lengths of the periods. On an amortizing bond the equation also includes each principal repayment.

## Accrue par at settlement

Let $s$ be settlement and $a$ the start of the coupon satisfying $a\le s<\text{end}$. With outstanding balance $B$ per 100 original principal, the standard TERA convention gives

$$
P_s = \operatorname{round}\left(B(1+\mathrm{TERA})^{(s-a)/365},8\right).
$$

`get_par_value` adds accrued interest at the stored TERA to the coupon's opening balance. A plain `get_accrued_interest(s)` uses the coupon's own accrual rate by default. Substituting that result can change par. On a coupon boundary the new period starts with zero accrued interest and the balance reflects any repayment.

For 24 June 2026, 115 days have elapsed since 1 March. TERA accrual adds **1.47295140** to 100. The contractual 30E/360 coupon would accrue about 1.475278 over the same dates.

## Price and settle

The market yield $y$ discounts payments **strictly after** settlement. With the Chilean yield convention the remaining value and quoted price are

$$
V_s(y) = \sum_{t_i>s} C_i (1+y)^{-(t_i-s)/365},
\qquad Q_s=\operatorname{round}(100V_s/P_s,4).
$$

`get_price` returns `(price, par)`. `get_amount_value` uses the rounded quote and par to scale the position. Its intermediate amount is $N Q_s P_s / 10\,000$ for original face $N$.

| Step | BTP in pesos | BTU in UF |
|---|---:|---:|
| Original face | 380,000,000 | 3,000 |
| Semiannual interest per 100 | 2.35 | 0.95 |
| TERA | 4.7503% | 1.9071% |
| Market yield | 5.1919% | 2.3138% |
| Par | 101.47295140 | 100.59698426 |
| Quoted price | 98.4054 | 98.4054 |
| Settlement FX in pesos | 1 | 40,804 |
| **Settlement in CLP** | **379,448,482** | **121,179,146** |

With `fx=1` the final amount rounds to whole units. With `fx!=1` the library first rounds the intermediate amount to eight decimals, then multiplies by FX and rounds to whole units. The BTU therefore converts **2,969.78594247 UF** once. The example uses an illustrative UF level on the settlement date. See [how to calculate and load UF](uf.md).

For the BTP, scaling the unrounded PV of 99.8548214985 directly would produce CLP 379,448,322. The CLP 160 difference comes from quote rounding. Use `get_irr_from_amount` to invert an actual settlement ticket. The rounded objective has steps, so check the result by repricing the cash amount.

## Which date is the value on?

The yield calculation above discounts to settlement. `CLBond.get_present_value_zc` instead excludes payments through settlement and discounts the rest to the curve date. `InternationalBond.get_present_value_zc` divides by the settlement factor to return a settlement value. Align the dates before comparing.

[Run both settlements](../recipes/bonds.md#settle-a-btp-and-a-btu) · [Bond API](../api/fixedIncome.rst)
