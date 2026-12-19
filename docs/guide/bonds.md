# Bonds and settlement

Choose the class by the way the security is quoted. An international bond can pay in CLP, and a Chilean bond can have UF principal.

| Question | Entry point |
|---|---|
| What is the Chilean price as a percentage of par? | `CLBond.get_price` |
| What cash amount settles a BTP or BTU? | `CLBond.get_amount_value` |
| Which clean price, dirty price and yield agree? | `InternationalBond.valuate` |
| What yield do the hedged payments imply? | `Bond.get_swapped_yield` |

## Start with the principal

For a known payment table, each `Coupon` records amortization, interest, opening balance, accrual dates and convention. Pass `Coupons` to the bond with the original position notional. The bond rescales a copy to 100. Payments on the settlement date are excluded.

For a deposit, `Deposit` takes the **maturity payment**. Its `get_value` discounts that single cash flow. [Price a deposit](../start.md) before moving to coupon schedules.

## Chilean settlement

`CLBond` uses the effective annual issue rate (TERA) to compute par. `get_price` returns a pair of price and par value. The price expresses PV as a percentage of that par. Use `get_amount_value` for settlement because intermediate rounding matters. For a BTU, pass the settlement UF level once to convert the result to pesos.

## International settlement

Provide exactly one of `clean_price`, `dirty_price`, `irr`, `present_value`, `amount` or `discount_margin_bps`. The resulting `BondValuation` contains the corresponding measures. An input yield must match the bond's yield convention. For a margin supply a market or discount curve.

- **Clean and dirty prices** are per 100 outstanding. Accrued interest bridges the two.
- **Present value** is per 100 original principal. After amortization it differs from the dirty price.
- **Amount** scales the present value by the original position. FX affects the settlement amount only.

[Compare a BTP, a BTU and an amortizing note →](../recipes/bonds.md)

## Floating coupons

Build an `OvernightLeg` or `TermRateLeg` with the contractual index and spread. Supply `market=` when valuing a floating note. Known fixings and projected rates determine interest. The **discount margin** changes how those amounts are valued.

| Inspect | Uniform schedule | Per coupon |
|---|---|---|
| Contractual spread | `bond.spread` | `bond.spreads` |
| Reference index | `bond.index` | `bond.indexes` |
| Fixed coupon rate | `bond.fixed_rate` | `bond.fixed_rates` |

A uniform accessor raises `ValueError` if terms vary. Index directly with `bond.coupons[0]` for the first period. A fixed coupon has no floating spread. To reprice a contractual spread change, `InternationalBond.bump_spread_bps` creates a modified copy. For market risk, shock projection, discounting and margin separately.

## Hedge a currency

`bond.get_swapped_yield(market, target_currency, irr)` returns a `Rate`. It converts the purchase and each remaining payment at the corresponding delivery FX and solves for the target yield. By default settlement is today and the result uses the input yield convention. Set `settlement_date` or `yield_convention` explicitly to change either.

For floating coupons, the result is conditional on today's projection. Future resets may differ. The calculation uses unrounded amounts, so inverting a rounded Chilean settlement amount can produce a slightly different yield.

[Reproduce the five-year USD hedge →](../recipes/hedging.md) · [Review the equations →](../methodology.md)
