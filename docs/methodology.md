# Methodology

Trace a result from contract terms to cash settlement. Each chapter names the methods that perform the calculation and links to examples you can run against the same inputs.

## Chilean fixed income

- [Chilean bonds and TERA](methodology/chilean-bonds.md) — Reproduce the annual issue rate, par, quoted price and peso settlement for a BTP and a BTU. See why rounding changes a CLP 380 million ticket by 160 pesos.
- [UF, inflation and settlement](methodology/uf.md) — Generate daily UF from monthly CPI, identify published fixings and project beyond the last known level. Includes a downloadable notebook.

## Markets and derivatives

- [Derivative valuation and collateral](methodology/derivatives.md) — Follow the coupon index, `risk_free_index` and `collateral_index` through a swap. Separate fixing, payment and reporting currencies for forwards and NDFs.
- [Curve construction and repricing](methodology/curves.md) — Understand which instruments set pillars, what the solver checks and why some quotes are redundant.

## Rates, bonds and risk

- [Rates and cash flows](methodology/rates.md) — Select a preset and check that a change of compounding or day count preserves the value of a payment.
- [International bonds and risk](methodology/bond-risk.md) — Reconcile clean and dirty prices after amortization. Distinguish coupon spread, discount margin and z-spread, then follow a currency-hedged purchase.

For Chilean market terminology, see the [English–Spanish glossary](glossary.md).

```{toctree}
:hidden:

methodology/chilean-bonds
methodology/uf
methodology/derivatives
methodology/curves
methodology/rates
methodology/bond-risk
glossary
```
