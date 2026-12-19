# Derivatives and risk

For a trade with a defined direction, use `Calculator.valuate` with the trade, market and reporting currency. The first check for a newly calibrated instrument is whether it reprices near zero.

## Swaps

Build a trade from a quote or construct two legs. Label the receive and pay legs before adding a spread. On a cross-currency trade, inspect exchanges of principal and the rate used to match notionals. In [example 16](../recipes/hedging.md), the USD payer owes SOFR **plus** the basis. Reversing the trade reverses both legs.

Use `Calculator.get_leg_dv01` for the sensitivity of one side. Reprice the complete trade to capture both projection and discount effects. Preserve an unshocked market for comparison and replace only the curves you intend to move.

## FX forwards and NDFs

A deliverable forward exchanges currencies at maturity. An NDF settles a difference in cash. Model the fixing date separately from the payment date. If the fixing is already known, supply the observed value through the relevant history. Before fixing, the projected FX rate drives the amount.

For USD/CLP, buying USD at one peso below the fair fixing gives a positive difference of one CLP per USD. Discount that amount to today using the CLP payment date.

## FX options

For the low-level `Calculator.get_option_mtm` interface supply cash FX, decimal volatility, the domestic discount curve and then the foreign curve. For USD/CLP, domestic means CLP. Use identical strike, expiry and volatility when checking call–put parity. If the check fails, examine curve order and spot lag first.

[Reprice a swap, an NDF and two options →](../recipes/market.md)

## Report a scenario

State the base currency, valuation date, collateral and shock size. Shifting a calibrated zero curve by 1 bp measures curve sensitivity. To measure sensitivity to a traded quote, change the quote and rebuild the market. Other fitted pillars can move in response.
