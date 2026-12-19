# Building a market

A `Market` holds a valuation date, histories and curves. To value a USD coupon collateralized in CLP, you need both a view of future USD fixings and a way to discount the resulting USD payments.

<div class="ft-flow"><span>Histories &amp; quotes</span><b>→</b><span>Calibrated curves</span><b>→</b><span>Projected payments</span><b>→</b><span>Present value</span></div>

## Choose the curve keys

In the [CLP/USD example](../recipes/market.md), ICP is the market's risk-free index. The three keys in `market.curves` represent three economic roles.

| Key | What it determines | How to retrieve it |
|---|---|---|
| ICP index | ICP projection and CLP discounting under ICP | `get_index_curve(icp)` |
| SOFR index | SOFR projection and USD discounting under SOFR | `get_index_curve(sofr)` |
| USD currency | USD discounting under ICP | `get_discount_curve(usd)` |

For an explicit collateral index, request `get_df` or `get_dfs` with `collateral=`. The market adjusts the currency factor by the ratio of the collateral index factor to the funding factor in the collateral currency. Changing collateral can affect PV without changing the contract.

## Assemble the inputs

1. Set `Market.t` and the risk-free index. Load published ICP **levels** into `OvernightInterestPriceHistory` and SOFR **rates** into `OvernightRateHistory`. Include the relevant fixing dates for coupons already in progress.
2. Define the FX pair in base/quote order. USD/CLP is pesos per dollar. Keep spot settlement and immediate delivery separate. For UF, use CLF as the currency code and CLP as the settlement currency. Check `last_known_uf_date` before treating a future UF value as a forecast.
3. Create quotes with explicit legs, payment frequencies, calendars and collateral. Separate outright forward prices from forward points. A basis spread belongs to a particular leg.
4. Call `build_curves(quotes, market)`. Read the calibrated curves from that same market. For a single curve from bonds and deposits use `build_curve_from_instruments` instead.

## Validate the result

Recreate calibration trades and check their values in a common currency. Inspect `RedundantQuoteWarning`. An instrument may have no free pillar left at its maturity. In that case inspect its residual separately. If a fitted trade surprises you, compare fixing histories, spot lag, collateral, basis sign and payment calendars before changing interpolation.

[Build three curves from nine quotes →](../recipes/market.md) · [Inspect a larger calibration →](../recipes/hedging.md)
