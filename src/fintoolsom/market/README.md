# fintoolsom.market

Market data and its definitions: currencies, indexes and their fixings, FX, the UF,
curves, volatility surfaces and instrument quotes. `Market` is the one object that
pricing (`derivatives`) and curve building (`curve_builder`) read from.

## Modules

| Module | Contents |
|---|---|
| `currencies.py` | `Currency` (`Currency.USD`, `Currency.CLF`, ...), `CurrencyPair` (with its `spot_lag`), `FX_Rate`, `FX_RateData` (FX history of a pair), `FX_SPOT_LAGS` |
| `localities.py` | `Locality`: the country whose calendar a currency uses |
| `index.py` | Index definitions: `OvernightRateIndex` (SOFR), `TermRateIndex` (Term SOFR, TAB), `OvernightInterestPriceIndex` (ICP) |
| `index_history.py` | Fixings: `OvernightRateHistory`, `TermRateHistory`, `OvernightInterestPriceHistory` (levels, gaps filled geometrically) |
| `market.py` | `Market`: date `t`, FX (history, projected fixings `get_future_fx_rate`, currency conversion), index histories, `risk_free_index`, curves, volatility surfaces |
| `quotes.py` | Quotes that build their instrument: FX forwards (price or points), IRS/OIS, basis, cross-currency swaps |
| `conventions.py` | `FixedLegSpec`, `FloatingLegSpec`, `PaymentFrequency`: leg structure used by quotes |
| `uf.py` | UF (`CLF`) mechanics: CPI reajuste, `uf_rate_data(levels)` |
| `volatility_surface.py` | FX volatility surface: two-step interpolation (linear, monotone cubic, vanna-volga, SVI) or eSSVI |

## Indexes and histories

An index is a definition: name, currency, calendar and spot lag. Two indexes are
equal when their names are. Fixings live in a history, stored in
`Market.indexes_history` under the index name.

- Rate indexes publish `Rate`s. `spot_overnight_rate(t)` is today's fixing.
- Price indexes (ICP) publish levels, and accrual is the ratio of two levels.
  `rate_convention` (linear Act/360 by default) is the convention of any rate
  implied from two levels.

## Point-in-time histories

`MarketHistory.from_markets(markets, quotes=None)` accepts dated closes and
optional instrument quotes. Use `history.get_market(t)` to recover a pricing
market including the fixings known by that close. Corrections enter on the
first snapshot containing them. Supply actual vintages if data are revised.
The cutoff permits already published UF levels up to `last_known_uf_date(t)`.

Use `view = history.as_of(t)` **before** extracting series in a backtest.
This applies the observation cutoff even to a later revision of an old fixing.
`view.get_index_history(index)`, `view.get_fx_history(pair)`, `view.quotes_history`
and `view.get_volatility_surface_history(pair)` give the corresponding series.
The optional keyword `Market(t, history=view)` supplies fixings to a new market
before bootstrapping. The original constructor still accepts direct histories.

Use `view.get_curve_history(sofr)` for projection or
`view.get_curve_history(Currency.USD, icp)` for USD discounting under ICP.
`CurveHistory` computes discount factors, continuously compounded zero and
forward rates, changes, spread histories on common dates and PCA of changes.
Rows follow sorted close dates. Columns follow the supplied tenors. Numbers
are Act/365 years rounded to days, strings like `"3M"` are unadjusted and
`Term` applies its own convention. See the [calibration example](../calibration/README.md).

## Curves in the market

`Market.curves` maps a key to a curve (see `fintoolsom.rates`); the key gives the
curve its role. An `Index` key projects that index, and the risk-free index's curve
also discounts its currency. A `Currency` key discounts that currency under the
market's `risk_free_index`.

```python
market = Market(t, risk_free_index=icp, curves={icp: icp_curve, sofr: sofr_curve})
market.set_curve(Currency.USD, usd_curve)    # USD discounting under ICP
market.get_index_curve(sofr)                 # curves[sofr]
market.get_discount_curve(Currency.USD)      # curves[Currency.USD]
market.get_discount_curve(Currency.CLP)      # curves[icp]: the risk-free index's own currency
market.get_accrual(sofr, start, end)         # SOFR projected over [start, end]: wf - 1
market.get_dfs(Currency.CLP, dates, collateral=sofr)  # CLP_ICP * SOFR / USD_ICP
```

- Without collateral, `get_dfs` reads one discount curve. With collateral in the
  flows' currency, it reads the collateral index curve. With collateral in another
  currency, it reads three curves.
- A market has one numeraire, its `risk_free_index`. The risk-free index's currency
  is not a key: it discounts on the index's curve, so `set_curve(Currency.CLP, ...)`
  under ICP raises a `ValueError`.
- `set_curve` rejects values that are not a `Curve` and keys that are neither an
  `Index` nor a `Currency`. Every curve must have `curve.curve_date == market.t`,
  including curves supplied to the constructor. To roll an earlier curve forward,
  use `market.set_curve(key, curve.get_aged_curve(market.t))` where supported.

## Deterministic carry

`market.age(u)` returns a new pricing market at a later date using only the
original close. The roll date must precede every curve's last date. The result
is detached from any `MarketHistory` view. Treat the added fixings as scenario
values when preparing historical calibration samples.

```python
future = market.age(u)
sofr_fixing = future.get_index("SOFR").get_rate(u)  # u is a US business day
icp_level = future.get_index("ICP").get_value(u)
cash = future.get_cash_fx_rate(usdclp)
spot = future.get_fx_rate(u, usdclp)
```

- Each curve is exposed through the `Curve` interface. At maturity `T` the
  new discount factor is `DF(t, T) / DF(t, u)`. This keeps the original
  interpolation between knots, including for cubic splines.
- Projection curves are keyed by index. Histories are keyed by name.
  Aging fills missing SOFR fixings through `u` from each business day to
  the next, using SOFR's own curve and day count. The fixing covers any
  intervening holidays. Existing fixings take priority. Term rates use
  the spot lag and full index tenor. Unlinked histories and named rates
  are copied unchanged.
- ICP levels grow by the inverse of their index DF. A registered level
  history needs a level at the original close. With only an index curve,
  the generated history starts at 100 for ratio-based accrual.
- Cash FX at `u` equals today's forward for `u`. Quoted spot at `u` equals
  today's forward for the pair's spot settlement date at `u`. Both quote
  directions and intermediate dates are populated. Loaded UF levels are
  preserved, then the funding ratio projects the remaining dates through
  `u`. Aging assumes no new CPI surprise. A spot without both funding
  curves retains its history and generates a warning.
- FX volatility uses a forward-variance convention at each quoted delta.
  For each surviving expiry, subtract the elapsed total variance and divide
  by remaining time before taking the square root. The rolled foreign
  curve determines the delta-to-strike conversion. Nonpositive remaining
  variance raises an error. Once all expiries pass, the last original smile
  is held flat across tenors.

See the [portfolio notebook](../../../dev_data/portfolio_valuation.ipynb)
for a worked example of accrual and repricing.

## FX spot lag

A pair's `spot_lag` is its market convention: business days from the trade date to
the value date of a spot deal, on the joint calendar of both currencies.
`pair.get_spot_date(trade_date)` applies it.

| Pair | `spot_lag` |
| --- | --- |
| CLF/CLP | 0 |
| USD/CLP, USD/CAD | 1 |
| EUR/USD, GBP/USD, USD/JPY | 2 |
| any other pair (`DEFAULT_FX_SPOT_LAG`) | 2 |

The lag is looked up in `FX_SPOT_LAGS`, keyed by the two currencies in either order,
so `CLP/USD` is T+1 too; add or change an entry to set another convention. It is not
a dataclass field, so pairs stay equal and hash by their name. FX forward quotes
(`ForwardPriceQuote`, `ForwardPointsQuote`) default `spot_lag` to the pair's.

For a traded pair, let `S = market.get_fx_rate(t, pair).value` be the quoted
spot settling on `s = pair.get_spot_date(t)`. Forward points are added to `S`.
The cash rate for immediate delivery is
`market.get_cash_fx_rate(pair).value = S * df_quote(s) / df_base(s)`.
Present values are converted at this cash rate. A nonzero lag requires both
funding curves. For a future value date `d`, the projected rate is
`cash * df_base(d) / df_quote(d)`, so delivery on `s` recovers `S`.
A quote's explicit `spot_lag` changes its schedule only.

## UF

The UF is the currency `CLF`, quoted against CLP as FX.
Use `fintoolsom.dates.last_known_uf_date(t)` for the publication cutoff.
Levels published ahead of
time (up to the 9th of next month once CPI is out) are read as they are.
`Market.get_fx_known_until` reports how far they go, and later dates are projected
from the CLF and CLP curves.

## Quotes

Every quote builds its instrument with `get_instrument()`. FX-dependent quotes
(FX forwards, cross-currency swaps) take the market:
`get_instrument(market)`. Swap quotes carry `collateral_index`, the CSA under which
they are valued.
