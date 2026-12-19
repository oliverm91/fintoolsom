# Cookbook

Twenty worked examples in four notebooks. Start with a question below. Within each notebook run the cells in order, as later calculations reuse earlier results.

| I want to… | Notebook | Inputs |
|---|---|---|
| Roll payments, convert rates, price deposits or fit a term structure | [01–05 · Dates, rates and curves](recipes/foundations.md) | Six discount factors |
| Settle a Chilean bond, invert a price, measure risk or bootstrap a curve | [06–09 · From coupon to settlement](recipes/bonds.md) | Two coupon schedules |
| Calibrate a market, shock a swap, price an NDF or check option parity | [10–14 · Curves, swaps and FX](recipes/market.md) | Nine synthetic quotes |
| Reprice a basis swap, hedge USD cash flows or value a floating note | [15–20 · A USD bond in CLP](recipes/hedging.md) | 73 repository quotes |

## Run the examples locally

Follow the [installation instructions](start.md#install). Download a notebook from its chapter, open it in a Jupyter-compatible editor and select the checkout's `.venv` Python kernel. Save the last notebook inside the checkout so it can find `notebooks/quotes.json`.

Each cell tests at least one calculation. The examples include outputs from the documentation build. The dated quotes illustrate a scenario and do not represent live prices.

## Find a calculation

```{toctree}
:maxdepth: 2

recipes/foundations
recipes/bonds
recipes/market
recipes/hedging
```
