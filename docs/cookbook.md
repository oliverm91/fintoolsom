# Cookbook

Start with a price you need to explain, a trade to hedge or a market to calibrate. Each walkthrough combines the contract terms, runnable Python and a check on the answer.

## New to fintoolsom?

[Your first valuation →](start.md) Take a Chilean Treasury bond from a dealer's yield of 5.1919% to a peso settlement amount. Recover the yield from the ticket and measure the effect of one more basis point.

## Pick a question

| Question | Worked calculation |
|---|---|
| What happens when a payment falls on a holiday? | [Roll dates and generate a schedule](recipes/foundations.md) |
| Does a monthly CLP rate compare directly with an annual UF rate? | [Convert rates and discount deposits](recipes/foundations.md#convert-a-rate-without-changing-value) |
| Should my curve hit the quotes exactly? | [Interpolate discount factors and fit a smooth model](recipes/foundations.md#recover-discount-factors-from-a-curve) |
| Why do two Chilean bonds with similar prices settle for different amounts? | [Compare BTP and BTU cash amounts](recipes/bonds.md) |
| Why does a dirty price of 100.5 produce a PV of 60.3? | [Value an amortizing note](recipes/bonds.md#go-from-clean-price-to-yield-and-back) |
| How do I calibrate three curves from scratch? | [Build a CLP/USD market](recipes/market.md) |
| How do I check a swap, forward, NDF or option price? | [Reprice trades and shock a curve](recipes/market.md#reprice-a-swap-and-shock-the-curve) |
| How many pesos can I lock in for future dollars? | [Lock in the peso proceeds on a USD receivable](recipes/hedging.md#how-much-clp-can-you-lock-in) |
| What yield would a USD bond pay after hedging it into CLP? | [Hedge each payment and recover the z-spread](recipes/hedging.md#hedge-the-payments-of-a-five-year-bullet) |
| Why can a floating note have a small DV01 and significant margin risk? | [Separate projection, discount and spread risk](recipes/hedging.md#invert-a-floating-rate-discount-margin) |
| How do I calibrate a short-rate model and simulate correlated curves and FX? | [Calibrate and run a joint Monte Carlo simulation](recipes/simulation_xva.md) |
| How does a CSA affect exposure, credit and funding costs? | [Compute exposure profiles and bilateral xVA](recipes/simulation_xva.md#compute-exposure-profiles-and-bilateral-xva) |
| How do full substitution and top-ups affect FVA and CollVA? | [Compare cash and bond collateral](recipes/simulation_xva.md#compare-cash-and-bond-collateral) |
| How do I value a Repo or Pacto and measure cross-asset DV01, FX delta and CS01? | [Portfolio sensitivities, Repos and Pactos](recipes/portfolio_risk.md) |
| How does clearing trades at a CCP change CVA, MVA, DFVA and capital? | [Model native CCP clearing and novation impact](recipes/portfolio_risk.md#model-native-ccp-clearing-dfva-qccp-capital-and-novation-impact) |

## Run a notebook

Follow the [installation steps](start.md#install). Download the notebook at the top of any chapter and select the checkout's `.venv` Python kernel in a Jupyter-compatible editor. Run the cells in order. The USD hedge notebook reads the repository's dated quote snapshot, so save it inside the checkout.

```{toctree}
:hidden:
:maxdepth: 2

start
recipes/foundations
recipes/bonds
recipes/market
recipes/hedging
recipes/simulation_xva
recipes/portfolio_risk
```
