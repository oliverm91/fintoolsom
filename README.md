# fintoolsom

[![PyPI version](https://img.shields.io/pypi/v/fintoolsom.svg)](https://pypi.org/project/fintoolsom/)
[![CI](https://github.com/oliverm91/fintoolsom/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverm91/fintoolsom/actions/workflows/ci.yml)
[![Lint](https://github.com/oliverm91/fintoolsom/actions/workflows/lint.yml/badge.svg)](https://github.com/oliverm91/fintoolsom/actions/workflows/lint.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/fintoolsom.svg)](https://pypi.org/project/fintoolsom/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

Financial calculations in pure Python, specialised in the Chilean market (ICP, UF,
CLP/USD cross-currency): dates and calendars, rates and curves, curve
bootstrapping, CSA-aware derivatives and rate options valuation, Chilean and
international bonds, stochastic models, calibration, Monte Carlo simulation and
portfolio/xVA risk. Meant for personal use.

## Documentation

[Read the manual](https://oliverm91.github.io/fintoolsom/) or
[preview it locally](docs/README.md). Start with [a Chilean Treasury bond valuation](docs/start.md)
and explore [20 runnable examples](docs/cookbook.md), including the
[USD-to-CLP bond hedge](docs/recipes/hedging.md). The site also includes
financial methodology, a bilingual glossary and a searchable Python API.

### Notebooks

- [Portfolio valuation notebook](dev_data/portfolio_valuation.ipynb):
  deterministic carry (`Market.age`), calibration, Monte Carlo simulation and
  interactive valuation/risk panels for a 380-trade portfolio (see
  [`dev_data/README.md`](dev_data/README.md) for setup and data notes).
- [xVA notebook](dev_data/xva_portfolio.ipynb): calibrates the models, prices
  500 derivatives and computes CVA, DVA, FVA, MVA and KVA across ten clients,
  including a standalone vs. netting-set swap comparison.
- [QuantLib & ORE comparison suite](quantlib-comparison/README.md): benchmarks
  `fintoolsom` against QuantLib and Open Source Risk Engine (ORE) from day counts
  and international bonds up to curves, derivatives, Nelson-Siegel-Svensson,
  stochastic models, Monte Carlo exposure/xVA scenarios and portfolio risk.
  [Notebook 06](quantlib-comparison/06_montecarlo_valuation_scenarios.ipynb)
  checks bond forwards and prices, then compares funding costs and benefits
  across 12 CSA scenarios using an independent calculation on QuantLib paths.
  [Notebook 07](quantlib-comparison/07_risk_sensitivities_ccp_ore.ipynb)
  benchmarks parallel/key-rate DV01, FX delta, CS01, vega, `Repo`/`Pacto`
  financing and native CCP multilateral netting against ORE 1.8.

## Packages

| Package | Contents |
|---|---|
| [`dates`](src/fintoolsom/dates/README.md) | Calendars, holiday rules, business-day adjustments, day counts, tenors, schedules |
| [`rates`](src/fintoolsom/rates/README.md) | `Rate` and conventions; `PillarCurve` (forwards between dates), whose `Market` key gives its role |
| [`market`](src/fintoolsom/market/README.md) | Currencies, FX, indexes and fixings, the UF, quotes, FX and rate volatility surfaces, `Market`, point-in-time histories and deterministic carry |
| [`curve_builder`](src/fintoolsom/curve_builder/README.md) | `build_curves`: bootstraps every index and discount curve from quotes |
| [`derivatives`](src/fintoolsom/derivatives/README.md) | FX forwards and NDFs, swaps (IRS, OIS, basis, cross-currency, UF), FX options, rate options (caps/floors, collars, swaptions); `Calculator` |
| [`fixedIncome`](src/fintoolsom/fixedIncome/README.md) | Bonds (`CLBond`, `InternationalBond`), deposits, secured financing (`Repo`, `Pacto`), `get_irr` |
| [`models`](src/fintoolsom/models/README.md) | Nelson-Siegel-Svensson, short rates, FX, inflation and SABR |
| [`calibration`, `risk_factors`, `simulation`](src/fintoolsom/calibration/README.md) | Historical, market and hybrid fits, derived curves and joint market scenarios |
| [`portfolio`, `credit`, `risk`](src/fintoolsom/portfolio/README.md) | Trade lineage, scenario valuation, bond spreads and defaults, netting, collateral, native `CCP` clearing, [CVA, DVA, FVA, CollVA, MVA, DFVA and KVA](src/fintoolsom/portfolio/README.md#funding-margin-and-capital), portfolio sensitivities (DV01, KRD, FX delta, CS01, JTD, vega), VaR/ES attribution and stress scenarios |

## Quick start

### International bonds

[`InternationalBond.valuate`](src/fintoolsom/fixedIncome/README.md#internationalbond)
accepts a clean price, dirty price, yield, present value or settlement amount.
It returns all five plus accrued interest. See the [rate conventions](src/fintoolsom/rates/README.md)
for preset yields, deposit conventions and the migration to immutable rates.

[Floating and mixed bonds](src/fintoolsom/fixedIncome/README.md#floating-and-mixed-bonds)
use the same [cash flow projections](src/fintoolsom/cashflows/README.md) as swaps.
They also support discount margins and `get_risk` for separate projection,
discount and margin sensitivities.

Use [`Bond.get_swapped_yield`](src/fintoolsom/fixedIncome/README.md#fx-hedged-yield)
for the yield of fixed-rate bonds hedged into another currency via cross-currency
swaps or FX forwards.

### Chilean bonds

A `CLBond` is its coupon table on base 100 ([`fixedIncome`](src/fintoolsom/fixedIncome/README.md)).
BTP0470930: CLP bullet issued 2018-03-01, 25 semi-annual coupons of 2.35.

```python
from datetime import date
from dateutil.relativedelta import relativedelta
from fintoolsom.dates import ThirtyE360
from fintoolsom.fixedIncome import CLBond, Coupon, Coupons
from fintoolsom.rates import Linear, Rate, RateConvention

accrual = RateConvention(Linear(), ThirtyE360())
issue = date(2018, 3, 1)
ends = [issue + relativedelta(months=6 * (i + 1)) for i in range(25)]
coupons = Coupons([
    Coupon(100.0 if end == ends[-1] else 0.0, 2.35, 100.0, start, end, accrual.copy())
    for start, end in zip([issue, *ends[:-1]], ends)
])
bond = CLBond(coupons, currency="clp", notional=380_000_000)

t, irr = date(2024, 7, 8), Rate(RateConvention(), 0.06)  # IRR: compounded Act/365
bond.get_price(t, irr)                     # (93.8945, 101.6537): price and par value, in %
bond.get_amount_value(t, irr)              # 362_699_638 CLP to pay
bond.get_duration_from_rate(t, irr), bond.get_dv01(t, irr)    # 5.29 years, -192_012 CLP per bp
bond.get_irr_from_amount(t, 360_000_000)   # Rate of 6.1498%
```

### Derivatives

A market with given curves (curve building is also included, detailed [below](#curve-building)).
ICP is the risk-free index: CLP discounts on the `icp` curve, USD on the `Currency.USD` one
([`market`](src/fintoolsom/market/README.md), [`rates`](src/fintoolsom/rates/README.md)).

```python
from datetime import date
from fintoolsom.market import Currency, CurrencyPair, Market, OvernightInterestPriceIndex, OvernightRateIndex
from fintoolsom.market.currencies import FX_Rate, FX_RateData
from fintoolsom.rates import InterpolationMethod, PillarCurve, Rate, RateConvention

t, y1, y5, y30 = date(2024, 7, 8), date(2025, 7, 8), date(2029, 7, 9), date(2054, 7, 8)
icp = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
sofr = OvernightRateIndex("SOFR", currency=Currency.USD)
usdclp = CurrencyPair(Currency.USD, Currency.CLP)
knots, pc = [t, y1, y5, y30], InterpolationMethod.PiecewiseConstant
market = Market(
    t,
    risk_free_index=icp,
    fx_history={usdclp: FX_RateData(usdclp, {t: FX_Rate(usdclp, 930.0)})},
    curves={  # the key gives each curve its role
        icp: PillarCurve(t, knots, [0.055, 0.050, 0.052], pc),           # projects ICP, discounts CLP
        sofr: PillarCurve(t, knots, [0.050, 0.042, 0.044], pc),          # projects SOFR
        Currency.USD: PillarCurve(t, knots, [0.049, 0.0415, 0.0454], pc),  # USD under ICP
    },
)
```

#### Swaps

Legs come from `swaps.builders`; each swap carries its CSA ([`derivatives`](src/fintoolsom/derivatives/README.md)).

```python
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.derivatives import Calculator
from fintoolsom.derivatives.swaps import LegSide, Swap, builders

cl, us = ModifiedFollowingConvention("CL"), ModifiedFollowingConvention("US")
clp_leg_descriptor = dict(notional=1e9, start_date=icp.calendar.add_business_days(t, 2),
                          term=Term(5, TermUnit.Y, cl), frequency="SEMIANNUAL", adj_convention=cl)
icp_irs = Swap(  # receive 5.3% vs ICP, ICP CSA
    receive_leg=builders.fixed_leg(rate=Rate(RateConvention(), 0.053), currency=Currency.CLP, **clp_leg_descriptor),
    pay_leg=builders.overnight_leg(index=icp, **clp_leg_descriptor),
    collateral_index=icp,
)
Calculator.valuate(icp_irs, market, Currency.CLP)                            # 2_428_464 CLP
Calculator.get_leg_dv01(icp_irs, LegSide.RECEIVE, market, Currency.CLP)      # -448_305 CLP per bp

usd_leg_descriptor = dict(notional=1e6, start_date=sofr.calendar.add_business_days(t, 2),
                          term=Term(2, TermUnit.Y, us), frequency="ANNUAL", adj_convention=us)
sofr_ois = Swap(  # receive SOFR vs 4.4%, SOFR CSA: discounted on the SOFR curve
    receive_leg=builders.overnight_leg(index=sofr, **usd_leg_descriptor),
    pay_leg=builders.fixed_leg(rate=Rate(RateConvention(), 0.044), currency=Currency.USD, **usd_leg_descriptor),
    collateral_index=sofr,
)
Calculator.valuate(sofr_ois, market, Currency.USD)   # 5_863 USD
Calculator.valuate(sofr_ois, market, Currency.CLP)   # 5_452_449 CLP, converted at cash FX
```

#### Forwards

```python
from fintoolsom.derivatives import NDF, Forward
fwd = Forward(1e6, 935.0, date(2025, 1, 8), is_buy=True, currency_pair=usdclp)  # buy 1M USD at 935
ndf = NDF(1e6, 935.0, date(2025, 1, 10), is_buy=True, currency_pair=usdclp, fixing_date=date(2025, 1, 8))
Calculator.valuate(fwd, market, Currency.CLP)   # -2_138_035 CLP: the fair forward is 932.80
Calculator.valuate(ndf, market, Currency.USD)   # -2_298 USD
```

## Curve building

`build_curves` fills `market.curves` so every quote that sets a pillar reprices to zero: IRS/OIS,
basis, cross-currency swaps and FX forwards ([`curve_builder`](src/fintoolsom/curve_builder/README.md)).

```python
from fintoolsom.curve_builder import build_curves
from fintoolsom.market import FixedLegSpec, FloatingLegSpec, IRSQuote, PaymentFrequency, QuotedSide

def clp_ois(years: int, rate: float) -> IRSQuote:
    leg = dict(currency=Currency.CLP, payment_frequency=PaymentFrequency.SEMIANNUAL, adj_convention=cl)
    return IRSQuote(
        quoted_side=QuotedSide.RECEIVE, term=Term(years, TermUnit.Y, cl), quote_date=t, collateral_index=icp,
        fixed_leg=FixedLegSpec(**leg, rate=Rate(RateConvention(), rate)),
        floating_leg=FloatingLegSpec(**leg, index=icp, spread=Rate(icp.rate_convention, 0.0)),
    )

quotes = [clp_ois(y, r) for y, r in [(1, 0.055), (2, 0.054), (5, 0.053), (10, 0.054)]]
built = Market(t, risk_free_index=icp)
build_curves(quotes, built)        # built.curves == {icp: PillarCurve with 4 forward segments}
max(abs(Calculator.valuate(q.get_instrument(), built, Currency.CLP)) for q in quotes)  # ~1e-13
built.get_index_curve(icp).get_forward_rate(date(2029, 7, 10), date(2034, 7, 10))    # 5y5y forward
```

Quotes that add no pillar are reported in a `RedundantQuoteWarning`. `market_checks/main.py`
builds ICP, SOFR and USD curves from a full set of real 2026-06-29 quotes.

## Design notes

- **Curves.** One curve class, `PillarCurve`; its `Market.curves` key (`Index` or `Currency`) says what it projects or discounts.
- **CSA collateral.** A swap's collateral index determines clean discounting.
  Use `CSA.eligible_collateral` to measure incremental CollVA when a party can
  deliver cash or bonds. The [Monte Carlo example](docs/recipes/simulation_xva.md#compare-cash-and-bond-collateral)
  compares full substitution and new postings with thresholds, minimum
  transfers and separate CSA and repo haircuts.

## Install

Use `uv add fintoolsom` for the published package or `uv sync --locked` in a source checkout.
Python 3.11 or later. Dependencies: numpy, scipy, holidays, python-dateutil.

## Development

- Install dependencies with [uv](https://docs.astral.sh/uv/), dev tools included: `uv sync`
- Run the test suite: `uv run pytest`
- Lint and format check: `uv run ruff check .` and `uv run ruff format --check .`
- Commits follow Conventional Commits; `CHANGELOG.md` is generated by commitizen.
