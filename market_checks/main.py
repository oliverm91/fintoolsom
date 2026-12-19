import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from market_checks.build_quotes import ICP, QUOTE_DATE, SOFR, build_quotes
from fintoolsom.curve_builder import build_curves
from fintoolsom.market import IRSQuote, CrossCurrencyFloatFloatQuote, ForwardPointsQuote
from fintoolsom.market import Currency, CurrencyPair, Market
from fintoolsom.rates import Rate, RateConvention, LinearInterestConvention
from fintoolsom.market.currencies import FX_RateData, FX_Rate
from fintoolsom.market.index_history import (
    OvernightRateHistory,
    OvernightInterestPriceHistory,
)

t = QUOTE_DATE
quotes = build_quotes(t)

print(f"Total quotes loaded: {len(quotes)}\n")

by_type: dict[str, list] = {}
for q in quotes:
    name = type(q).__name__
    by_type.setdefault(name, []).append(q)

for type_name, qs in by_type.items():
    print(f"--- {type_name} ({len(qs)}) ---")
    for q in qs:
        if isinstance(q, IRSQuote):
            print(
                f"  {q.term}  rate={q.fixed_leg.rate.rate:.4%}  collateral={q.collateral_index}"
            )
        elif isinstance(q, CrossCurrencyFloatFloatQuote):
            spread = q.pay_leg.spread.rate if q.pay_leg.spread else 0.0
            print(
                f"  {q.term}  spread={spread:.1f}bps  collateral={q.collateral_index}"
            )
        elif isinstance(q, ForwardPointsQuote):
            print(f"  {q.term}  points={q.value}")
    print()

usd, clp = Currency.USD, Currency.CLP
sofr, icp = SOFR, ICP

sofr_data = OvernightRateHistory(
    sofr,
    {
        t: Rate(
            RateConvention(
                interest_convention=LinearInterestConvention, time_fraction_base=360
            ),
            5.25 / 100,
        )
    },
)
icp_data = OvernightInterestPriceHistory(icp, {t: 100.0})
cp = CurrencyPair(usd, clp)

fx_rate_data = FX_RateData(cp, {t: FX_Rate(cp, 900)})
market = Market(
    t,
    fx_history={cp: fx_rate_data},
    indexes_history={"SOFR": sofr_data, "ICP": icp_data},
    risk_free_index=icp,
)
build_curves(quotes, market)
