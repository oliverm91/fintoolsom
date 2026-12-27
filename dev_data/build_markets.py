"""Build a CLP/USD market for each daily snapshot in the calibration history."""

import csv
import warnings
from datetime import date
from pathlib import Path

from dev_data.build_quotes import build_quotes
from fintoolsom.curve_builder import RedundantQuoteWarning, build_curves
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    OvernightInterestPriceHistory,
    OvernightRateHistory,
)
from fintoolsom.rates import SOFR_CONVENTION, Rate
from market_checks.build_quotes import ICP, SOFR

OBSERVATIONS = Path(__file__).with_name("observations.csv")


def build_markets() -> dict[date, Market]:
    """Bootstrap ICP, SOFR and USD under ICP for every quote date, in order."""
    with OBSERVATIONS.open(encoding="utf-8", newline="") as source:
        rows = {date.fromisoformat(row["date"]): row for row in csv.DictReader(source)}

    usdclp = CurrencyPair(Currency.USD, Currency.CLP)
    ufclp = CurrencyPair(Currency.CLF, Currency.CLP)
    icp_levels: dict[date, float] = {}
    markets: dict[date, Market] = {}

    for day, quotes in build_quotes().items():
        row = rows[day]
        icp_levels[day] = float(row["icp_proxy"])
        sofr_date = date.fromisoformat(row["sofr_input_date"])
        sofr = Rate(SOFR_CONVENTION, float(rows[sofr_date]["sofr"]))

        market = Market(day, risk_free_index=ICP)
        market.add_index(OvernightInterestPriceHistory(ICP, icp_levels.copy()))
        market.add_index(OvernightRateHistory(SOFR, {day: sofr}))
        market.add_fx_rate(day, FX_Rate(usdclp, float(row["usdclp"])))
        market.add_fx_rate(day, FX_Rate(ufclp, float(row["uf"])))

        # The forwards already pin the five short XCCY pillars in each snapshot.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"5 quote\(s\) own no pillar",
                category=RedundantQuoteWarning,
            )
            build_curves(quotes, market)
        markets[day] = market

    return markets
