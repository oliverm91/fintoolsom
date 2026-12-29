"""Market snapshot loader for the QuantLib comparison suite.

Reuses the synthetic/perturbed market closing snapshot in ``dev_data/data-fake.csv``
(default 2026-12-24, which preserves USDCLP, UF, and ICP while altering Bloomberg
OTC quotes) together with the synthetic rate volatility cubes from
``dev_data/synthetic_vols.py``. Falls back cleanly to ``market_checks/quotes.json``
if ``dev_data/data-fake.csv`` is not present.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import sys
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fintoolsom.curve_builder import RedundantQuoteWarning, build_curves
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    OvernightInterestPriceHistory,
    OvernightRateHistory,
)
from fintoolsom.market.currencies import FX_RateData
from fintoolsom.rates import Rate, SOFR_CONVENTION
from market_checks.build_quotes import ICP, SOFR, build_quotes as build_check_quotes

USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
UFCLP = CurrencyPair(Currency.CLF, Currency.CLP)
DEFAULT_CLOSE = date(2026, 12, 24)


@dataclass
class MarketSnapshot:
    """Bundled market snapshot used across comparison notebooks."""

    as_of: date
    source: str
    market: Market
    quotes: list
    raw_row: dict[str, float]
    vols: dict[str, object]
    known_uf: dict[date, float]


def load_market_snapshot(
    as_of: date = DEFAULT_CLOSE,
    *,
    attach_vols: bool = True,
) -> MarketSnapshot:
    """Load a complete Market + raw quotes snapshot from dev_data/data-fake.csv (or fallback)."""
    data_csv = REPO_ROOT / "dev_data" / "data-fake.csv"
    if data_csv.exists():
        from dev_data.bloomberg import BloombergHistory
        from dev_data.build_markets import build_markets
        from dev_data.synthetic_vols import attach_synthetic_vols

        bbg = BloombergHistory(data_csv)
        if as_of not in bbg.dates:
            as_of = bbg.dates[-1]
        quotes = bbg.quotes(as_of)
        market = build_markets(bloomberg=bbg, dates=(as_of,), max_workers=1)[as_of]
        raw_row = dict(bbg.rows[as_of])
        known_uf = bbg.known_uf(as_of)
        vols: dict[str, object] = {}
        if attach_vols:
            fx_surface = bbg.fx_vol_surface(market)
            vols = attach_synthetic_vols(
                market, ICP, SOFR, USDCLP, fx_surface=fx_surface
            )
        return MarketSnapshot(
            as_of=as_of,
            source="dev_data/data-fake.csv (synthetic/perturbed market data)",
            market=market,
            quotes=quotes,
            raw_row=raw_row,
            vols=vols,
            known_uf=known_uf,
        )

    # Fallback: market_checks/quotes.json (always committed to git)
    from dev_data.synthetic_vols import attach_synthetic_vols
    from market_checks.build_quotes import QUOTE_DATE

    day = QUOTE_DATE
    quotes = build_check_quotes(day)
    market = Market(
        day,
        fx_history={USDCLP: FX_RateData(USDCLP, {day: FX_Rate(USDCLP, 900.0)})},
        indexes_history={
            "SOFR": OvernightRateHistory(SOFR, {day: Rate(SOFR_CONVENTION, 0.0525)}),
            "ICP": OvernightInterestPriceHistory(ICP, {day: 100.0}),
        },
        risk_free_index=ICP,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RedundantQuoteWarning)
        build_curves(quotes, market)
    vols = attach_synthetic_vols(market, ICP, SOFR, USDCLP) if attach_vols else {}
    return MarketSnapshot(
        as_of=day,
        source="market_checks/quotes.json (fallback)",
        market=market,
        quotes=quotes,
        raw_row={"USDCLP Curncy": 900.0, "SOFRRATE Index": 5.25, "CLICP Index": 100.0},
        vols=vols,
        known_uf={},
    )
