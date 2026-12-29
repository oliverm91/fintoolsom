"""Build a CLP/USD market for each daily snapshot in the calibration history."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date
import os
import warnings

from dev_data.bloomberg import BloombergHistory
from fintoolsom.curve_builder import RedundantQuoteWarning, build_curves
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    OvernightInterestPriceHistory,
    OvernightRateHistory,
)
from fintoolsom.rates import PillarCurve, Rate, SOFR_CONVENTION
from market_checks.build_quotes import ICP, SOFR


def _strip_precalc(curve):
    """Drop the dense daily DF cache to keep historical curves lean in RAM/IPC."""
    if isinstance(curve, PillarCurve) and curve.precalculate:
        return PillarCurve(
            curve.curve_date,
            curve.knot_dates,
            curve.forward_rates,
            curve.interpolation_method,
            curve.spot_rate,
            precalculate=False,
        )
    return curve


def _build_chunk(args):
    """Build a chronological chunk of daily markets in a worker process."""
    chunk_items, icp_by_day, rows_subset = args
    usdclp = CurrencyPair(Currency.USD, Currency.CLP)
    ufclp = CurrencyPair(Currency.CLF, Currency.CLP)
    out = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=RedundantQuoteWarning,
        )
        for day, quotes in chunk_items:
            sofr_val, usdclp_val, uf_levels = rows_subset[day]
            sofr = Rate(SOFR_CONVENTION, sofr_val)
            market = Market(day, risk_free_index=ICP)
            market.add_index(OvernightInterestPriceHistory(ICP, {day: icp_by_day[day]}))
            market.add_index(OvernightRateHistory(SOFR, {day: sofr}))
            market.add_fx_rate(day, FX_Rate(usdclp, usdclp_val))
            for d, value in uf_levels.items():
                market.add_fx_rate(d, FX_Rate(ufclp, value))
            build_curves(quotes, market)
            for k in list(market.curves):
                market.curves[k] = _strip_precalc(market.curves[k])
            out.append((day, market))
    return out


def build_markets(
    *,
    max_workers: int | None = None,
    full_icp_history: bool = True,
    bloomberg: BloombergHistory | None = None,
    dates: tuple[date, ...] | None = None,
) -> dict[date, Market]:
    """Bootstrap historical markets from Bloomberg for all or selected dates.

    Uses a process pool when ``max_workers != 1`` and multiple dates are built,
    falling back seamlessly to sequential execution if multiprocessing is
    unavailable. Set ``full_icp_history=False`` when feeding directly into
    :class:`MarketHistory` (which merges daily ICP levels chronologically).
    """
    if bloomberg is None:
        bloomberg = BloombergHistory()
    selected = bloomberg.dates if dates is None else sorted(set(dates))
    if missing := set(selected).difference(bloomberg.dates):
        raise ValueError(f"Incomplete Bloomberg market dates: {sorted(missing)}")
    icp_by_day = {
        day: row["CLICP Index"]
        for day, row in bloomberg.rows.items()
        if "CLICP Index" in row
    }
    items = [(day, bloomberg.quotes(day)) for day in selected]
    rows_slim = {
        day: (
            bloomberg.rows[day]["SOFRRATE Index"] / 100,
            bloomberg.rows[day]["USDCLP Curncy"],
            bloomberg.known_uf(day),
        )
        for day in selected
    }

    n_workers = (
        min(os.cpu_count() or 1, 8) if max_workers is None else max(1, int(max_workers))
    )
    markets: dict[date, Market] = {}
    if n_workers > 1 and len(items) >= 32:
        n_chunks = min(n_workers * 2, len(items))
        chunk_size = (len(items) + n_chunks - 1) // n_chunks
        tasks = []
        for start in range(0, len(items), chunk_size):
            sub = items[start : start + chunk_size]
            sub_days = {d for d, _ in sub}
            tasks.append(
                (
                    sub,
                    {d: icp_by_day[d] for d in sub_days},
                    {d: rows_slim[d] for d in sub_days},
                )
            )
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for chunk_out in pool.map(_build_chunk, tasks):
                    for day, m in chunk_out:
                        markets[day] = m
        except (OSError, PermissionError):
            markets.clear()

    if not markets:
        for day, m in _build_chunk((items, icp_by_day, rows_slim)):
            markets[day] = m

    if full_icp_history:
        running_icp: dict[date, float] = {}
        for day in sorted(icp_by_day):
            running_icp[day] = icp_by_day[day]
            if day in markets:
                markets[day].add_index(
                    OvernightInterestPriceHistory(ICP, running_icp.copy())
                )

    return dict(sorted(markets.items()))
