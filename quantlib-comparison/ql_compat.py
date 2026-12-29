"""Shared adapters and comparison utilities between fintoolsom and QuantLib."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence
import sys

import numpy as np
import pandas as pd
import QuantLib as ql

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fintoolsom.dates import (
    Actual360,
    Actual365,
    Actual36525,
    ActualActualICMA,
    ActualActualISDA,
    NL365,
    Thirty360BondBasis,
    Thirty360US,
    ThirtyE360,
    ThirtyE360ISDA,
    TimeFraction,
)
from fintoolsom.rates import Compounded, Continuous, Curve, Linear, RateConvention


def to_ql_date(d: date) -> ql.Date:
    """Convert Python datetime.date to QuantLib.Date."""
    return ql.Date(d.day, d.month, d.year)


def from_ql_date(d: ql.Date) -> date:
    """Convert QuantLib.Date to Python datetime.date."""
    return date(d.year(), d.month(), d.dayOfMonth())


def set_eval_date(d: date) -> ql.Date:
    """Set QuantLib global evaluation date and return it."""
    qd = to_ql_date(d)
    ql.Settings.instance().evaluationDate = qd
    return qd


def to_ql_calendar(code: str | None) -> ql.Calendar:
    """Map calendar code strings to QuantLib calendars."""
    if code is None or code.upper() in ("NULL", "NONE", ""):
        return ql.NullCalendar()
    c = code.upper()
    if c == "US":
        return ql.UnitedStates(ql.UnitedStates.FederalReserve)
    if c in ("US_GOV", "USGS"):
        return ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    if c == "CL":
        return ql.Chile(ql.Chile.SSE)
    if c in ("US+CL", "CL+US", "USDCLP"):
        return ql.JointCalendar(
            ql.UnitedStates(ql.UnitedStates.FederalReserve),
            ql.Chile(ql.Chile.SSE),
        )
    if c == "TARGET":
        return ql.TARGET()
    if c == "UK":
        return ql.UnitedKingdom()
    raise ValueError(f"Unsupported calendar code: {code!r}")


def to_ql_day_counter(tf: TimeFraction, *, termination_date: date | None = None) -> ql.DayCounter:
    """Map a fintoolsom TimeFraction to the corresponding QuantLib DayCounter."""
    if isinstance(tf, Actual360):
        return ql.Actual360()
    if isinstance(tf, Actual365):
        return ql.Actual365Fixed()
    if isinstance(tf, Actual36525):
        return ql.Actual36525()
    if isinstance(tf, NL365):
        return ql.Actual365Fixed(ql.Actual365Fixed.NoLeap)
    if isinstance(tf, ActualActualISDA):
        return ql.ActualActual(ql.ActualActual.ISDA)
    if isinstance(tf, ActualActualICMA):
        return ql.ActualActual(ql.ActualActual.ISMA)
    if isinstance(tf, Thirty360US):
        return ql.Thirty360(ql.Thirty360.USA)
    if isinstance(tf, Thirty360BondBasis):
        return ql.Thirty360(ql.Thirty360.BondBasis)
    if isinstance(tf, ThirtyE360ISDA):
        term = termination_date or tf.termination_date
        if term is not None:
            return ql.Thirty360(ql.Thirty360.ISDA, to_ql_date(term))
        return ql.Thirty360(ql.Thirty360.ISDA)
    if isinstance(tf, ThirtyE360):
        return ql.Thirty360(ql.Thirty360.EurobondBasis)
    raise TypeError(f"No QuantLib DayCounter mapping for {type(tf).__name__}")


def to_ql_frequency(freq: int) -> int:
    """Map integer payments/year to QuantLib Frequency enum."""
    mapping = {
        1: ql.Annual,
        2: ql.Semiannual,
        3: ql.EveryFourthMonth,
        4: ql.Quarterly,
        6: ql.Bimonthly,
        12: ql.Monthly,
    }
    if freq not in mapping:
        raise ValueError(f"Unsupported frequency: {freq}")
    return mapping[freq]


def to_ql_compounding(convention: RateConvention) -> tuple[int, int]:
    """Return QuantLib (compounding, frequency) matching a RateConvention."""
    comp = convention.compounding
    if isinstance(comp, Linear):
        return ql.Simple, ql.Annual
    if isinstance(comp, Continuous):
        return ql.Continuous, ql.Annual
    if isinstance(comp, Compounded):
        return ql.Compounded, to_ql_frequency(comp.frequency)
    raise TypeError(f"Unsupported compounding: {type(comp).__name__}")


def ft_curve_to_ql_discount_curve(
    curve: Curve,
    *,
    dates: Sequence[date] | None = None,
    step_days: int = 7,
    enable_extrapolation: bool = True,
) -> ql.YieldTermStructureHandle:
    """Wrap a fintoolsom Curve as a QuantLib DiscountCurve handle on Act/365F.

    Uses dense grid dates (or explicit dates) so downstream instrument and model
    comparisons isolate pricing/model differences from curve interpolation.
    """
    ref = curve.curve_date
    horizon = curve.last_date
    if dates is None:
        grid: list[date] = [ref]
        # Dense first year (daily for 14d, weekly up to 2Y, monthly beyond)
        d = ref + timedelta(days=1)
        while d <= min(ref + timedelta(days=14), horizon):
            grid.append(d)
            d += timedelta(days=1)
        d = ref + timedelta(days=21)
        while d <= min(ref + timedelta(days=730), horizon):
            grid.append(d)
            d += timedelta(days=step_days)
        d = grid[-1] + timedelta(days=30)
        while d < horizon:
            grid.append(d)
            d += timedelta(days=30)
        if grid[-1] != horizon:
            grid.append(horizon)
        # Also include exact knot dates if present on PillarCurve
        knots = getattr(curve, "knot_dates", None)
        if knots is not None:
            grid = sorted({*grid, *(k for k in knots if ref <= k <= horizon)})
        dates = grid
    else:
        dates = sorted({ref, *dates})

    dfs = [1.0 if d == ref else float(curve.get_df(d)) for d in dates]
    ql_dates = [to_ql_date(d) for d in dates]
    ql_curve = ql.DiscountCurve(ql_dates, dfs, ql.Actual365Fixed())
    if enable_extrapolation:
        ql_curve.enableExtrapolation()
    return ql.YieldTermStructureHandle(ql_curve)


def build_comparison_df(
    rows: Iterable[dict[str, Any]],
    *,
    ft_col: str = "fintoolsom",
    ql_col: str = "quantlib",
    bps: bool = False,
    rel: bool = False,
) -> pd.DataFrame:
    """Create a standardized comparison DataFrame with diff metrics."""
    df = pd.DataFrame(list(rows))
    if ft_col in df.columns and ql_col in df.columns:
        df["diff"] = df[ft_col] - df[ql_col]
        df["abs_diff"] = df["diff"].abs()
        if bps:
            df["diff_bps"] = df["diff"] * 1e4
        if rel:
            denom = df[ql_col].abs().replace(0.0, np.nan)
            df["rel_diff"] = df["abs_diff"] / denom
    return df


def summary_stats(df: pd.DataFrame, col: str = "abs_diff") -> dict[str, float]:
    """Return max, mean, and median of an error column."""
    s = df[col].dropna()
    return {
        "count": int(len(s)),
        "max": float(s.max()) if len(s) else 0.0,
        "mean": float(s.mean()) if len(s) else 0.0,
        "median": float(s.median()) if len(s) else 0.0,
    }
