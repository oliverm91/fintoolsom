"""Curve construction comparison helpers: fintoolsom build_curves vs QuantLib Piecewise*."""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from typing import Sequence
import warnings

import numpy as np
import pandas as pd
import QuantLib as ql

import ql_compat as qc  # ensures REPO_ROOT is on sys.path

from fintoolsom.curve_builder import RedundantQuoteWarning, build_curves
from fintoolsom.market import (
    CrossCurrencyFloatFloatQuote,
    Currency,
    ForwardPointsQuote,
    FX_Rate,
    IRSQuote,
    Market,
    OvernightInterestPriceHistory,
    OvernightRateHistory,
    PaymentFrequency,
    UFForward,
)
from fintoolsom.rates import Curve, InterpolationMethod, Rate, SOFR_CONVENTION
from market_checks.build_quotes import ICP, SOFR
from market_snapshot import MarketSnapshot, UFCLP, USDCLP

QL_CURVE_CLASSES = {
    InterpolationMethod.PiecewiseConstant: ql.PiecewiseLogLinearDiscount,
    InterpolationMethod.CubicSpline: ql.PiecewiseNaturalLogCubicDiscount,
    InterpolationMethod.ConvexMonotone: ql.PiecewiseConvexMonotoneForward,
    InterpolationMethod.PiecewiseLinear: ql.PiecewiseLinearForward,
}


def _to_ql_period(term) -> ql.Period:
    unit_map = {
        "D": ql.Days,
        "W": ql.Weeks,
        "M": ql.Months,
        "Y": ql.Years,
    }
    return ql.Period(int(term.value), unit_map[term.unit.value])


def _to_ql_pay_freq(freq: PaymentFrequency) -> int:
    mapping = {
        PaymentFrequency.ANNUAL: ql.Annual,
        PaymentFrequency.SEMIANNUAL: ql.Semiannual,
        PaymentFrequency.QUARTERLY: ql.Quarterly,
        PaymentFrequency.MONTHLY: ql.Monthly,
    }
    return mapping[freq]


def rebuild_ft_market(
    snap: MarketSnapshot,
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
) -> Market:
    """Rebuild all curves in fintoolsom using the specified interpolation method."""
    day = snap.as_of
    sofr_rate = snap.raw_row["SOFRRATE Index"] / 100.0
    icp_level = snap.raw_row["CLICP Index"]
    usdclp_spot = snap.raw_row["USDCLP Curncy"]

    market = Market(day, risk_free_index=ICP)
    market.add_index(OvernightInterestPriceHistory(ICP, {day: icp_level}))
    market.add_index(
        OvernightRateHistory(SOFR, {day: Rate(SOFR_CONVENTION, sofr_rate)})
    )
    market.add_fx_rate(day, FX_Rate(USDCLP, usdclp_spot))
    for d, val in snap.known_uf.items():
        market.add_fx_rate(d, FX_Rate(UFCLP, val))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RedundantQuoteWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        build_curves(snap.quotes, market, interp_method=interp_method)
    return market


def _make_ql_curve(
    eval_date: date,
    helpers: list,
    interp_method: InterpolationMethod,
):
    ql_cls = QL_CURVE_CLASSES[interp_method]
    curve = ql_cls(qc.to_ql_date(eval_date), helpers, ql.Actual365Fixed())
    curve.enableExtrapolation()
    return curve


def build_ql_sofr_curve(
    snap: MarketSnapshot,
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
    *,
    include_on_fixing: bool = True,
) -> tuple[ql.YieldTermStructure, list[IRSQuote]]:
    """Bootstrap the USD SOFR OIS curve in QuantLib from the snapshot quotes."""
    qc.set_eval_date(snap.as_of)
    us_cal = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    sofr_idx = ql.OvernightIndex("SOFR", 0, ql.USDCurrency(), us_cal, ql.Actual360())

    sofr_quotes = [
        q
        for q in snap.quotes
        if isinstance(q, IRSQuote) and q.floating_leg.index.name == "SOFR"
    ]
    helpers = []
    if include_on_fixing and "SOFRRATE Index" in snap.raw_row:
        on_rate = snap.raw_row["SOFRRATE Index"] / 100.0
        helpers.append(
            ql.DepositRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(on_rate)),
                ql.Period(1, ql.Days),
                0,
                us_cal,
                ql.Following,
                False,
                ql.Actual360(),
            )
        )

    for q in sofr_quotes:
        helpers.append(
            ql.OISRateHelper(
                int(q.spot_lag),
                _to_ql_period(q.term),
                ql.QuoteHandle(ql.SimpleQuote(q.fixed_leg.rate.rate)),
                sofr_idx,
                ql.YieldTermStructureHandle(),
                True,  # telescopicValueDates
                int(q.fixed_leg.payment_lag),
                ql.ModifiedFollowing,
                _to_ql_pay_freq(q.fixed_leg.payment_frequency),
                us_cal,
                ql.Period(0, ql.Days),
                0.0,
                ql.Pillar.LastRelevantDate,
                ql.Date(),
                ql.RateAveraging.Compound,
                False,
                _to_ql_pay_freq(q.fixed_leg.payment_frequency),
                us_cal,
            )
        )
    return _make_ql_curve(snap.as_of, helpers, interp_method), sofr_quotes


def build_ql_icp_curve(
    snap: MarketSnapshot,
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
) -> tuple[ql.YieldTermStructure, list[IRSQuote]]:
    """Bootstrap the CLP ICP OIS curve in QuantLib from the snapshot quotes."""
    qc.set_eval_date(snap.as_of)
    cl_cal = ql.Chile(ql.Chile.SSE)
    icp_idx = ql.OvernightIndex("ICP", 0, ql.CLPCurrency(), cl_cal, ql.Actual360())

    icp_quotes = [
        q
        for q in snap.quotes
        if isinstance(q, IRSQuote) and q.floating_leg.index.name == "ICP"
    ]
    helpers = []
    for q in icp_quotes:
        freq = _to_ql_pay_freq(q.fixed_leg.payment_frequency)
        helpers.append(
            ql.OISRateHelper(
                int(q.spot_lag),
                _to_ql_period(q.term),
                ql.QuoteHandle(ql.SimpleQuote(q.fixed_leg.rate.rate)),
                icp_idx,
                ql.YieldTermStructureHandle(),
                True,
                int(q.fixed_leg.payment_lag),
                ql.ModifiedFollowing,
                freq,
                cl_cal,
                ql.Period(0, ql.Days),
                0.0,
                ql.Pillar.LastRelevantDate,
                ql.Date(),
                ql.RateAveraging.Compound,
                False,
                freq,
                cl_cal,
            )
        )
    return _make_ql_curve(snap.as_of, helpers, interp_method), icp_quotes


def build_ft_single_curve_icp(
    snap: MarketSnapshot,
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
) -> Market:
    """Build a single-curve ICP OIS market (all ICP quotes collateralized by ICP)."""
    icp_quotes = []
    for q in snap.quotes:
        if isinstance(q, IRSQuote) and q.floating_leg.index.name == "ICP":
            q2 = deepcopy(q)
            q2.collateral_index = ICP
            icp_quotes.append(q2)
    day = snap.as_of
    market = Market(day, risk_free_index=ICP)
    market.add_index(
        OvernightInterestPriceHistory(ICP, {day: snap.raw_row["CLICP Index"]})
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RedundantQuoteWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        build_curves(icp_quotes, market, interp_method=interp_method)
    return market


def build_ql_icp_dual_curve(
    snap: MarketSnapshot,
    ft_market: Market,
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
) -> ql.YieldTermStructure:
    """Bootstrap ICP OIS in QuantLib using SOFR-collateralized CLP|SOFR discounting for >= 18M."""
    day = snap.as_of
    qc.set_eval_date(day)
    cl_cal = ql.Chile(ql.Chile.SSE)
    icp_idx = ql.OvernightIndex("ICP", 0, ql.CLPCurrency(), cl_cal, ql.Actual360())

    ft_icp = ft_market.get_index_curve(ICP)
    ft_sofr = ft_market.get_index_curve(SOFR)
    ft_usd_icp = ft_market.get_discount_curve(Currency.USD)
    all_dates = sorted(
        {day, *ft_icp.knot_dates, *ft_sofr.knot_dates, *ft_usd_icp.knot_dates}
    )
    clp_sofr_dfs = [
        1.0
        if d == day
        else float(ft_icp.get_df(d) * ft_sofr.get_df(d) / ft_usd_icp.get_df(d))
        for d in all_dates
    ]
    ql_clp_sofr = ql.DiscountCurve(
        [qc.to_ql_date(d) for d in all_dates], clp_sofr_dfs, ql.Actual365Fixed()
    )
    ql_clp_sofr.enableExtrapolation()
    clp_sofr_h = ql.YieldTermStructureHandle(ql_clp_sofr)

    helpers = []
    for q in snap.quotes:
        if isinstance(q, IRSQuote) and q.floating_leg.index.name == "ICP":
            freq = _to_ql_pay_freq(q.fixed_leg.payment_frequency)
            disc_h = (
                clp_sofr_h
                if q.collateral_index == SOFR
                else ql.YieldTermStructureHandle()
            )
            helpers.append(
                ql.OISRateHelper(
                    int(q.spot_lag),
                    _to_ql_period(q.term),
                    ql.QuoteHandle(ql.SimpleQuote(q.fixed_leg.rate.rate)),
                    icp_idx,
                    disc_h,
                    True,
                    int(q.fixed_leg.payment_lag),
                    ql.ModifiedFollowing,
                    freq,
                    cl_cal,
                    ql.Period(0, ql.Days),
                    0.0,
                    ql.Pillar.LastRelevantDate,
                    ql.Date(),
                    ql.RateAveraging.Compound,
                    False,
                    freq,
                    cl_cal,
                )
            )
    return _make_ql_curve(day, helpers, interp_method)


def build_ql_clp_under_sofr_curve(
    snap: MarketSnapshot,
    ql_icp_curve: ql.YieldTermStructure,
    ql_sofr_curve: ql.YieldTermStructure,
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
) -> ql.YieldTermStructure:
    """Bootstrap CLP discount curve under USD/SOFR collateral from FX forwards + XCCY basis.

    Implied USD|ICP discount factor is then DF_ICP(t) * DF_SOFR(t) / DF_CLP|SOFR(t).
    """
    qc.set_eval_date(snap.as_of)
    us_cal = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    cl_cal = ql.Chile(ql.Chile.SSE)
    joint_cal = ql.JointCalendar(us_cal, cl_cal)

    icp_handle = ql.YieldTermStructureHandle(ql_icp_curve)
    sofr_handle = ql.YieldTermStructureHandle(ql_sofr_curve)

    sofr_idx = ql.OvernightIndex(
        "SOFR", 0, ql.USDCurrency(), us_cal, ql.Actual360(), sofr_handle
    )
    icp_idx = ql.OvernightIndex(
        "ICP", 0, ql.CLPCurrency(), cl_cal, ql.Actual360(), icp_handle
    )

    spot_fx = snap.raw_row["USDCLP Curncy"]
    spot_quote = ql.QuoteHandle(ql.SimpleQuote(spot_fx))

    helpers = []
    for q in snap.quotes:
        if isinstance(q, ForwardPointsQuote):
            helpers.append(
                ql.FxSwapRateHelper(
                    ql.QuoteHandle(ql.SimpleQuote(q.value)),
                    spot_quote,
                    _to_ql_period(q.term),
                    int(q.spot_lag),
                    joint_cal,
                    ql.ModifiedFollowing,
                    False,
                    True,  # USD (base ccy) = SOFR is collateral
                    sofr_handle,
                )
            )

    for q in snap.quotes:
        if isinstance(q, CrossCurrencyFloatFloatQuote) and not (
            q.term.value == 1 and q.term.unit.value == "Y"
        ):
            spread = q.pay_leg.spread.rate if q.pay_leg.spread else 0.0
            freq = _to_ql_pay_freq(q.pay_leg.payment_frequency)
            helpers.append(
                ql.ConstNotionalCrossCurrencyBasisSwapRateHelper(
                    ql.QuoteHandle(ql.SimpleQuote(spread)),
                    _to_ql_period(q.term),
                    int(q.spot_lag),
                    joint_cal,
                    ql.ModifiedFollowing,
                    False,
                    sofr_idx,
                    icp_idx,
                    sofr_handle,
                    True,  # USD (base ccy) = SOFR is collateral
                    True,  # basis spread on USD/SOFR leg
                    freq,
                    0,
                    freq,
                )
            )

    return _make_ql_curve(snap.as_of, helpers, interp_method)


def compare_usd_under_icp_via_sofr_csa(
    ft_market: Market,
    ql_sofr: ql.YieldTermStructure,
    ql_clp_sofr: ql.YieldTermStructure,
) -> pd.DataFrame:
    """Compare fintoolsom USD|ICP curve against QuantLib implied DF_ICP * DF_SOFR / DF_CLP|SOFR."""
    as_of = ft_market.t
    ft_icp = ft_market.get_index_curve(ICP)
    ft_usd = ft_market.get_discount_curve(Currency.USD)
    rows = []
    for d in ft_usd.knot_dates:
        if d <= as_of:
            continue
        t = (d - as_of).days / 365.0
        qd = qc.to_ql_date(d)
        ft_df = float(ft_usd.get_df(d))
        ql_df = (
            float(ft_icp.get_df(d))
            * float(ql_sofr.discount(qd))
            / float(ql_clp_sofr.discount(qd))
        )
        ft_z = -np.log(ft_df) / t
        ql_z = -np.log(ql_df) / t
        rows.append(
            {
                "date": d,
                "t_years": t,
                "ft_df": ft_df,
                "ql_df": ql_df,
                "ft_zero_pct": ft_z * 100.0,
                "ql_zero_pct": ql_z * 100.0,
                "zero_diff_bps": (ft_z - ql_z) * 1e4,
            }
        )
    return pd.DataFrame(rows)


def compare_curves_on_dates(
    ft_curve: Curve,
    ql_curve: ql.YieldTermStructure,
    dates: Sequence[date],
    *,
    label: str = "",
) -> pd.DataFrame:
    """Compare discount factors and continuous Act/365 zero rates on a date grid."""
    as_of = ft_curve.curve_date
    rows = []
    for d in dates:
        if d <= as_of:
            continue
        t = (d - as_of).days / 365.0
        ft_df = float(ft_curve.get_df(d))
        ql_df = float(ql_curve.discount(qc.to_ql_date(d)))
        ft_z = -np.log(ft_df) / t
        ql_z = -np.log(ql_df) / t
        rows.append(
            {
                "curve": label,
                "date": d,
                "t_years": t,
                "ft_df": ft_df,
                "ql_df": ql_df,
                "df_diff": ft_df - ql_df,
                "ft_zero_pct": ft_z * 100.0,
                "ql_zero_pct": ql_z * 100.0,
                "zero_diff_bps": (ft_z - ql_z) * 1e4,
            }
        )
    return pd.DataFrame(rows)


def compare_curves_forwards(
    ft_curve: Curve,
    ql_curve: ql.YieldTermStructure,
    dates: Sequence[date],
) -> pd.DataFrame:
    """Compare segment forward rates (continuous Act/365) between consecutive dates."""
    rows = []
    as_of = ft_curve.curve_date
    valid = [d for d in dates if d > as_of]
    for d1, d2 in zip(valid[:-1], valid[1:]):
        dt = (d2 - d1).days / 365.0
        ft_f = -np.log(float(ft_curve.get_df(d2)) / float(ft_curve.get_df(d1))) / dt
        ql_f = (
            -np.log(
                float(ql_curve.discount(qc.to_ql_date(d2)))
                / float(ql_curve.discount(qc.to_ql_date(d1)))
            )
            / dt
        )
        rows.append(
            {
                "start": d1,
                "end": d2,
                "mid_years": ((d1 - as_of).days + (d2 - as_of).days) / 730.0,
                "ft_fwd_pct": ft_f * 100.0,
                "ql_fwd_pct": ql_f * 100.0,
                "fwd_diff_bps": (ft_f - ql_f) * 1e4,
            }
        )
    return pd.DataFrame(rows)


def compare_uf_forwards_cip(
    snap: MarketSnapshot,
    ql_icp_curve: ql.YieldTermStructure,
) -> pd.DataFrame:
    """Compare CLF/UF forward discount factors from last known UF date against CIP on UF forwards.

    In Chile, UF is legally published up to the 9th of the next month (``t_known``).
    Forward UF contracts from ``t_known`` to ``T`` satisfy Covered Interest Parity:
    ``F_UF(T) = UF(t_known) * [DF_CLF(T)/DF_CLF(t_known)] / [DF_CLP(T)/DF_CLP(t_known)]``.
    """
    as_of = snap.as_of
    ft_clf = snap.market.get_discount_curve(Currency.CLF)
    ft_icp = snap.market.get_index_curve(ICP)
    t_known = max(snap.known_uf) if snap.known_uf else as_of
    uf_known = (
        snap.known_uf[t_known]
        if snap.known_uf
        else snap.market.get_fx_rate(as_of, UFCLP).value
    )
    ft_df_clf_0 = float(ft_clf.get_df(t_known))
    ft_df_clp_0 = float(ft_icp.get_df(t_known))
    ql_df_clp_0 = float(ql_icp_curve.discount(qc.to_ql_date(t_known)))

    rows = []
    for q in snap.quotes:
        if not isinstance(q, UFForward):
            continue
        ndf = q.get_instrument()
        pay = ndf.payment_date
        dt = (pay - t_known).days / 365.0
        if dt <= 0:
            continue
        ft_fwd_df_clf = float(ft_clf.get_df(pay)) / ft_df_clf_0
        ft_fwd_df_clp = float(ft_icp.get_df(pay)) / ft_df_clp_0
        ql_fwd_df_clp = float(ql_icp_curve.discount(qc.to_ql_date(pay))) / ql_df_clp_0
        cip_ft = ft_fwd_df_clp * (ndf.strike / uf_known)
        cip_ql = ql_fwd_df_clp * (ndf.strike / uf_known)
        rows.append(
            {
                "cpi_step": q.next_n_cpi_settlements,
                "payment_date": pay,
                "dt_from_known": dt,
                "uf_fwd": ndf.strike,
                "ft_fwd_df_clf": ft_fwd_df_clf,
                "cip_df_using_ft_icp": cip_ft,
                "cip_df_using_ql_icp": cip_ql,
                "ft_vs_cip_ft_bps": (-np.log(ft_fwd_df_clf) / dt + np.log(cip_ft) / dt)
                * 1e4,
                "ft_vs_cip_ql_bps": (-np.log(ft_fwd_df_clf) / dt + np.log(cip_ql) / dt)
                * 1e4,
            }
        )
    return pd.DataFrame(rows)
