"""Valuation comparison helpers for forwards, swaps, FX/rate options and SABR."""

from __future__ import annotations

from datetime import timedelta

from dateutil.relativedelta import relativedelta
import numpy as np
import pandas as pd
import QuantLib as ql

import ql_compat as qc  # ensures REPO_ROOT is on sys.path

from fintoolsom.dates import (
    ModifiedFollowingConvention,
    Term,
    TermUnit,
)
from fintoolsom.derivatives import (
    Calculator,
    Call,
    Forward,
    NDF,
    Put,
    Swaption,
    cap as build_ft_cap,
    floor as build_ft_floor,
)
from fintoolsom.derivatives.swaps import Swap, fixed_leg, overnight_leg
from fintoolsom.market import (
    Currency,
    Market,
    PaymentFrequency,
    TermRateIndex,
)
from fintoolsom.models import RateVolType, SABRModel
from fintoolsom.rates import Rate, SOFR_CONVENTION
from market_checks.build_quotes import ICP, SOFR
from market_snapshot import MarketSnapshot, UFCLP, USDCLP


# ── 1. FX Forwards & NDFs ────────────────────────────────────────────────────


def compare_fx_forwards_and_ndfs(snap: MarketSnapshot) -> pd.DataFrame:
    """Compare deliverable FX forwards and NDFs (USDCLP & UFCLP) in FT vs QL."""
    market = snap.market
    as_of = snap.as_of
    qc.set_eval_date(as_of)
    calc = Calculator()

    # Wrap exact FT discount curves in QL handles
    ql_clp = qc.ft_curve_to_ql_discount_curve(market.get_discount_curve(Currency.CLP))
    ql_usd_icp = qc.ft_curve_to_ql_discount_curve(
        market.get_discount_curve(Currency.USD)
    )
    ql_clf = qc.ft_curve_to_ql_discount_curve(market.get_discount_curve(Currency.CLF))

    spot_usd = market.get_cash_fx_rate(USDCLP).value
    spot_uf = market.get_cash_fx_rate(UFCLP).value
    last_uf_d = max(snap.known_uf) if snap.known_uf else as_of
    uf_known = snap.known_uf[last_uf_d] if snap.known_uf else spot_uf

    cases = [
        (
            "USDCLP Deliverable 3M (Buy)",
            "fwd",
            USDCLP,
            1_000_000.0,
            995.0,
            as_of + relativedelta(months=3),
            None,
            True,
        ),
        (
            "USDCLP Deliverable 1Y (Sell)",
            "fwd",
            USDCLP,
            2_500_000.0,
            1025.0,
            as_of + relativedelta(years=1),
            None,
            False,
        ),
        (
            "USDCLP Deliverable 2Y (Buy)",
            "fwd",
            USDCLP,
            1_000_000.0,
            1005.0,
            as_of + relativedelta(years=2),
            None,
            True,
        ),
        (
            "USDCLP NDF 6M (Buy)",
            "ndf",
            USDCLP,
            1_500_000.0,
            1000.0,
            as_of + relativedelta(months=6),
            as_of + relativedelta(months=6) - timedelta(days=2),
            True,
        ),
        (
            "USDCLP NDF 18M (Sell)",
            "ndf",
            USDCLP,
            2_000_000.0,
            1030.0,
            as_of + relativedelta(months=18),
            as_of + relativedelta(months=18) - timedelta(days=2),
            False,
        ),
        (
            "UFCLP NDF 6M (Buy)",
            "ndf_uf",
            UFCLP,
            50_000.0,
            42_000.0,
            as_of + relativedelta(months=6),
            as_of + relativedelta(months=6),
            True,
        ),
        (
            "UFCLP NDF 1Y (Sell)",
            "ndf_uf",
            UFCLP,
            30_000.0,
            43_500.0,
            as_of + relativedelta(years=1),
            as_of + relativedelta(years=1),
            False,
        ),
    ]

    rows = []
    for label, kind, pair, notional, strike, pay, fix, is_buy in cases:
        sign = 1.0 if is_buy else -1.0
        q_pay = qc.to_ql_date(pay)
        df_clp_pay = float(ql_clp.discount(q_pay))

        if kind == "fwd":
            inst = Forward(notional, strike, pay, is_buy, pair)
            ft_mtm = float(calc.get_forward_mtm(inst, market, Currency.CLP))
            df_usd_pay = float(ql_usd_icp.discount(q_pay))
            # Deliverable forward PV in quote currency (CLP): sign * N * (S * DF_f(T) - K * DF_d(T))
            ql_mtm = sign * notional * (spot_usd * df_usd_pay - strike * df_clp_pay)
        elif kind == "ndf":
            inst = NDF(notional, strike, pay, is_buy, pair, fixing_date=fix)
            ft_mtm = float(calc.get_ndf_mtm(inst, market, Currency.CLP))
            q_fix = qc.to_ql_date(fix)
            fwd_fx = (
                spot_usd
                * float(ql_usd_icp.discount(q_fix))
                / float(ql_clp.discount(q_fix))
            )
            ql_mtm = sign * notional * (fwd_fx - strike) * df_clp_pay
        else:
            inst = NDF(notional, strike, pay, is_buy, pair, fixing_date=fix)
            ft_mtm = float(calc.get_ndf_mtm(inst, market, Currency.CLP))
            q_fix = qc.to_ql_date(fix)
            q_kn = qc.to_ql_date(last_uf_d)
            fwd_uf = (
                uf_known
                * (float(ql_clf.discount(q_fix)) / float(ql_clf.discount(q_kn)))
                / (float(ql_clp.discount(q_fix)) / float(ql_clp.discount(q_kn)))
            )
            ql_mtm = sign * notional * (fwd_uf - strike) * df_clp_pay

        rows.append(
            {
                "trade": label,
                "notional": notional,
                "strike": strike,
                "payment_date": pay,
                "fintoolsom_clp": ft_mtm,
                "quantlib_clp": ql_mtm,
                "diff_clp": ft_mtm - ql_mtm,
                "rel_diff": abs(ft_mtm - ql_mtm) / max(abs(ql_mtm), 1.0),
            }
        )
    return pd.DataFrame(rows)


# ── 2. Single-Currency OIS Swaps (SOFR & ICP) ────────────────────────────────


def compare_ois_swaps(snap: MarketSnapshot) -> pd.DataFrame:
    """Compare single-currency SOFR and ICP OIS swaps: leg PVs, MTM, par rate, DV01."""
    market = snap.market
    as_of = snap.as_of
    qc.set_eval_date(as_of)
    calc = Calculator()

    ql_sofr_h = qc.ft_curve_to_ql_discount_curve(market.get_index_curve(SOFR))
    ql_icp_h = qc.ft_curve_to_ql_discount_curve(market.get_index_curve(ICP))

    us_cal = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    cl_cal = ql.Chile(ql.Chile.SSE)
    ql_sofr_idx = ql.OvernightIndex(
        "SOFR", 0, ql.USDCurrency(), us_cal, ql.Actual360(), ql_sofr_h
    )
    ql_icp_idx = ql.OvernightIndex(
        "ICP", 0, ql.CLPCurrency(), cl_cal, ql.Actual360(), ql_icp_h
    )

    specs = [
        (
            "SOFR 2Y Receive Fixed 4.50%",
            SOFR,
            Currency.USD,
            10_000_000.0,
            2,
            PaymentFrequency.ANNUAL,
            0.0450,
            ql_sofr_idx,
            ql_sofr_h,
            us_cal,
        ),
        (
            "SOFR 5Y Receive Fixed 4.20%",
            SOFR,
            Currency.USD,
            10_000_000.0,
            5,
            PaymentFrequency.ANNUAL,
            0.0420,
            ql_sofr_idx,
            ql_sofr_h,
            us_cal,
        ),
        (
            "SOFR 10Y Receive Fixed 5.00%",
            SOFR,
            Currency.USD,
            10_000_000.0,
            10,
            PaymentFrequency.ANNUAL,
            0.0500,
            ql_sofr_idx,
            ql_sofr_h,
            us_cal,
        ),
        (
            "ICP 2Y Receive Fixed 5.10%",
            ICP,
            Currency.CLP,
            5_000_000_000.0,
            2,
            PaymentFrequency.SEMIANNUAL,
            0.0510,
            ql_icp_idx,
            ql_icp_h,
            cl_cal,
        ),
        (
            "ICP 5Y Receive Fixed 5.80%",
            ICP,
            Currency.CLP,
            5_000_000_000.0,
            5,
            PaymentFrequency.SEMIANNUAL,
            0.0580,
            ql_icp_idx,
            ql_icp_h,
            cl_cal,
        ),
        (
            "ICP 10Y Receive Fixed 5.50%",
            ICP,
            Currency.CLP,
            5_000_000_000.0,
            10,
            PaymentFrequency.SEMIANNUAL,
            0.0550,
            ql_icp_idx,
            ql_icp_h,
            cl_cal,
        ),
    ]

    rows = []
    for label, idx, ccy, notional, years, freq, fix_rate, ql_idx, ql_h, ql_cal in specs:
        adj = ModifiedFollowingConvention(idx.calendar)
        start = idx.calendar.add_business_days(as_of, 2)
        term = Term(years, TermUnit.Y, adj)
        rc = idx.rate_convention

        rec_leg = fixed_leg(
            notional=notional,
            start_date=start,
            term=term,
            frequency=freq.name,
            adj_convention=adj,
            rate=Rate(rc, fix_rate),
            currency=ccy,
            payment_lag=0,
        )
        pay_leg = overnight_leg(
            notional=notional,
            start_date=start,
            term=term,
            frequency=freq.name,
            adj_convention=adj,
            index=idx,
            spread=Rate(rc, 0.0),
            payment_lag=0,
        )
        ft_swap = Swap(receive_leg=rec_leg, pay_leg=pay_leg, collateral_index=idx)

        ft_mtm = float(calc.get_swap_mtm(ft_swap, market, ccy))
        # Exact par fixed rate from leg PVs: solve receive_leg(r) - pay_leg = 0
        rec_leg_0 = fixed_leg(
            notional=notional,
            start_date=start,
            term=term,
            frequency=freq.name,
            adj_convention=adj,
            rate=Rate(rc, 0.0),
            currency=ccy,
            payment_lag=0,
        )
        rec_leg_1 = fixed_leg(
            notional=notional,
            start_date=start,
            term=term,
            frequency=freq.name,
            adj_convention=adj,
            rate=Rate(rc, 0.01),
            currency=ccy,
            payment_lag=0,
        )
        mtm_0 = float(
            calc.get_swap_mtm(
                Swap(receive_leg=rec_leg_0, pay_leg=pay_leg, collateral_index=idx),
                market,
                ccy,
            )
        )
        mtm_1 = float(
            calc.get_swap_mtm(
                Swap(receive_leg=rec_leg_1, pay_leg=pay_leg, collateral_index=idx),
                market,
                ccy,
            )
        )
        ft_par = -mtm_0 / ((mtm_1 - mtm_0) / 0.01)
        # DV01 by +/- 1bp parallel bump on index curve
        crv = market.get_index_curve(idx)
        mkt_up = Market(
            as_of,
            risk_free_index=market.risk_free_index,
            curves={**market.curves, idx: crv.parallel_bump_bps(1.0)},
        )
        mkt_dn = Market(
            as_of,
            risk_free_index=market.risk_free_index,
            curves={**market.curves, idx: crv.parallel_bump_bps(-1.0)},
        )
        ft_dv01 = (
            calc.get_swap_mtm(ft_swap, mkt_up, ccy)
            - calc.get_swap_mtm(ft_swap, mkt_dn, ccy)
        ) / 2.0

        # Build exact same schedule in QuantLib
        ql_dates = [qc.to_ql_date(rec_leg.coupons[0].start_date)] + [
            qc.to_ql_date(c.end_date) for c in rec_leg.coupons
        ]
        ql_sched = ql.Schedule(ql_dates, ql_cal, ql.ModifiedFollowing)
        ql_ois = ql.OvernightIndexedSwap(
            ql.Swap.Receiver,
            notional,
            ql_sched,
            fix_rate,
            ql.Actual360(),
            ql_idx,
            0.0,
            0,
            ql.ModifiedFollowing,
            ql_cal,
            True,  # telescopicValueDates
        )
        ql_ois.setPricingEngine(ql.DiscountingSwapEngine(ql_h))
        ql_mtm = float(ql_ois.NPV())
        ql_par = float(ql_ois.fairRate())

        # QL DV01 via +/- 1bp parallel spread on QL curve
        spread_q = ql.SimpleQuote(0.0)
        bumped_h = ql.YieldTermStructureHandle(
            ql.ZeroSpreadedTermStructure(
                ql_h,
                ql.QuoteHandle(spread_q),
                ql.Continuous,
                ql.Annual,
                ql.Actual365Fixed(),
            )
        )
        ql_idx_b = ql.OvernightIndex(
            idx.name, 0, ql_idx.currency(), ql_cal, ql.Actual360(), bumped_h
        )
        ql_ois_b = ql.OvernightIndexedSwap(
            ql.Swap.Receiver,
            notional,
            ql_sched,
            fix_rate,
            ql.Actual360(),
            ql_idx_b,
            0.0,
            0,
            ql.ModifiedFollowing,
            ql_cal,
            True,
        )
        ql_ois_b.setPricingEngine(ql.DiscountingSwapEngine(bumped_h))
        spread_q.setValue(1e-4)
        pv_up = float(ql_ois_b.NPV())
        spread_q.setValue(-1e-4)
        pv_dn = float(ql_ois_b.NPV())
        ql_dv01 = (pv_up - pv_dn) / 2.0

        rows.append(
            {
                "swap": label,
                "ccy": ccy.value,
                "ft_mtm": ft_mtm,
                "ql_mtm": ql_mtm,
                "mtm_diff": ft_mtm - ql_mtm,
                "mtm_rel_diff": abs(ft_mtm - ql_mtm) / notional,
                "ft_par_pct": ft_par * 100.0,
                "ql_par_pct": ql_par * 100.0,
                "par_diff_bps": (ft_par - ql_par) * 1e4,
                "ft_dv01": ft_dv01,
                "ql_dv01": ql_dv01,
                "dv01_diff": ft_dv01 - ql_dv01,
            }
        )
    return pd.DataFrame(rows)


# ── 3. Cross-Currency Swaps (Float-Float Basis & Fixed-Fixed) ────────────────


def compare_xccy_swaps(snap: MarketSnapshot) -> pd.DataFrame:
    """Compare USD-CLP cross-currency swaps (basis float-float and fixed-fixed) in FT vs QL."""
    market = snap.market
    as_of = snap.as_of
    qc.set_eval_date(as_of)
    calc = Calculator()

    spot = market.get_cash_fx_rate(USDCLP).value
    ql_icp_h = qc.ft_curve_to_ql_discount_curve(market.get_index_curve(ICP))
    ql_sofr_h = qc.ft_curve_to_ql_discount_curve(market.get_index_curve(SOFR))
    ql_usd_icp_h = qc.ft_curve_to_ql_discount_curve(
        market.get_discount_curve(Currency.USD)
    )

    # Build CLP|SOFR discount curve for SOFR-collateralized XCCY swap
    ft_icp = market.get_index_curve(ICP)
    ft_sofr = market.get_index_curve(SOFR)
    ft_usd = market.get_discount_curve(Currency.USD)
    dates_all = sorted(
        {as_of, *ft_icp.knot_dates, *ft_sofr.knot_dates, *ft_usd.knot_dates}
    )
    clp_sofr_dfs = [
        1.0
        if d == as_of
        else float(ft_icp.get_df(d) * ft_sofr.get_df(d) / ft_usd.get_df(d))
        for d in dates_all
    ]
    ql_clp_sofr = ql.DiscountCurve(
        [qc.to_ql_date(d) for d in dates_all], clp_sofr_dfs, ql.Actual365Fixed()
    )
    ql_clp_sofr.enableExtrapolation()
    ql_clp_sofr_h = ql.YieldTermStructureHandle(ql_clp_sofr)

    adj_us = ModifiedFollowingConvention("US")
    adj_cl = ModifiedFollowingConvention("CL")
    start = ICP.calendar.add_business_days(as_of, 2)
    notional_usd = 5_000_000.0
    notional_clp = notional_usd * spot

    rows = []
    # (A) 5Y Float-Float Basis Swap (Receive ICP flat, Pay SOFR - 50 bps, ICP collateralized)
    term_5y = Term(5, TermUnit.Y, adj_cl)
    rec_icp = overnight_leg(
        notional=notional_clp,
        start_date=start,
        term=term_5y,
        frequency="SEMIANNUAL",
        adj_convention=adj_cl,
        index=ICP,
        spread=Rate(ICP.rate_convention, 0.0),
    )
    pay_sofr = overnight_leg(
        notional=notional_usd,
        start_date=start,
        term=term_5y,
        frequency="SEMIANNUAL",
        adj_convention=adj_us,
        index=SOFR,
        spread=Rate(SOFR.rate_convention, -0.0050),
    )
    ft_xccy_basis = Swap(
        receive_leg=rec_icp, pay_leg=pay_sofr, collateral_index=ICP, is_deliverable=True
    )
    ft_mtm_basis = float(calc.get_swap_mtm(ft_xccy_basis, market, Currency.CLP))

    # Price exact same legs in QuantLib CashFlows
    def _ql_overnight_leg_pv(leg, proj_h, disc_h):
        pv = 0.0
        for c in leg.coupons:
            s, e, p = (
                qc.to_ql_date(c.start_date),
                qc.to_ql_date(c.end_date),
                qc.to_ql_date(c.payment_date),
            )
            fwd_acc = float(proj_h.discount(s)) / float(proj_h.discount(e)) - 1.0
            alpha = float(ql.Actual360().yearFraction(s, e))
            sp = c.spread.rate if c.spread else 0.0
            cf = c.residual * (fwd_acc + sp * alpha) + c.amortization
            pv += cf * float(disc_h.discount(p))
        return pv

    ql_rec_pv = _ql_overnight_leg_pv(rec_icp, ql_icp_h, ql_icp_h)
    ql_pay_pv_usd = _ql_overnight_leg_pv(pay_sofr, ql_sofr_h, ql_usd_icp_h)
    ql_mtm_basis = ql_rec_pv - ql_pay_pv_usd * spot
    rows.append(
        {
            "swap": "XCCY 5Y Float-Float (ICP vs SOFR-50bp, CSA ICP)",
            "ft_mtm_clp": ft_mtm_basis,
            "ql_mtm_clp": ql_mtm_basis,
            "diff_clp": ft_mtm_basis - ql_mtm_basis,
            "rel_notional_bps": abs(ft_mtm_basis - ql_mtm_basis) / notional_clp * 1e4,
        }
    )

    # (B) Same swap under SOFR CSA collateral
    ft_xccy_sofr_csa = Swap(
        receive_leg=rec_icp,
        pay_leg=pay_sofr,
        collateral_index=SOFR,
        is_deliverable=True,
    )
    ft_mtm_sofr_csa = float(calc.get_swap_mtm(ft_xccy_sofr_csa, market, Currency.CLP))
    ql_rec_pv_sc = _ql_overnight_leg_pv(rec_icp, ql_icp_h, ql_clp_sofr_h)
    ql_pay_pv_sc = _ql_overnight_leg_pv(pay_sofr, ql_sofr_h, ql_sofr_h)
    ql_mtm_sofr_csa = ql_rec_pv_sc - ql_pay_pv_sc * spot
    rows.append(
        {
            "swap": "XCCY 5Y Float-Float (ICP vs SOFR-50bp, CSA SOFR)",
            "ft_mtm_clp": ft_mtm_sofr_csa,
            "ql_mtm_clp": ql_mtm_sofr_csa,
            "diff_clp": ft_mtm_sofr_csa - ql_mtm_sofr_csa,
            "rel_notional_bps": abs(ft_mtm_sofr_csa - ql_mtm_sofr_csa)
            / notional_clp
            * 1e4,
        }
    )

    # (C) 3Y Fixed-Fixed XCCY (Receive 5.5% CLP vs Pay 4.0% USD, CSA ICP)
    term_3y = Term(3, TermUnit.Y, adj_cl)
    rec_fix_clp = fixed_leg(
        notional=notional_clp,
        start_date=start,
        term=term_3y,
        frequency="SEMIANNUAL",
        adj_convention=adj_cl,
        rate=Rate(ICP.rate_convention, 0.055),
        currency=Currency.CLP,
    )
    pay_fix_usd = fixed_leg(
        notional=notional_usd,
        start_date=start,
        term=term_3y,
        frequency="SEMIANNUAL",
        adj_convention=adj_us,
        rate=Rate(SOFR.rate_convention, 0.040),
        currency=Currency.USD,
    )
    ft_xccy_ff = Swap(
        receive_leg=rec_fix_clp,
        pay_leg=pay_fix_usd,
        collateral_index=ICP,
        is_deliverable=True,
    )
    ft_mtm_ff = float(calc.get_swap_mtm(ft_xccy_ff, market, Currency.CLP))

    def _ql_fixed_leg_pv(leg, disc_h):
        pv = 0.0
        for c in leg.coupons:
            s, e, p = (
                qc.to_ql_date(c.start_date),
                qc.to_ql_date(c.end_date),
                qc.to_ql_date(c.payment_date),
            )
            alpha = float(ql.Actual360().yearFraction(s, e))
            cf = c.residual * c.rate.rate * alpha + c.amortization
            pv += cf * float(disc_h.discount(p))
        return pv

    ql_mtm_ff = (
        _ql_fixed_leg_pv(rec_fix_clp, ql_icp_h)
        - _ql_fixed_leg_pv(pay_fix_usd, ql_usd_icp_h) * spot
    )
    rows.append(
        {
            "swap": "XCCY 3Y Fixed-Fixed (5.5% CLP vs 4.0% USD, CSA ICP)",
            "ft_mtm_clp": ft_mtm_ff,
            "ql_mtm_clp": ql_mtm_ff,
            "diff_clp": ft_mtm_ff - ql_mtm_ff,
            "rel_notional_bps": abs(ft_mtm_ff - ql_mtm_ff) / notional_clp * 1e4,
        }
    )

    return pd.DataFrame(rows)


# ── 4. FX European Options (Garman-Kohlhagen) ────────────────────────────────


def compare_fx_options(snap: MarketSnapshot) -> pd.DataFrame:
    """Compare Garman-Kohlhagen FX Calls & Puts (MTM, Delta, Gamma, Vega) in FT vs QL."""
    market = snap.market
    as_of = snap.as_of
    qc.set_eval_date(as_of)
    calc = Calculator()

    spot = market.get_cash_fx_rate(USDCLP).value
    dom_curve = market.get_discount_curve(Currency.CLP)
    for_curve = market.get_discount_curve(Currency.USD)
    vol_surf = market.volatility_surfaces[USDCLP]

    ql_dom = qc.ft_curve_to_ql_discount_curve(dom_curve)
    ql_for = qc.ft_curve_to_ql_discount_curve(for_curve)
    spot_h = ql.QuoteHandle(ql.SimpleQuote(spot))

    notional = 1_000_000.0
    tenors = [(90, "3M"), (180, "6M"), (365, "1Y")]
    moneyness = [0.92, 1.00, 1.08]

    rows = []
    for days, t_lbl in tenors:
        mat = as_of + timedelta(days=days)
        df_d = float(dom_curve.get_df(mat))
        df_f = float(for_curve.get_df(mat))
        fwd = spot * df_f / df_d

        for m in moneyness:
            strike = round(fwd * m, 2)
            for opt_cls, ql_type, opt_name in (
                (Call, ql.Option.Call, "Call"),
                (Put, ql.Option.Put, "Put"),
            ):
                opt = opt_cls(notional, strike, mat, USDCLP)
                # Read implied vol from Bloomberg FX surface at this (days, strike)
                vol = float(vol_surf.get_volatility(float(np.log(strike / fwd)), days))
                ft_mtm = float(
                    calc.get_option_mtm(opt, as_of, spot, vol, dom_curve, for_curve)
                )
                ft_delta = float(
                    calc.get_option_delta(opt, as_of, spot, vol, dom_curve, for_curve)
                )
                ft_gamma = float(
                    calc.get_option_gamma(opt, as_of, spot, vol, dom_curve, for_curve)
                )
                ft_vega = float(
                    calc.get_option_vega(opt, as_of, spot, vol, dom_curve, for_curve)
                )

                ql_vol_h = ql.BlackVolTermStructureHandle(
                    ql.BlackConstantVol(
                        qc.to_ql_date(as_of),
                        ql.NullCalendar(),
                        vol,
                        ql.Actual365Fixed(),
                    )
                )
                proc = ql.GarmanKohlagenProcess(spot_h, ql_for, ql_dom, ql_vol_h)
                ql_opt = ql.VanillaOption(
                    ql.PlainVanillaPayoff(ql_type, strike),
                    ql.EuropeanExercise(qc.to_ql_date(mat)),
                )
                ql_opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))

                ql_mtm = float(ql_opt.NPV()) * notional
                ql_delta = float(ql_opt.delta()) * notional
                ql_gamma = float(ql_opt.gamma()) * notional
                ql_vega = float(ql_opt.vega()) * notional  # per 1.0 vol unit

                # Check vega scaling in fintoolsom (per 1% or per 1.0)
                vega_ratio = ft_vega / ql_vega if abs(ql_vega) > 1e-12 else 1.0
                ql_vega_scaled = ql_vega * (
                    0.01 if abs(vega_ratio - 0.01) < 1e-3 else 1.0
                )

                rows.append(
                    {
                        "tenor": t_lbl,
                        "type": opt_name,
                        "strike": strike,
                        "vol_pct": vol * 100.0,
                        "ft_mtm": ft_mtm,
                        "ql_mtm": ql_mtm,
                        "mtm_diff": ft_mtm - ql_mtm,
                        "ft_delta": ft_delta,
                        "ql_delta": ql_delta,
                        "delta_diff": ft_delta - ql_delta,
                        "ft_gamma": ft_gamma,
                        "ql_gamma": ql_gamma,
                        "gamma_diff": ft_gamma - ql_gamma,
                        "ft_vega": ft_vega,
                        "ql_vega": ql_vega_scaled,
                        "vega_diff": ft_vega - ql_vega_scaled,
                    }
                )
    return pd.DataFrame(rows)


# ── 5. Interest Rate Caps, Floors & Caplets ──────────────────────────────────


def compare_caps_and_floors(snap: MarketSnapshot) -> pd.DataFrame:
    """Compare Term-Rate Caps & Floors (Bachelier, Black-76, Shifted Black) in FT vs QL."""
    market = snap.market
    as_of = snap.as_of
    qc.set_eval_date(as_of)
    calc = Calculator()

    # Build a synthetic 3M Term SOFR index projecting on the SOFR curve
    us_adj = ModifiedFollowingConvention("US")
    term_sofr_3m = TermRateIndex(
        name="TSOFR3M",
        term=Term(3, TermUnit.M, us_adj),
        currency=Currency.USD,
        spot_lag=2,
        rate_convention=SOFR_CONVENTION,
    )
    mkt = Market(
        as_of,
        risk_free_index=market.risk_free_index,
        curves={**market.curves, term_sofr_3m: market.get_index_curve(SOFR)},
    )
    ql_sofr_h = qc.ft_curve_to_ql_discount_curve(market.get_index_curve(SOFR))
    us_cal = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    ql_ibor = ql.IborIndex(
        "TSOFR3M",
        ql.Period(3, ql.Months),
        2,
        ql.USDCurrency(),
        us_cal,
        ql.ModifiedFollowing,
        False,
        ql.Actual360(),
        ql_sofr_h,
    )

    notional = 10_000_000.0
    start = SOFR.calendar.add_business_days(as_of, 2)
    term_3y = Term(3, TermUnit.Y, us_adj)

    rows = []
    for is_cap, strike in (
        (True, 0.045),
        (True, 0.055),
        (False, 0.040),
        (False, 0.045),
    ):
        ft_cf = (
            build_ft_cap(
                notional,
                strike,
                start,
                term_3y,
                PaymentFrequency.QUARTERLY,
                us_adj,
                term_sofr_3m,
                collateral_index=SOFR,
                skip_first_period=True,
            )
            if is_cap
            else build_ft_floor(
                notional,
                strike,
                start,
                term_3y,
                PaymentFrequency.QUARTERLY,
                us_adj,
                term_sofr_3m,
                collateral_index=SOFR,
                skip_first_period=True,
            )
        )
        future_caplets = tuple(c for c in ft_cf.caplets if c.fixing_date > as_of)
        from fintoolsom.derivatives.options.cap_floor import CapFloorOption

        ft_cf = CapFloorOption(future_caplets, is_cap=is_cap, is_buy=True)

        # Build matching QL caplets via exact dates and blackFormula / bachelierBlackFormula
        # AND via ql.Cap/ql.Floor with ql.BlackCapFloorEngine / ql.BachelierCapFloorEngine!
        ql_dates = [qc.to_ql_date(future_caplets[0].start_date)] + [
            qc.to_ql_date(c.end_date) for c in future_caplets
        ]
        ql_sched = ql.Schedule(ql_dates, us_cal, ql.ModifiedFollowing)
        ql_leg = ql.IborLeg([notional], ql_sched, ql_ibor, ql.Actual360())
        ql_inst = ql.Cap(ql_leg, [strike]) if is_cap else ql.Floor(ql_leg, [strike])

        for model_lbl, vol, vt, shift in (
            ("Bachelier (Normal 95bp)", 0.0095, RateVolType.NORMAL, 0.0),
            ("Black-76 (22% lognormal)", 0.22, RateVolType.SHIFTED_BLACK, 0.0),
            ("Shifted Black (15%, +3% shift)", 0.15, RateVolType.SHIFTED_BLACK, 0.03),
        ):
            ft_g = calc.get_cap_floor_greeks(
                ft_cf, mkt, Currency.USD, vol=vol, vol_type=vt, shift=shift
            )
            if vt == RateVolType.NORMAL:
                ov = ql.ConstantOptionletVolatility(
                    0, us_cal, ql.ModifiedFollowing, vol, ql.Actual365Fixed(), ql.Normal
                )
                eng = ql.BachelierCapFloorEngine(
                    ql_sofr_h, ql.OptionletVolatilityStructureHandle(ov)
                )
            else:
                ov = ql.ConstantOptionletVolatility(
                    0,
                    us_cal,
                    ql.ModifiedFollowing,
                    vol,
                    ql.Actual365Fixed(),
                    ql.ShiftedLognormal,
                    shift,
                )
                eng = ql.BlackCapFloorEngine(
                    ql_sofr_h, ql.OptionletVolatilityStructureHandle(ov)
                )
            ql_inst.setPricingEngine(eng)
            ql_mtm = float(ql_inst.NPV())

            rows.append(
                {
                    "instrument": f"{'Cap' if is_cap else 'Floor'} 3Y @ {strike:.2%}",
                    "model": model_lbl,
                    "ft_mtm_usd": ft_g.mtm,
                    "ql_mtm_usd": ql_mtm,
                    "diff_usd": ft_g.mtm - ql_mtm,
                    "diff_bps_notional": (ft_g.mtm - ql_mtm) / notional * 1e4,
                }
            )
    return pd.DataFrame(rows)


# ── 6. European Swaptions (Bachelier & Shifted Black) ────────────────────────


def compare_swaptions(snap: MarketSnapshot) -> pd.DataFrame:
    """Compare European Payer & Receiver Swaptions (Bachelier & Black-76) in FT vs QL."""
    market = snap.market
    as_of = snap.as_of
    qc.set_eval_date(as_of)
    calc = Calculator()

    ql_sofr_h = qc.ft_curve_to_ql_discount_curve(market.get_index_curve(SOFR))
    us_cal = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    us_adj = ModifiedFollowingConvention("US")
    ql_sofr_idx = ql.OvernightIndex(
        "SOFR", 0, ql.USDCurrency(), us_cal, ql.Actual360(), ql_sofr_h
    )
    notional = 10_000_000.0

    rows = []
    for exp_y, ten_y in ((1, 3), (2, 5), (5, 5)):
        expiry = us_adj.adjust(as_of + relativedelta(years=exp_y))
        swap_start = SOFR.calendar.add_business_days(expiry, 2)
        swap_term = Term(ten_y, TermUnit.Y, us_adj)

        # Compute ATM forward par swap rate first
        probe = Swaption.from_terms(
            notional,
            0.045,
            expiry,
            swap_term,
            SOFR,
            frequency=PaymentFrequency.ANNUAL,
            adj_convention=us_adj,
            payer=True,
            swap_start_date=swap_start,
            collateral_index=SOFR,
        )
        par_rate = float(
            calc.get_swaption_greeks(probe, market, Currency.USD, vol=0.009).forward
        )

        for payer, strike_shift in ((True, 0.0), (True, 0.0050), (False, -0.0050)):
            strike = par_rate + strike_shift
            ft_swpn = Swaption.from_terms(
                notional,
                strike,
                expiry,
                swap_term,
                SOFR,
                frequency=PaymentFrequency.ANNUAL,
                adj_convention=us_adj,
                payer=payer,
                swap_start_date=swap_start,
                collateral_index=SOFR,
            )

            # Build exact matching QL OvernightIndexedSwap + Swaption
            fix_leg = ft_swpn.fixed_leg
            ql_dates = [qc.to_ql_date(fix_leg.coupons[0].start_date)] + [
                qc.to_ql_date(c.end_date) for c in fix_leg.coupons
            ]
            ql_sched = ql.Schedule(ql_dates, us_cal, ql.ModifiedFollowing)
            ql_swap = ql.OvernightIndexedSwap(
                ql.Swap.Payer if payer else ql.Swap.Receiver,
                notional,
                ql_sched,
                strike,
                ql.Actual360(),
                ql_sofr_idx,
                0.0,
                0,
                ql.ModifiedFollowing,
                us_cal,
                True,
            )
            ql_swpn = ql.Swaption(ql_swap, ql.EuropeanExercise(qc.to_ql_date(expiry)))

            for model_lbl, vol, vt, shift in (
                ("Bachelier (90bp)", 0.0090, RateVolType.NORMAL, 0.0),
                ("Black-76 (20%)", 0.20, RateVolType.SHIFTED_BLACK, 0.0),
                ("Shifted Black (14%, +3%)", 0.14, RateVolType.SHIFTED_BLACK, 0.03),
            ):
                ft_g = calc.get_swaption_greeks(
                    ft_swpn, market, Currency.USD, vol=vol, vol_type=vt, shift=shift
                )
                if vt == RateVolType.NORMAL:
                    eng = ql.BachelierSwaptionEngine(
                        ql_sofr_h,
                        ql.QuoteHandle(ql.SimpleQuote(vol)),
                        ql.Actual365Fixed(),
                    )
                else:
                    eng = ql.BlackSwaptionEngine(
                        ql_sofr_h,
                        ql.QuoteHandle(ql.SimpleQuote(vol)),
                        ql.Actual365Fixed(),
                        shift,
                    )
                ql_swpn.setPricingEngine(eng)
                ql_mtm = float(ql_swpn.NPV())

                rows.append(
                    {
                        "swaption": f"{exp_y}Yx{ten_y}Y {'Payer' if payer else 'Rcvr'} ({strike_shift * 1e4:+.0f}bp)",
                        "model": model_lbl,
                        "par_pct": par_rate * 100.0,
                        "ft_mtm_usd": ft_g.mtm,
                        "ql_mtm_usd": ql_mtm,
                        "diff_usd": ft_g.mtm - ql_mtm,
                        "diff_bps_notional": (ft_g.mtm - ql_mtm) / notional * 1e4,
                    }
                )
    return pd.DataFrame(rows)


# ── 7. SABR Implied Volatility Smile ─────────────────────────────────────────


def compare_sabr_smile() -> pd.DataFrame:
    """Compare SABRModel log-normal & shifted implied vols against QuantLib."""
    fwd = 0.045
    expiries = (1.0, 5.0)
    strike_offsets = (-0.020, -0.010, -0.005, 0.0, 0.005, 0.010, 0.020)
    configs = [
        ("Lognormal SABR (beta=0.5)", 0.035, 0.5, -0.25, 0.40, 0.0),
        ("Lognormal SABR (beta=1.0)", 0.220, 1.0, -0.20, 0.35, 0.0),
        ("Shifted SABR (beta=0.5, shift=3%)", 0.040, 0.5, -0.30, 0.35, 0.03),
    ]

    rows = []
    for name, alpha, beta, rho, nu, shift in configs:
        model = SABRModel(alpha=alpha, beta=beta, rho=rho, nu=nu, shift=shift)
        for T in expiries:
            for off in strike_offsets:
                k = fwd + off
                ft_vol = float(
                    model.implied_vol(fwd, k, T, vol_type=RateVolType.SHIFTED_BLACK)
                )
                if shift == 0.0:
                    ql_vol = float(ql.sabrVolatility(k, fwd, T, alpha, beta, nu, rho))
                else:
                    ql_vol = float(
                        ql.shiftedSabrVolatility(k, fwd, T, alpha, beta, nu, rho, shift)
                    )
                rows.append(
                    {
                        "config": name,
                        "expiry_y": T,
                        "strike_offset_bps": off * 1e4,
                        "strike_pct": k * 100.0,
                        "ft_vol_pct": ft_vol * 100.0,
                        "ql_vol_pct": ql_vol * 100.0,
                        "diff_bps": (ft_vol - ql_vol) * 1e4,
                    }
                )
    return pd.DataFrame(rows)
