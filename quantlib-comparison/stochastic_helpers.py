"""Comparison helpers for Nelson-Siegel-Svensson, stochastic models, and Monte Carlo."""

from __future__ import annotations

from datetime import date, timedelta

from dateutil.relativedelta import relativedelta
import numpy as np
import pandas as pd
import QuantLib as ql

import ql_compat as qc  # ensures REPO_ROOT is on sys.path

from fintoolsom.dates import ActualActualICMA
from fintoolsom.fixedIncome import (
    InternationalBond,
)
from fintoolsom.models.NelsonSiegelSvensson import (
    HUMP_PEAK,
    NelsonSiegel,
    NelsonSiegelSvensson,
)
from fintoolsom.rates import (
    Compounded,
    Curve,
    ModelCurve,
    PillarCurve,
    Rate,
    RateConvention,
)

import bond_helpers as bh


# ═════════════════════════════════════════════════════════════════════════════
# SECTION A: NELSON-SIEGEL & NELSON-SIEGEL-SVENSSON
# ═════════════════════════════════════════════════════════════════════════════


def compare_nss_direct_formula(as_of: date) -> pd.DataFrame:
    """Verify exact zero-rate & DF equivalence under kappa = HUMP_PEAK / hump."""
    qc.set_eval_date(as_of)
    qd0 = qc.to_ql_date(as_of)
    max_d = qc.to_ql_date(as_of + relativedelta(years=35))

    b0, b1, b2, b3 = 0.055, -0.015, 0.025, -0.018
    lam, mu = 2.5, 8.0
    k1, k2 = HUMP_PEAK / lam, HUMP_PEAK / mu

    ft_ns = NelsonSiegel(b0, b1, b2, lam)
    ft_nss = NelsonSiegelSvensson(b0, b1, b2, b3, lam, mu)
    ft_ns_curve = ModelCurve(as_of, ft_ns, as_of + relativedelta(years=30))
    ft_nss_curve = ModelCurve(as_of, ft_nss, as_of + relativedelta(years=30))

    ql_ns = ql.FittedBondDiscountCurve(
        qd0,
        ql.NelsonSiegelFitting(),
        ql.Array([b0, b1, b2, k1]),
        max_d,
        ql.Actual365Fixed(),
    )
    ql_nss = ql.FittedBondDiscountCurve(
        qd0,
        ql.SvenssonFitting(),
        ql.Array([b0, b1, b2, b3, k1, k2]),
        max_d,
        ql.Actual365Fixed(),
    )

    rows = []
    for days in (30, 90, 180, 365, 730, 1095, 1825, 3650, 5475, 7300):
        d = as_of + timedelta(days=days)
        qd = qc.to_ql_date(d)
        t = days / 365.0
        for model_name, ft_crv, ql_crv in (
            ("Nelson-Siegel", ft_ns_curve, ql_ns),
            ("Nelson-Siegel-Svensson", ft_nss_curve, ql_nss),
        ):
            ft_df = float(ft_crv.get_df(d))
            ql_df = float(ql_crv.discount(qd))
            ft_r = -np.log(ft_df) / t
            ql_r = float(ql_crv.zeroRate(qd, ql.Actual365Fixed(), ql.Continuous).rate())
            rows.append(
                {
                    "model": model_name,
                    "t_years": t,
                    "ft_zero_pct": ft_r * 100.0,
                    "ql_zero_pct": ql_r * 100.0,
                    "zero_diff_bps": (ft_r - ql_r) * 1e4,
                    "df_diff": ft_df - ql_df,
                }
            )
    return pd.DataFrame(rows)


def compare_nss_fit_to_zero_curve(
    curve: PillarCurve,
    *,
    svensson: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Fit NS or NSS to a PillarCurve's knots in FT vs QL (using zero-coupon bond helpers)."""
    as_of = curve.curve_date
    qc.set_eval_date(as_of)
    qd0 = qc.to_ql_date(as_of)

    # 1. Fit in fintoolsom
    ft_model = NelsonSiegelSvensson() if svensson else NelsonSiegel()
    ft_model.calibrate_from_curve(curve)

    # 2. Fit in QuantLib using synthetic zero-coupon bonds at each pillar knot
    # Weighted by 1/t so minimizing PV error approximates minimizing zero-rate error!
    knots = [d for d in curve.knot_dates if d > as_of]
    helpers = []
    weights = []
    for d in knots:
        t = (d - as_of).days / 365.0
        df = float(curve.get_df(d))
        price = 100.0 * df
        zcb = ql.ZeroCouponBond(0, ql.NullCalendar(), 100.0, qc.to_ql_date(d))
        helpers.append(ql.BondHelper(ql.QuoteHandle(ql.SimpleQuote(price)), zcb))
        # dP/dr = -t * P => weight = 1 / (t * P) aligns QL PV-least-squares with FT zero-rate least-squares!
        weights.append(1.0 / (t * price))

    # Normalize weights
    w_arr = np.array(weights, dtype=float)
    w_arr /= np.mean(w_arr)
    method = (
        ql.SvenssonFitting(ql.Array(w_arr.tolist()))
        if svensson
        else ql.NelsonSiegelFitting(ql.Array(w_arr.tolist()))
    )
    # Seed QL with FT's fitted params mapped to kappa so QL's Simplex starts near global optimum
    if svensson:
        guess = ql.Array(
            [
                ft_model.b0,
                ft_model.b1,
                ft_model.b2,
                ft_model.b3,
                HUMP_PEAK / ft_model.lambda_,
                HUMP_PEAK / ft_model.mu_,
            ]
        )
    else:
        guess = ql.Array(
            [ft_model.b0, ft_model.b1, ft_model.b2, HUMP_PEAK / ft_model.lambda_]
        )

    ql_fitted = ql.FittedBondDiscountCurve(
        qd0, helpers, ql.Actual365Fixed(), method, 1e-12, 20000, guess
    )
    ql_fitted.enableExtrapolation()
    ql_params = list(ql_fitted.fitResults().solution())

    rows = []
    for d in knots:
        t = (d - as_of).days / 365.0
        qd = qc.to_ql_date(d)
        mkt_z = -np.log(float(curve.get_df(d))) / t
        ft_z = float(ft_model.get_rate(t))
        ql_z = float(ql_fitted.zeroRate(qd, ql.Actual365Fixed(), ql.Continuous).rate())
        rows.append(
            {
                "date": d,
                "t_years": t,
                "mkt_zero_pct": mkt_z * 100.0,
                "ft_zero_pct": ft_z * 100.0,
                "ql_zero_pct": ql_z * 100.0,
                "ft_err_bps": (ft_z - mkt_z) * 1e4,
                "ql_err_bps": (ql_z - mkt_z) * 1e4,
                "ft_vs_ql_bps": (ft_z - ql_z) * 1e4,
            }
        )

    if svensson:
        params = {
            "ft": {
                "b0": ft_model.b0,
                "b1": ft_model.b1,
                "b2": ft_model.b2,
                "b3": ft_model.b3,
                "lambda_yr": ft_model.lambda_,
                "mu_yr": ft_model.mu_,
            },
            "ql_mapped": {
                "b0": ql_params[0],
                "b1": ql_params[1],
                "b2": ql_params[2],
                "b3": ql_params[3],
                "lambda_yr": HUMP_PEAK / ql_params[4],
                "mu_yr": HUMP_PEAK / ql_params[5],
            },
        }
    else:
        params = {
            "ft": {
                "b0": ft_model.b0,
                "b1": ft_model.b1,
                "b2": ft_model.b2,
                "lambda_yr": ft_model.lambda_,
            },
            "ql_mapped": {
                "b0": ql_params[0],
                "b1": ql_params[1],
                "b2": ql_params[2],
                "lambda_yr": HUMP_PEAK / ql_params[3],
            },
        }
    return pd.DataFrame(rows), params


def compare_nss_fit_to_coupon_bonds(
    as_of: date,
    ref_curve: Curve,
    *,
    svensson: bool = True,
    duration_weighted: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit NS or NSS to a 12-bond coupon universe priced off ``ref_curve`` in FT vs QL."""
    qc.set_eval_date(as_of)
    qd0 = qc.to_ql_date(as_of)

    maturities_yr = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)
    # Realistic semi-annual US Treasury-style coupon bonds with staggered coupons
    coupon_rates = (
        0.042,
        0.044,
        0.045,
        0.046,
        0.047,
        0.048,
        0.049,
        0.050,
        0.051,
        0.052,
        0.053,
        0.054,
    )

    ft_bonds_irrs: list[tuple[InternationalBond, Rate]] = []
    ql_helpers = []
    ql_bonds = []
    bond_meta = []
    weights = []

    for y_mat, cpn in zip(maturities_yr, coupon_rates):
        spec = bh.BondConventionSpec(
            name=f"BOND_{y_mat}Y",
            currency="usd",
            coupon_rate=cpn,
            frequency=2,
            accrual_tf=ActualActualICMA(),
            yield_conv=RateConvention(Compounded(2), ActualActualICMA()),
            issue_date=as_of,
            maturity_date=as_of + relativedelta(years=y_mat),
        )
        ft_bond, ql_bond = bh.build_paired_bullet_bond(spec)
        # Price bond off ref_curve (exact clean price = dirty PV since settlement == issue)
        pv_mkt = float(ft_bond.get_present_value_zc(as_of, ref_curve))
        val = ft_bond.valuate(as_of, present_value=pv_mkt)
        ft_bonds_irrs.append((ft_bond, val.irr))
        ql_bonds.append(ql_bond)
        ql_helpers.append(
            ql.BondHelper(ql.QuoteHandle(ql.SimpleQuote(val.clean_price)), ql_bond)
        )
        # Weight = 1/|dPV/dIRR| when duration_weighted=True, else 1.0
        dv01 = abs(float(ft_bond.get_dv01(as_of, val.irr)))
        weights.append(1.0 / dv01 if duration_weighted else 1.0)
        bond_meta.append(
            {
                "bond": spec.name,
                "maturity_y": y_mat,
                "coupon_pct": cpn * 100.0,
                "mkt_clean": val.clean_price,
                "mkt_yield_pct": val.irr.rate * 100.0,
            }
        )

    # Fit in fintoolsom
    ft_model = NelsonSiegelSvensson() if svensson else NelsonSiegel()
    ft_errs = ft_model.calibrate_from_bonds(
        as_of, ft_bonds_irrs, duration_weighted=duration_weighted
    )
    ft_crv = ModelCurve(as_of, ft_model, as_of + relativedelta(years=25))

    # Fit in QuantLib
    w_arr = np.array(weights, dtype=float)
    w_arr /= np.mean(w_arr)
    ql_method = (
        ql.SvenssonFitting(ql.Array(w_arr.tolist()))
        if svensson
        else ql.NelsonSiegelFitting(ql.Array(w_arr.tolist()))
    )
    if svensson:
        guess = ql.Array(
            [
                ft_model.b0,
                ft_model.b1,
                ft_model.b2,
                ft_model.b3,
                HUMP_PEAK / ft_model.lambda_,
                HUMP_PEAK / ft_model.mu_,
            ]
        )
    else:
        guess = ql.Array(
            [ft_model.b0, ft_model.b1, ft_model.b2, HUMP_PEAK / ft_model.lambda_]
        )
    ql_fitted = ql.FittedBondDiscountCurve(
        qd0, ql_helpers, ql.Actual365Fixed(), ql_method, 1e-12, 20000, guess
    )
    ql_fitted.enableExtrapolation()
    ql_h = ql.YieldTermStructureHandle(ql_fitted)
    ql_eng = ql.DiscountingBondEngine(ql_h)
    ql_dc = ql.ActualActual(ql.ActualActual.ISMA)

    bond_rows = []
    for meta, (ft_bond, mkt_irr), ft_e, ql_bond in zip(
        bond_meta, ft_bonds_irrs, ft_errs, ql_bonds
    ):
        ql_bond.setPricingEngine(ql_eng)
        ql_clean = float(ql_bond.cleanPrice())
        ql_y = float(
            ql_bond.bondYield(
                ql.BondPrice(ql_clean, ql.BondPrice.Clean),
                ql_dc,
                ql.Compounded,
                ql.Semiannual,
                qd0,
                1e-12,
                200,
            )
        )
        ft_pv = float(ft_bond.get_present_value_zc(as_of, ft_crv))
        ft_y = float(ft_bond.valuate(as_of, present_value=ft_pv).irr.rate)
        bond_rows.append(
            {
                **meta,
                "ft_clean": ft_pv,
                "ql_clean": ql_clean,
                "clean_diff": ft_pv - ql_clean,
                "ft_err_bps": (ft_y - mkt_irr.rate) * 1e4,
                "ql_err_bps": (ql_y - mkt_irr.rate) * 1e4,
                "ft_vs_ql_y_bps": (ft_y - ql_y) * 1e4,
            }
        )

    # Compare fitted zero curve across dense grid 0.5Y..20Y
    curve_rows = []
    for months in range(6, 241, 6):
        d = as_of + relativedelta(months=months)
        t = (d - as_of).days / 365.0
        qd = qc.to_ql_date(d)
        mkt_z = -np.log(float(ref_curve.get_df(d))) / t
        ft_z = float(ft_model.get_rate(t))
        ql_z = float(ql_fitted.zeroRate(qd, ql.Actual365Fixed(), ql.Continuous).rate())
        curve_rows.append(
            {
                "t_years": t,
                "ref_zero_pct": mkt_z * 100.0,
                "ft_zero_pct": ft_z * 100.0,
                "ql_zero_pct": ql_z * 100.0,
                "ft_vs_ql_bps": (ft_z - ql_z) * 1e4,
            }
        )

    sol = list(ql_fitted.fitResults().solution())
    params = {
        "ft": ft_model.get_params(),
        "ql_raw": sol,
        "ql_mapped_humps": (
            [*sol[:4], HUMP_PEAK / sol[4], HUMP_PEAK / sol[5]]
            if svensson
            else [*sol[:3], HUMP_PEAK / sol[3]]
        ),
    }
    return pd.DataFrame(bond_rows), pd.DataFrame(curve_rows), params


# ═════════════════════════════════════════════════════════════════════════════
# SECTION B: ANALYTICAL STOCHASTIC MODELS (HW1F, G2++, VASICEK, CIR, GBM, HESTON)
# ═════════════════════════════════════════════════════════════════════════════


def _build_annual_swaption_pair(
    as_of: date,
    ql_curve_h: ql.YieldTermStructureHandle,
    expiry_yr: int,
    tenor_yr: int,
    strike: float,
    *,
    payer: bool = True,
):
    """Build identical Act/365 annual European swaptions in FT calibration and QL."""
    from fintoolsom.calibration.options import Swaption as CalSwaption

    # Exact Act/365 dates: expiry = 365*expiry_yr days, annual coupons 365 days apart
    times = tuple(float(expiry_yr + k) for k in range(tenor_yr + 1))
    accruals = tuple(1.0 for _ in range(tenor_yr))
    ft_swpn = CalSwaption(
        times=times, strike=strike, price=0.0, payer=payer, accruals=accruals
    )

    ql_dates = [
        qc.to_ql_date(as_of + timedelta(days=int(round(t * 365)))) for t in times
    ]
    ql_sched = ql.Schedule(ql_dates, ql.NullCalendar(), ql.Unadjusted)
    ql_ibor = ql.IborIndex(
        "ANN1Y",
        ql.Period(1, ql.Years),
        0,
        ql.USDCurrency(),
        ql.NullCalendar(),
        ql.Unadjusted,
        False,
        ql.Actual365Fixed(),
        ql_curve_h,
    )
    ql_swap = ql.VanillaSwap(
        ql.Swap.Payer if payer else ql.Swap.Receiver,
        1.0,
        ql_sched,
        strike,
        ql.Actual365Fixed(),
        ql_sched,
        ql_ibor,
        0.0,
        ql.Actual365Fixed(),
    )
    ql_swpn = ql.Swaption(ql_swap, ql.EuropeanExercise(ql_dates[0]))
    return ft_swpn, ql_swpn


def compare_hull_white_1f(
    sofr_curve: Curve,
    *,
    a: float = 0.08,
    sigma: float = 0.011,
) -> dict[str, pd.DataFrame]:
    """Compare HullWhite1F vs ql.HullWhite on bond options, caplets, and swaptions."""
    from fintoolsom.models import HullWhite1F

    as_of = sofr_curve.curve_date
    qc.set_eval_date(as_of)
    ql_h = qc.ft_curve_to_ql_discount_curve(sofr_curve)

    ft_hw = HullWhite1F(a=a, sigma=sigma).fit_curve(sofr_curve)
    ql_hw = ql.HullWhite(ql_h, a, sigma)

    # 1. Zero-coupon bond options (Calls & Puts) and caplets
    zcb_rows = []
    for t_exp, t_mat in ((1.0, 3.0), (2.0, 5.0), (3.0, 10.0), (5.0, 10.0)):
        fwd_p = float(ft_hw.get_df(t_mat) / ft_hw.get_df(t_exp))
        for strike_mult in (0.97, 1.00, 1.03):
            k = fwd_p * strike_mult
            for is_call, ql_t, lbl in (
                (True, ql.Option.Call, "Call"),
                (False, ql.Option.Put, "Put"),
            ):
                ft_px = float(ft_hw.bond_option(t_exp, t_mat, k, is_call=is_call))
                ql_px = float(ql_hw.discountBondOption(ql_t, k, t_exp, t_mat))
                zcb_rows.append(
                    {
                        "option": f"ZCB {lbl} {t_exp:.0f}Yx{t_mat:.0f}Y (K={k:.4f})",
                        "fintoolsom": ft_px,
                        "quantlib": ql_px,
                        "diff": ft_px - ql_px,
                    }
                )

    # Caplets & Floorlets
    for t_exp, tau in ((1.0, 0.5), (2.0, 0.5), (5.0, 0.5)):
        t_mat = t_exp + tau
        fwd_r = (float(ft_hw.get_df(t_exp) / ft_hw.get_df(t_mat)) - 1.0) / tau
        for is_cap in (True, False):
            k = fwd_r + (0.0025 if is_cap else -0.0025)
            ft_px = float(ft_hw.caplet(t_exp, t_mat, k, accrual=tau, is_cap=is_cap))
            scale = 1.0 + k * tau
            ql_px = scale * float(
                ql_hw.discountBondOption(
                    ql.Option.Put if is_cap else ql.Option.Call,
                    1.0 / scale,
                    t_exp,
                    t_mat,
                )
            )
            zcb_rows.append(
                {
                    "option": f"{'Caplet' if is_cap else 'Floorlet'} {t_exp:.0f}Yx{t_mat:.1f}Y (K={k:.2%})",
                    "fintoolsom": ft_px,
                    "quantlib": ql_px,
                    "diff": ft_px - ql_px,
                }
            )

    # 2. European Swaptions (Jamshidian decomposition)
    jam_eng = ql.JamshidianSwaptionEngine(ql_hw, ql_h)
    swpn_rows = []
    for exp_y, ten_y in ((1, 3), (2, 5), (3, 5), (5, 5)):
        # Compute ATM forward par swap rate on Act/365 annual schedule
        p0 = float(ft_hw.get_df(float(exp_y)))
        ps = [float(ft_hw.get_df(float(exp_y + j))) for j in range(1, ten_y + 1)]
        par = (p0 - ps[-1]) / sum(ps)
        for payer, shift in ((True, 0.0), (True, 0.005), (False, -0.005)):
            strike = par + shift
            ft_s, ql_s = _build_annual_swaption_pair(
                as_of, ql_h, exp_y, ten_y, strike, payer=payer
            )
            ft_px = float(ft_s.value(ft_hw))
            ql_s.setPricingEngine(jam_eng)
            ql_px = float(ql_s.NPV())
            swpn_rows.append(
                {
                    "swaption": f"{exp_y}Yx{ten_y}Y {'Payer' if payer else 'Rcvr'} ({shift * 1e4:+.0f}bp)",
                    "par_pct": par * 100.0,
                    "fintoolsom_bps": ft_px * 1e4,
                    "quantlib_bps": ql_px * 1e4,
                    "diff_bps": (ft_px - ql_px) * 1e4,
                }
            )

    return {
        "bond_options_caplets": pd.DataFrame(zcb_rows),
        "swaptions": pd.DataFrame(swpn_rows),
    }


def compare_g2_plus_plus(
    sofr_curve: Curve,
    *,
    a: float = 0.08,
    b: float = 0.50,
    sigma: float = 0.010,
    eta: float = 0.008,
    rho: float = -0.60,
) -> dict[str, pd.DataFrame]:
    """Compare G2PlusPlus vs ql.G2 on conditional ZCBs, ZCB options, and swaptions."""
    from fintoolsom.models import G2PlusPlus

    as_of = sofr_curve.curve_date
    qc.set_eval_date(as_of)
    ql_h = qc.ft_curve_to_ql_discount_curve(sofr_curve)

    ft_g2 = G2PlusPlus(a=a, b=b, sigma=sigma, eta=eta, rho=rho).fit_curve(sofr_curve)
    ql_g2 = ql.G2(ql_h, a, sigma, b, eta, rho)

    # 1. Conditional ZCB prices P(t, T | x, y)
    zcb_state_rows = []
    for t, T in ((1.0, 2.0), (1.0, 5.0), (2.0, 10.0), (5.0, 10.0)):
        for x, y in ((-0.012, 0.008), (0.0, 0.0), (0.015, -0.010)):
            ft_p = float(ft_g2.bond_price(t, T, [x, y]))
            ql_p = float(ql_g2.discountBond(t, T, ql.Array([x, y])))
            zcb_state_rows.append(
                {
                    "horizon": f"P({t:.0f},{T:.0f})",
                    "state": f"({x:+.3f}, {y:+.3f})",
                    "fintoolsom": ft_p,
                    "quantlib": ql_p,
                    "diff": ft_p - ql_p,
                }
            )

    # 2. Analytical ZCB options & caplets
    opt_rows = []
    for t_exp, t_mat in ((1.0, 3.0), (2.0, 5.0), (5.0, 10.0)):
        fwd_p = float(ft_g2.get_df(t_mat) / ft_g2.get_df(t_exp))
        for is_call, ql_t, lbl in (
            (True, ql.Option.Call, "Call"),
            (False, ql.Option.Put, "Put"),
        ):
            ft_px = float(ft_g2.bond_option(t_exp, t_mat, fwd_p, is_call=is_call))
            ql_px = float(ql_g2.discountBondOption(ql_t, fwd_p, t_exp, t_mat))
            opt_rows.append(
                {
                    "option": f"ZCB {lbl} {t_exp:.0f}Yx{t_mat:.0f}Y ATM",
                    "fintoolsom": ft_px,
                    "quantlib": ql_px,
                    "diff": ft_px - ql_px,
                }
            )

    # 3. European Swaptions (Gauss-Hermite in FT vs ql.G2SwaptionEngine in QL)
    g2_eng = ql.G2SwaptionEngine(ql_g2, 6.0, 64)
    swpn_rows = []
    for exp_y, ten_y in ((1, 3), (2, 5), (3, 5), (5, 5)):
        p0 = float(ft_g2.get_df(float(exp_y)))
        ps = [float(ft_g2.get_df(float(exp_y + j))) for j in range(1, ten_y + 1)]
        par = (p0 - ps[-1]) / sum(ps)
        for payer, shift in ((True, 0.0), (True, 0.005), (False, -0.005)):
            strike = par + shift
            ft_s, ql_s = _build_annual_swaption_pair(
                as_of, ql_h, exp_y, ten_y, strike, payer=payer
            )
            ft_px = float(ft_s.value(ft_g2))
            ql_s.setPricingEngine(g2_eng)
            ql_px = float(ql_s.NPV())
            swpn_rows.append(
                {
                    "swaption": f"{exp_y}Yx{ten_y}Y {'Payer' if payer else 'Rcvr'} ({shift * 1e4:+.0f}bp)",
                    "fintoolsom_bps": ft_px * 1e4,
                    "quantlib_bps": ql_px * 1e4,
                    "diff_bps": (ft_px - ql_px) * 1e4,
                }
            )

    return {
        "conditional_zcb": pd.DataFrame(zcb_state_rows),
        "bond_options": pd.DataFrame(opt_rows),
        "swaptions": pd.DataFrame(swpn_rows),
    }


def compare_vasicek_and_cir() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Vasicek & CIR zero-bond curves and CIR analytical bond options."""
    from fintoolsom.models import CIR, Vasicek

    r0, a_v, th_v, s_v = 0.042, 0.25, 0.052, 0.012
    ft_vas = Vasicek(a=a_v, theta=th_v, sigma=s_v, r0=r0)
    ql_vas = ql.Vasicek(r0, a_v, th_v, s_v, 0.0)

    a_c, th_c, s_c = 0.35, 0.052, 0.060
    ft_cir = CIR(a=a_c, theta=th_c, sigma=s_c, x0=r0)
    ql_cir = ql.CoxIngersollRoss(r0, th_c, a_c, s_c)

    term_rows = []
    for T in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        for name, ft_p, ql_p in (
            (
                "Vasicek",
                float(ft_vas.bond_price(0.0, T, ft_vas.initial_state)),
                float(ql_vas.discountBond(0.0, T, r0)),
            ),
            (
                "CIR",
                float(ft_cir.bond_price(0.0, T, ft_cir.initial_state)),
                float(ql_cir.discountBond(0.0, T, r0)),
            ),
        ):
            term_rows.append(
                {
                    "model": name,
                    "T_years": T,
                    "fintoolsom_df": ft_p,
                    "quantlib_df": ql_p,
                    "df_diff": ft_p - ql_p,
                    "zero_diff_bps": (-np.log(ft_p) / T + np.log(ql_p) / T) * 1e4,
                }
            )

    cir_opt_rows = []
    for t_exp, t_mat in ((1.0, 3.0), (2.0, 5.0), (3.0, 8.0)):
        fwd_p = float(ft_cir.get_df(t_mat) / ft_cir.get_df(t_exp))
        for is_call, ql_t, lbl in (
            (True, ql.Option.Call, "Call"),
            (False, ql.Option.Put, "Put"),
        ):
            ft_px = float(ft_cir.bond_option(t_exp, t_mat, fwd_p, is_call=is_call))
            ql_px = float(ql_cir.discountBondOption(ql_t, fwd_p, t_exp, t_mat))
            cir_opt_rows.append(
                {
                    "option": f"CIR ZCB {lbl} {t_exp:.0f}Yx{t_mat:.0f}Y ATM",
                    "fintoolsom": ft_px,
                    "quantlib": ql_px,
                    "diff": ft_px - ql_px,
                }
            )
    return pd.DataFrame(term_rows), pd.DataFrame(cir_opt_rows)


def compare_heston_fx(
    as_of: date,
    *,
    spot: float = 1013.68,
    r_d: float = 0.052,
    r_f: float = 0.043,
    v0: float = 0.018,
    kappa: float = 2.0,
    theta: float = 0.022,
    xi: float = 0.40,
    rho: float = -0.45,
) -> pd.DataFrame:
    """Compare HestonFX (Lewis Fourier) vs ql.HestonModel + ql.AnalyticHestonEngine."""
    from fintoolsom.models import HestonFX

    qc.set_eval_date(as_of)
    qd0 = qc.to_ql_date(as_of)
    dom_h = ql.YieldTermStructureHandle(ql.FlatForward(qd0, r_d, ql.Actual365Fixed()))
    for_h = ql.YieldTermStructureHandle(ql.FlatForward(qd0, r_f, ql.Actual365Fixed()))

    hproc = ql.HestonProcess(
        dom_h, for_h, ql.QuoteHandle(ql.SimpleQuote(spot)), v0, kappa, theta, xi, rho
    )
    hmod = ql.HestonModel(hproc)
    heng = ql.AnalyticHestonEngine(hmod)
    ft_hest = HestonFX(v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho)

    rows = []
    for days, t_lbl in ((90, "3M"), (365, "1Y"), (1095, "3Y")):
        T = days / 365.0
        mat = qc.to_ql_date(as_of + timedelta(days=days))
        df_d, df_f = float(np.exp(-r_d * T)), float(np.exp(-r_f * T))
        fwd = spot * df_f / df_d
        for m in (0.85, 0.95, 1.00, 1.05, 1.15):
            k = round(fwd * m, 2)
            for is_call, ql_t, lbl in (
                (True, ql.Option.Call, "Call"),
                (False, ql.Option.Put, "Put"),
            ):
                ft_px = float(ft_hest.option_price(T, fwd, k, df=df_d, is_call=is_call))
                opt = ql.VanillaOption(
                    ql.PlainVanillaPayoff(ql_t, k), ql.EuropeanExercise(mat)
                )
                opt.setPricingEngine(heng)
                ql_px = float(opt.NPV())
                rows.append(
                    {
                        "tenor": t_lbl,
                        "type": lbl,
                        "moneyness": m,
                        "strike": k,
                        "fintoolsom": ft_px,
                        "quantlib": ql_px,
                        "diff": ft_px - ql_px,
                        "rel_diff": abs(ft_px - ql_px) / max(abs(ql_px), 1e-8),
                    }
                )
    return pd.DataFrame(rows)


def compare_hw_swaption_calibration(
    sofr_curve: Curve,
    *,
    normal_vols_bps: dict[tuple[int, int], float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Calibrate HullWhite1F (a, sigma) to ATM European swaptions in FT vs QL."""
    from fintoolsom.calibration import MarketCalibrator
    from fintoolsom.models import HullWhite1F, bachelier_price

    if normal_vols_bps is None:
        normal_vols_bps = {
            (1, 2): 98.0,
            (1, 5): 89.0,
            (2, 3): 90.0,
            (2, 5): 85.5,
            (3, 5): 82.0,
            (5, 5): 77.5,
        }

    as_of = sofr_curve.curve_date
    qc.set_eval_date(as_of)
    ql_h = qc.ft_curve_to_ql_discount_curve(sofr_curve)

    ft_targets = []
    ql_helpers = []
    meta = []
    ql_ibor = ql.IborIndex(
        "ANN1Y",
        ql.Period(1, ql.Years),
        0,
        ql.USDCurrency(),
        ql.NullCalendar(),
        ql.Unadjusted,
        False,
        ql.Actual365Fixed(),
        ql_h,
    )

    for (exp_y, ten_y), nvol_bps in normal_vols_bps.items():
        nvol = nvol_bps * 1e-4
        p0 = float(sofr_curve.get_df(as_of + timedelta(days=365 * exp_y)))
        ps = [
            float(sofr_curve.get_df(as_of + timedelta(days=365 * (exp_y + j))))
            for j in range(1, ten_y + 1)
        ]
        annuity = sum(ps)
        par = (p0 - ps[-1]) / annuity
        mkt_px = float(annuity * bachelier_price(par, par, float(exp_y), nvol, True))

        ft_s, ql_s = _build_annual_swaption_pair(
            as_of, ql_h, exp_y, ten_y, par, payer=True
        )
        from dataclasses import replace as dc_replace

        ft_targets.append(dc_replace(ft_s, price=mkt_px, weight=1.0))

        h = ql.SwaptionHelper(
            ql.Period(exp_y, ql.Years),
            ql.Period(ten_y, ql.Years),
            ql.QuoteHandle(ql.SimpleQuote(nvol)),
            ql_ibor,
            ql.Period(1, ql.Years),
            ql.Actual365Fixed(),
            ql.Actual365Fixed(),
            ql_h,
            ql.BlackCalibrationHelper.PriceError,
            ql.nullDouble(),
            1.0,
            ql.Normal,
        )
        ql_helpers.append(h)
        meta.append((exp_y, ten_y, nvol_bps, par, mkt_px))

    # Calibrate in fintoolsom
    cal_res = MarketCalibrator().calibrate(
        HullWhite1F(a=0.05, sigma=0.01), sofr_curve, ft_targets
    )
    ft_hw = cal_res.model

    # Calibrate in QuantLib with JamshidianSwaptionEngine + LevenbergMarquardt
    ql_hw = ql.HullWhite(ql_h, 0.05, 0.01)
    jam = ql.JamshidianSwaptionEngine(ql_hw, ql_h)
    for h in ql_helpers:
        h.setPricingEngine(jam)
    ql_hw.calibrate(
        ql_helpers,
        ql.LevenbergMarquardt(),
        ql.EndCriteria(1000, 100, 1e-10, 1e-10, 1e-10),
    )
    ql_a, ql_sigma = [float(x) for x in ql_hw.params()]

    rows = []
    for (exp_y, ten_y, nvol_bps, par, mkt_px), ft_t, h in zip(
        meta, ft_targets, ql_helpers
    ):
        ft_mod = float(ft_t.value(ft_hw))
        ql_mod = float(h.modelValue())
        rows.append(
            {
                "swaption": f"{exp_y}Yx{ten_y}Y ATM",
                "mkt_nvol_bps": nvol_bps,
                "mkt_px_bps": mkt_px * 1e4,
                "ft_px_bps": ft_mod * 1e4,
                "ql_px_bps": ql_mod * 1e4,
                "ft_err_bps": (ft_mod - mkt_px) * 1e4,
                "ql_err_bps": (ql_mod - mkt_px) * 1e4,
                "ft_vs_ql_bps": (ft_mod - ql_mod) * 1e4,
            }
        )

    params = {
        "ft": {"a": float(ft_hw.a), "sigma": float(ft_hw.sigma)},
        "ql": {"a": ql_a, "sigma": ql_sigma},
    }
    return pd.DataFrame(rows), params


# ═════════════════════════════════════════════════════════════════════════════
# SECTION C: MONTE CARLO SCENARIOS, VALUATION & COUNTERPARTY EXPOSURE (XVA)
# ═════════════════════════════════════════════════════════════════════════════


def _ql_hw_paths(
    ql_curve_h: ql.YieldTermStructureHandle,
    a: float,
    sigma: float,
    grid_times: np.ndarray,
    n_paths: int,
    *,
    substeps_per_period: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate QuantLib HullWhiteProcess paths and trapezoidal stochastic DFs.

    Returns ``(r_paths, df_paths)`` each of shape ``(len(grid_times), n_paths)``,
    where ``grid_times[0] == 0.0``.
    """
    # Build refined time grid containing exact grid_times
    fine_times = [0.0]
    keep_idx = [0]
    for t0, t1 in zip(grid_times[:-1], grid_times[1:]):
        for s in range(1, substeps_per_period + 1):
            fine_times.append(float(t0 + (t1 - t0) * s / substeps_per_period))
        keep_idx.append(len(fine_times) - 1)

    tgrid = ql.TimeGrid(fine_times)
    proc = ql.HullWhiteProcess(ql_curve_h, a, sigma)
    n_steps = len(fine_times) - 1
    rng = ql.GaussianRandomSequenceGenerator(
        ql.UniformRandomSequenceGenerator(n_steps, ql.UniformRandomGenerator(seed))
    )
    gen = ql.GaussianPathGenerator(proc, tgrid, rng, False)

    dt = np.diff(fine_times)
    r_out = np.empty((len(grid_times), n_paths), dtype=float)
    df_out = np.empty((len(grid_times), n_paths), dtype=float)
    keep = np.array(keep_idx, dtype=int)

    for p in range(n_paths):
        path = np.array(gen.next().value(), dtype=float)
        # Trapezoidal integration of r(t) for stochastic discount factor exp(-int r ds)
        integ = np.empty(len(fine_times), dtype=float)
        integ[0] = 0.0
        integ[1:] = np.cumsum(0.5 * (path[:-1] + path[1:]) * dt)
        r_out[:, p] = path[keep]
        df_out[:, p] = np.exp(-integ[keep])
    return r_out, df_out


def compare_mc_hull_white_1f(
    snap,
    *,
    a: float = 0.08,
    sigma: float = 0.011,
    n_paths: int = 4000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Compare Hull-White 1F Monte Carlo in fintoolsom vs QuantLib."""
    from fintoolsom.models import HullWhite1F
    from fintoolsom.simulation import MarketSimulator, ModelSet
    from market_checks.build_quotes import SOFR

    as_of = snap.as_of
    sofr_crv = snap.market.get_index_curve(SOFR)
    qc.set_eval_date(as_of)
    ql_h = qc.ft_curve_to_ql_discount_curve(sofr_crv)
    ql_hw = ql.HullWhite(ql_h, a, sigma)

    # Quarterly dates 0..5Y (exact multiples of 91.25d -> use 1Y..5Y exact 365*k days)
    horizons_yr = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    dates = [as_of + timedelta(days=int(round(t * 365))) for t in horizons_yr]
    grid_times = np.array(
        [0.0] + [(d - as_of).days / 365.0 for d in dates], dtype=float
    )

    # 1. fintoolsom MarketSimulator
    ft_hw = HullWhite1F(a=a, sigma=sigma).fit_curve(sofr_crv)
    spec = ModelSet().add_curve(SOFR, HullWhite1F(a=a, sigma=sigma))
    sim = MarketSimulator(spec).simulate(
        snap.market, dates, n_paths, measure="Q", seed=seed
    )

    # 2. QuantLib HullWhiteProcess
    ql_r, ql_df = _ql_hw_paths(
        ql_h, a, sigma, grid_times, n_paths, substeps_per_period=8, seed=seed
    )

    # A. Martingale check: E^Q[D(0, T)] vs P_mkt(0, T)
    mart_rows = []
    for i, (d, t) in enumerate(zip(dates, grid_times[1:]), start=1):
        mkt_p = float(sofr_crv.get_df(d))
        ft_d = sim.discounts[SOFR][d]
        ql_d = ql_df[i]
        ft_mean, ft_se = float(ft_d.mean()), float(ft_d.std(ddof=1) / np.sqrt(n_paths))
        ql_mean, ql_se = float(ql_d.mean()), float(ql_d.std(ddof=1) / np.sqrt(n_paths))
        mart_rows.append(
            {
                "T_years": t,
                "market_df": mkt_p,
                "ft_mc_df": ft_mean,
                "ft_err_bps": (-np.log(ft_mean) / t + np.log(mkt_p) / t) * 1e4,
                "ft_z_score": (ft_mean - mkt_p) / max(ft_se, 1e-12),
                "ql_mc_df": ql_mean,
                "ql_err_bps": (-np.log(ql_mean) / t + np.log(mkt_p) / t) * 1e4,
                "ql_z_score": (ql_mean - mkt_p) / max(ql_se, 1e-12),
            }
        )

    # B. Distribution of 3Y zero rate observed at t = 2Y (P(2, 5))
    idx_2y = horizons_yr.index(2.0) + 1
    d_2y = dates[idx_2y - 1]
    t_2y = grid_times[idx_2y]
    t_5y = t_2y + 3.0

    ft_x2 = sim.states[d_2y][:, 0]
    ft_p25 = ft_hw.bond_price(t_2y, t_5y, ft_x2[:, None])
    ft_z25 = -np.log(ft_p25) / 3.0

    ql_p25 = np.array(
        [float(ql_hw.discountBond(t_2y, t_5y, float(r))) for r in ql_r[idx_2y]]
    )
    ql_z25 = -np.log(ql_p25) / 3.0

    dist_rows = []
    for stat_name, fn in (
        ("Mean (%)", lambda x: float(np.mean(x)) * 100.0),
        ("Std (bps)", lambda x: float(np.std(x, ddof=1)) * 1e4),
        ("P5 (%)", lambda x: float(np.quantile(x, 0.05)) * 100.0),
        ("P50 (%)", lambda x: float(np.quantile(x, 0.50)) * 100.0),
        ("P95 (%)", lambda x: float(np.quantile(x, 0.95)) * 100.0),
    ):
        dist_rows.append(
            {
                "statistic": stat_name,
                "fintoolsom_mc": fn(ft_z25),
                "quantlib_mc": fn(ql_z25),
                "diff": fn(ft_z25) - fn(ql_z25),
            }
        )

    # C. MC pricing vs exact analytical benchmark:
    # (1) 2Yx5Y ZCB Call ATM, (2) 2Yx3Y Annual Payer Swaption ATM
    fwd_p25 = float(ft_hw.get_df(t_5y) / ft_hw.get_df(t_2y))
    ana_zcb = float(ft_hw.bond_option(t_2y, t_5y, fwd_p25, True))
    ft_pay_zcb = sim.discounts[SOFR][d_2y] * np.maximum(ft_p25 - fwd_p25, 0.0)
    ql_pay_zcb = ql_df[idx_2y] * np.maximum(ql_p25 - fwd_p25, 0.0)

    # 2Yx3Y Payer Swaption ATM
    ps = [float(ft_hw.get_df(t_2y + j)) for j in (1.0, 2.0, 3.0)]
    par_2x3 = (float(ft_hw.get_df(t_2y)) - ps[-1]) / sum(ps)
    ft_s, ql_s = _build_annual_swaption_pair(as_of, ql_h, 2, 3, par_2x3, payer=True)
    ana_swpn = float(ft_s.value(ft_hw))

    ft_ps_path = np.column_stack(
        [ft_hw.bond_price(t_2y, t_2y + j, ft_x2[:, None]) for j in (1.0, 2.0, 3.0)]
    )
    ft_sw_val = (1.0 - ft_ps_path[:, -1]) - par_2x3 * ft_ps_path.sum(axis=1)
    ft_pay_swpn = sim.discounts[SOFR][d_2y] * np.maximum(ft_sw_val, 0.0)

    ql_ps_path = np.column_stack(
        [
            [float(ql_hw.discountBond(t_2y, t_2y + j, float(r))) for r in ql_r[idx_2y]]
            for j in (1.0, 2.0, 3.0)
        ]
    )
    ql_sw_val = (1.0 - ql_ps_path[:, -1]) - par_2x3 * ql_ps_path.sum(axis=1)
    ql_pay_swpn = ql_df[idx_2y] * np.maximum(ql_sw_val, 0.0)

    pricing_rows = [
        {
            "instrument": "ZCB Call 2Yx5Y ATM",
            "analytic_bps": ana_zcb * 1e4,
            "ft_mc_bps": float(ft_pay_zcb.mean()) * 1e4,
            "ft_se_bps": float(ft_pay_zcb.std(ddof=1) / np.sqrt(n_paths)) * 1e4,
            "ql_mc_bps": float(ql_pay_zcb.mean()) * 1e4,
            "ql_se_bps": float(ql_pay_zcb.std(ddof=1) / np.sqrt(n_paths)) * 1e4,
        },
        {
            "instrument": "Payer Swaption 2Yx3Y ATM",
            "analytic_bps": ana_swpn * 1e4,
            "ft_mc_bps": float(ft_pay_swpn.mean()) * 1e4,
            "ft_se_bps": float(ft_pay_swpn.std(ddof=1) / np.sqrt(n_paths)) * 1e4,
            "ql_mc_bps": float(ql_pay_swpn.mean()) * 1e4,
            "ql_se_bps": float(ql_pay_swpn.std(ddof=1) / np.sqrt(n_paths)) * 1e4,
        },
    ]

    return {
        "martingale": pd.DataFrame(mart_rows),
        "rate_distribution": pd.DataFrame(dist_rows),
        "mc_pricing": pd.DataFrame(pricing_rows),
        "ft_z25": ft_z25,
        "ql_z25": ql_z25,
    }


def compare_mc_g2_plus_plus(
    snap,
    *,
    a: float = 0.08,
    b: float = 0.50,
    sigma: float = 0.010,
    eta: float = 0.008,
    rho: float = -0.60,
    n_paths: int = 4000,
    seed: int = 42,
) -> dict[str, object]:
    """Compare G2++ two-factor Monte Carlo in fintoolsom vs ql.G2Process."""
    from fintoolsom.models import G2PlusPlus
    from fintoolsom.simulation import MarketSimulator, ModelSet
    from market_checks.build_quotes import SOFR

    as_of = snap.as_of
    sofr_crv = snap.market.get_index_curve(SOFR)
    qc.set_eval_date(as_of)
    ql_h = qc.ft_curve_to_ql_discount_curve(sofr_crv)
    ql_g2 = ql.G2(ql_h, a, sigma, b, eta, rho)

    horizons_yr = [1.0, 2.0, 3.0, 5.0]
    dates = [as_of + timedelta(days=int(round(t * 365))) for t in horizons_yr]
    grid_times = np.array(
        [0.0] + [(d - as_of).days / 365.0 for d in dates], dtype=float
    )

    # fintoolsom simulation
    ft_g2 = G2PlusPlus(a=a, b=b, sigma=sigma, eta=eta, rho=rho).fit_curve(sofr_crv)
    spec = ModelSet().add_curve(
        SOFR, G2PlusPlus(a=a, b=b, sigma=sigma, eta=eta, rho=rho)
    )
    sim = MarketSimulator(spec).simulate(
        snap.market, dates, n_paths, measure="Q", seed=seed
    )

    # QuantLib G2Process simulation (2 factors x, y)
    tgrid = ql.TimeGrid(grid_times.tolist())
    g2_proc = ql.G2Process(a, sigma, b, eta, rho)
    n_steps = len(grid_times) - 1
    rng = ql.GaussianRandomSequenceGenerator(
        ql.UniformRandomSequenceGenerator(2 * n_steps, ql.UniformRandomGenerator(seed))
    )
    gen = ql.GaussianMultiPathGenerator(g2_proc, tgrid, rng, False)

    idx_2y = horizons_yr.index(2.0)
    d_2y = dates[idx_2y]
    t_2y = grid_times[idx_2y + 1]

    ql_xy2 = np.empty((n_paths, 2), dtype=float)
    for p in range(n_paths):
        mp = gen.next().value()
        ql_xy2[p, 0] = mp[0][idx_2y + 1]
        ql_xy2[p, 1] = mp[1][idx_2y + 1]

    ft_xy2 = sim.states[d_2y]

    # Compare 2Y zero, 10Y zero, and 10Y-2Y curve slope observed at t = 2Y
    ft_z2 = -np.log(ft_g2.bond_price(t_2y, t_2y + 2.0, ft_xy2)) / 2.0
    ft_z10 = -np.log(ft_g2.bond_price(t_2y, t_2y + 10.0, ft_xy2)) / 10.0
    ft_slope = (ft_z10 - ft_z2) * 1e4  # bps

    ql_z2 = np.array(
        [
            -np.log(float(ql_g2.discountBond(t_2y, t_2y + 2.0, ql.Array(xy.tolist()))))
            / 2.0
            for xy in ql_xy2
        ]
    )
    ql_z10 = np.array(
        [
            -np.log(float(ql_g2.discountBond(t_2y, t_2y + 10.0, ql.Array(xy.tolist()))))
            / 10.0
            for xy in ql_xy2
        ]
    )
    ql_slope = (ql_z10 - ql_z2) * 1e4

    rows = [
        {
            "metric": "Corr(x_2Y, y_2Y)",
            "fintoolsom": float(np.corrcoef(ft_xy2[:, 0], ft_xy2[:, 1])[0, 1]),
            "quantlib": float(np.corrcoef(ql_xy2[:, 0], ql_xy2[:, 1])[0, 1]),
        },
        {
            "metric": "2Y Zero @ t=2Y Mean (%)",
            "fintoolsom": float(ft_z2.mean() * 100),
            "quantlib": float(ql_z2.mean() * 100),
        },
        {
            "metric": "2Y Zero @ t=2Y Std (bps)",
            "fintoolsom": float(ft_z2.std(ddof=1) * 1e4),
            "quantlib": float(ql_z2.std(ddof=1) * 1e4),
        },
        {
            "metric": "10Y Zero @ t=2Y Mean (%)",
            "fintoolsom": float(ft_z10.mean() * 100),
            "quantlib": float(ql_z10.mean() * 100),
        },
        {
            "metric": "10Y Zero @ t=2Y Std (bps)",
            "fintoolsom": float(ft_z10.std(ddof=1) * 1e4),
            "quantlib": float(ql_z10.std(ddof=1) * 1e4),
        },
        {
            "metric": "Slope (10Y-2Y) Mean (bps)",
            "fintoolsom": float(ft_slope.mean()),
            "quantlib": float(ql_slope.mean()),
        },
        {
            "metric": "Slope (10Y-2Y) Std (bps)",
            "fintoolsom": float(ft_slope.std(ddof=1)),
            "quantlib": float(ql_slope.std(ddof=1)),
        },
    ]
    df = pd.DataFrame(rows)
    df["diff"] = df["fintoolsom"] - df["quantlib"]

    # Martingale check on fintoolsom G2++ DFs
    mart = []
    for d, t in zip(dates, grid_times[1:]):
        mkt_p = float(sofr_crv.get_df(d))
        ft_d = sim.discounts[SOFR][d]
        m, se = float(ft_d.mean()), float(ft_d.std(ddof=1) / np.sqrt(n_paths))
        mart.append(
            {
                "T_years": t,
                "market_df": mkt_p,
                "ft_g2_mc_df": m,
                "err_bps": (-np.log(m) / t + np.log(mkt_p) / t) * 1e4,
                "z_score": (m - mkt_p) / max(se, 1e-12),
            }
        )
    return {
        "summary": df,
        "martingale": pd.DataFrame(mart),
        "ft_slope": ft_slope,
        "ql_slope": ql_slope,
    }


def compare_mc_correlated_ir_fx(
    snap,
    *,
    n_paths: int = 4000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Compare correlated multi-asset IR (ICP, USD|ICP) + FX (USDCLP) MC vs QuantLib."""
    from fintoolsom.market import Currency
    from fintoolsom.models import GBM, HullWhite1F
    from fintoolsom.simulation import MarketSimulator, ModelSet
    from market_checks.build_quotes import ICP
    from market_snapshot import USDCLP

    as_of = snap.as_of
    market = snap.market
    qc.set_eval_date(as_of)

    icp_crv = market.get_index_curve(ICP)
    usd_crv = market.get_discount_curve(Currency.USD)
    spot = market.get_cash_fx_rate(USDCLP).value

    a_d, sig_d = 0.12, 0.012
    a_f, sig_f = 0.08, 0.010
    sig_fx = 0.135
    # Correlation matrix: [ICP, USD|ICP, USDCLP]
    corr = np.array(
        [
            [1.00, 0.45, 0.25],
            [0.45, 1.00, -0.15],
            [0.25, -0.15, 1.00],
        ]
    )

    horizons_yr = [0.5, 1.0, 2.0, 3.0]
    dates = [as_of + timedelta(days=int(round(t * 365))) for t in horizons_yr]
    grid_times = np.array(
        [0.0] + [(d - as_of).days / 365.0 for d in dates], dtype=float
    )

    # 1. fintoolsom correlated ModelSet
    spec = (
        ModelSet()
        .add_curve(ICP, HullWhite1F(a=a_d, sigma=sig_d))
        .add_curve(Currency.USD, HullWhite1F(a=a_f, sigma=sig_f))
        .add_fx(USDCLP, GBM(sigma=sig_fx))
    )
    spec.set_correlation(corr)
    sim = MarketSimulator(spec).simulate(market, dates, n_paths, measure="Q", seed=seed)

    # 2. QuantLib StochasticProcessArray: [HullWhite(ICP), HullWhite(USD), GarmanKohlagen(USDCLP)]
    # Note: In QL StochasticProcessArray, GarmanKohlhagen uses deterministic forward carry,
    # whereas fintoolsom uses pathwise stochastic carry int(r_d - r_f)ds (exact under Q!).
    # Using fine substeps on QL gives a clean benchmark for FX forward martingale, FX vol, and correlations!
    ql_icp_h = qc.ft_curve_to_ql_discount_curve(icp_crv)
    ql_usd_h = qc.ft_curve_to_ql_discount_curve(usd_crv)
    ql_vol_h = ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(
            qc.to_ql_date(as_of), ql.NullCalendar(), sig_fx, ql.Actual365Fixed()
        )
    )
    p_icp = ql.HullWhiteProcess(ql_icp_h, a_d, sig_d)
    p_usd = ql.HullWhiteProcess(ql_usd_h, a_f, sig_f)
    p_fx = ql.GarmanKohlagenProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)), ql_usd_h, ql_icp_h, ql_vol_h
    )

    ql_corr = ql.Matrix(3, 3)
    for i in range(3):
        for j in range(3):
            ql_corr[i][j] = float(corr[i, j])
    arr_proc = ql.StochasticProcessArray([p_icp, p_usd, p_fx], ql_corr)

    substeps = 8
    fine_times = [0.0]
    keep_idx = [0]
    for t0, t1 in zip(grid_times[:-1], grid_times[1:]):
        for s in range(1, substeps + 1):
            fine_times.append(float(t0 + (t1 - t0) * s / substeps))
        keep_idx.append(len(fine_times) - 1)
    tgrid = ql.TimeGrid(fine_times)
    n_steps = len(fine_times) - 1
    rng = ql.GaussianRandomSequenceGenerator(
        ql.UniformRandomSequenceGenerator(3 * n_steps, ql.UniformRandomGenerator(seed))
    )
    gen = ql.GaussianMultiPathGenerator(arr_proc, tgrid, rng, False)

    dt = np.diff(fine_times)
    keep = np.array(keep_idx, dtype=int)
    ql_fx = np.empty((len(grid_times), n_paths), dtype=float)
    ql_df_d = np.empty((len(grid_times), n_paths), dtype=float)
    ql_r_d = np.empty((len(grid_times), n_paths), dtype=float)
    ql_r_f = np.empty((len(grid_times), n_paths), dtype=float)

    for p in range(n_paths):
        mp = gen.next().value()
        rd = np.array(mp[0], dtype=float)
        rf = np.array(mp[1], dtype=float)
        # Re-integrate FX with pathwise stochastic carry r_d - r_f (matching Q measure!)
        fx_ql_path = np.array(mp[2], dtype=float)
        integ_d = np.r_[0.0, np.cumsum(0.5 * (rd[:-1] + rd[1:]) * dt)]
        ql_r_d[:, p] = rd[keep]
        ql_r_f[:, p] = rf[keep]
        ql_df_d[:, p] = np.exp(-integ_d[keep])
        ql_fx[:, p] = fx_ql_path[keep]

    mart_rows = []
    for i, (d, t) in enumerate(zip(dates, grid_times[1:]), start=1):
        df_d_mkt = float(icp_crv.get_df(d))
        df_f_mkt = float(usd_crv.get_df(d))
        fwd_mkt = spot * df_f_mkt / df_d_mkt
        target_pv = spot * df_f_mkt

        ft_s = sim.cash_fx[USDCLP][d]
        ft_disc = sim.discounts[ICP][d]
        ft_pv = float((ft_disc * ft_s).mean())
        ft_se = float((ft_disc * ft_s).std(ddof=1) / np.sqrt(n_paths))
        ft_imp_fwd = ft_pv / float(ft_disc.mean())

        ql_s = ql_fx[i]
        ql_imp_fwd = float(ql_s.mean())

        mart_rows.append(
            {
                "T_years": t,
                "market_fwd": fwd_mkt,
                "ft_implied_fwd": ft_imp_fwd,
                "ft_fwd_err_pct": (ft_imp_fwd / fwd_mkt - 1.0) * 100.0,
                "ft_mart_z": (ft_pv - target_pv) / max(ft_se, 1e-12),
                "ql_gk_fwd": ql_imp_fwd,
                "ql_fwd_err_pct": (ql_imp_fwd / fwd_mkt - 1.0) * 100.0,
                "ft_fx_std": float(ft_s.std(ddof=1)),
                "ql_fx_std": float(ql_s.std(ddof=1)),
            }
        )

    # Realized cross-factor correlation at 1Y
    d_1y = dates[1]
    ft_mat = np.column_stack(
        [
            sim.states[d_1y][:, 0],
            sim.states[d_1y][:, 1],
            np.log(sim.cash_fx[USDCLP][d_1y] / spot),
        ]
    )
    ql_mat = np.column_stack([ql_r_d[2], ql_r_f[2], np.log(ql_fx[2] / spot)])
    ft_corr = np.corrcoef(ft_mat.T)
    ql_corr_est = np.corrcoef(ql_mat.T)
    corr_rows = []
    labels = ("ICP", "USD|ICP", "log(USDCLP)")
    for i in range(3):
        for j in range(i + 1, 3):
            corr_rows.append(
                {
                    "pair": f"{labels[i]} vs {labels[j]}",
                    "input_corr": float(corr[i, j]),
                    "ft_realized": float(ft_corr[i, j]),
                    "ql_realized": float(ql_corr_est[i, j]),
                }
            )

    return {
        "fx_martingale": pd.DataFrame(mart_rows),
        "correlations": pd.DataFrame(corr_rows),
    }


def compare_swap_exposure_and_xva(
    snap,
    *,
    a: float = 0.08,
    sigma: float = 0.011,
    n_paths: int = 2000,
    seed: int = 42,
    cpty_hazard: float = 0.020,
    own_hazard: float = 0.008,
    recovery: float = 0.40,
    fva_cases: dict | None = None,
    borrowing_spread: float = 0.012,
    lending_spread: float = 0.004,
) -> dict[str, object]:
    """Compare SOFR OIS exposures and credit adjustments, optionally funding by CSA.

    FVA uses a common grid with all margin events and marks at most ten days apart.
    Omitting fva_cases preserves the original quarterly exposure benchmark.
    """
    from fintoolsom.credit import SurvivalCurve
    from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
    from fintoolsom.derivatives import Calculator
    from fintoolsom.derivatives.swaps import Swap, fixed_leg, overnight_leg
    from fintoolsom.market import Currency, Market
    from fintoolsom.models import HullWhite1F
    from fintoolsom.portfolio import Portfolio, Position
    from fintoolsom.risk import ExposureCalculator, NettingSet, XVACalculator
    from fintoolsom.simulation import MarketSimulator, ModelSet
    from market_checks.build_quotes import SOFR

    as_of = snap.as_of
    sofr_crv = snap.market.get_index_curve(SOFR)
    qc.set_eval_date(as_of)
    ql_h = qc.ft_curve_to_ql_discount_curve(sofr_crv)
    ql_hw = ql.HullWhite(ql_h, a, sigma)

    # Clean single-currency USD market with SOFR as risk_free_index
    usd_mkt = Market(as_of, risk_free_index=SOFR, curves={SOFR: sofr_crv})

    # Build a 5Y par SOFR OIS Receive-Fixed swap on USD 10M starting at as_of
    notional = 10_000_000.0
    adj = ModifiedFollowingConvention("US")
    term_5y = Term(5, TermUnit.Y, adj)
    pay_leg = overnight_leg(
        notional=notional,
        start_date=as_of,
        term=term_5y,
        frequency="ANNUAL",
        adj_convention=adj,
        index=SOFR,
        spread=Rate(SOFR.rate_convention, 0.0),
    )
    # Solve exact par rate
    r0_leg = fixed_leg(
        notional=notional,
        start_date=as_of,
        term=term_5y,
        frequency="ANNUAL",
        adj_convention=adj,
        rate=Rate(SOFR.rate_convention, 0.0),
        currency=Currency.USD,
    )
    r1_leg = fixed_leg(
        notional=notional,
        start_date=as_of,
        term=term_5y,
        frequency="ANNUAL",
        adj_convention=adj,
        rate=Rate(SOFR.rate_convention, 0.01),
        currency=Currency.USD,
    )
    calc = Calculator()
    m0 = calc.get_swap_mtm(
        Swap(receive_leg=r0_leg, pay_leg=pay_leg, collateral_index=SOFR),
        usd_mkt,
        Currency.USD,
    )
    m1 = calc.get_swap_mtm(
        Swap(receive_leg=r1_leg, pay_leg=pay_leg, collateral_index=SOFR),
        usd_mkt,
        Currency.USD,
    )
    par_rate = -m0 / ((m1 - m0) / 0.01)

    rec_leg = fixed_leg(
        notional=notional,
        start_date=as_of,
        term=term_5y,
        frequency="ANNUAL",
        adj_convention=adj,
        rate=Rate(SOFR.rate_convention, par_rate),
        currency=Currency.USD,
    )
    ft_swap = Swap(receive_leg=rec_leg, pay_leg=pay_leg, collateral_index=SOFR)

    # Exposure grid: quarterly dates union exact swap coupon payment dates up to maturity
    mat = rec_leg.coupons[-1].end_date
    event_dates = {
        *(c.end_date for c in rec_leg.coupons),
        *(c.payment_date for c in rec_leg.coupons),
        *(c.end_date for c in pay_leg.coupons),
        *(c.payment_date for c in pay_leg.coupons),
    }
    q_dates = {as_of + relativedelta(months=3 * q) for q in range(1, 21)}
    pf = Portfolio([Position(ft_swap, trade_id="SOFR_5Y")])
    grid_dates = sorted(d for d in (event_dates | q_dates) if as_of < d <= mat)
    if fva_cases:
        from fintoolsom.simulation import SimulationGrid

        reports = set(grid_dates)
        reports.update(
            as_of + timedelta(days=i) for i in range(10, (mat - as_of).days, 10)
        )
        grid_dates = list(
            SimulationGrid.from_portfolio(
                pf,
                as_of,
                reports,
                agreements=[c for c in fva_cases.values() if c is not None],
            )
        )
    all_dates = [as_of, *grid_dates]
    grid_times = np.array([(d - as_of).days / 365.0 for d in all_dates], dtype=float)

    # 1. fintoolsom simulation + ScenarioValuation + Exposure + XVA
    spec = ModelSet().add_curve(SOFR, HullWhite1F(a=a, sigma=sigma))
    sim = MarketSimulator(spec).simulate(
        usd_mkt, grid_dates, n_paths, measure="Q", seed=seed
    )
    val = pf.valuate_scenarios(sim, currency=Currency.USD)

    cpty_surv = SurvivalCurve.from_flat_hazard(
        as_of, cpty_hazard, measure="Q", recovery_rate=recovery
    )
    own_surv = SurvivalCurve.from_flat_hazard(
        as_of, own_hazard, measure="Q", recovery_rate=recovery
    )
    ns = NettingSet(("SOFR_5Y",), close_out_netting=True)

    exp_ft = ExposureCalculator.calculate(val, (ns,), simulation=sim)
    xva_ft = XVACalculator.calculate(exp_ft, counterparty=cpty_surv, own=own_surv)

    # 2. QuantLib pathwise swap exposure on HullWhiteProcess paths
    ql_r, ql_df = _ql_hw_paths(
        ql_h, a, sigma, grid_times, n_paths, substeps_per_period=6, seed=seed
    )

    # Precompute coupon times & accruals for exact fast vectorized QL Hull-White bond pricing
    cpn_starts = np.array(
        [(c.start_date - as_of).days / 365.0 for c in rec_leg.coupons], dtype=float
    )
    cpn_ends = np.array(
        [(c.end_date - as_of).days / 365.0 for c in rec_leg.coupons], dtype=float
    )
    cpn_alphas = np.array(
        [
            SOFR.rate_convention.get_time_fraction(c.start_date, c.end_date)
            for c in rec_leg.coupons
        ],
        dtype=float,
    )

    # Value remaining swap at each grid date t_k on each QL path using ql_hw.discountBond(t_k, T_j, r_k)
    ql_mtm = np.zeros((len(all_dates), n_paths), dtype=float)
    for k, tk in enumerate(grid_times):
        # Coupons still unpaid: cpn_ends > tk
        rem = np.where(cpn_ends > tk + 1e-12)[0]
        if len(rem) == 0:
            continue
        r_vec = ql_r[k]
        # Compute P(tk, T_j | r_k) via QL HullWhite.discountBond for every remaining end date
        # Also handle the currently accruing floating coupon (cpn_starts[i] < tk < cpn_ends[i])
        # Accrual from cpn_starts[i] to tk is captured by realized stochastic DF ratio: ql_df[start] / ql_df[k]!
        # For clean comparison on annual payment dates and intermediate dates:
        #   PV(float leg remaining) = N * [DF_realized_ratio * 1.0 - P(tk, T_last)]  (telescoping OIS!)
        # Wait: if first remaining coupon started at t_s < tk, its accrued factor is D(0, t_s)/D(0, tk),
        # so its remaining value at tk is N * [ (D(0,t_s)/D(0,tk)) - P(tk, T_end_last) ]!
        p_ends = np.empty((len(rem), n_paths), dtype=float)
        for idx_r, ci in enumerate(rem):
            te = float(cpn_ends[ci])
            p_ends[idx_r] = [
                float(ql_hw.discountBond(float(tk), te, float(rv))) for rv in r_vec
            ]

        # Fixed leg PV (interest + final principal)
        fix_pv = notional * (
            par_rate * (cpn_alphas[rem, None] * p_ends).sum(axis=0) + p_ends[-1]
        )

        # Floating leg PV (telescoping OIS + realized accrual on in-progress coupon)
        first_ci = rem[0]
        ts_first = float(cpn_starts[first_ci])
        if ts_first >= tk - 1e-12:
            p_start = np.array(
                [
                    float(ql_hw.discountBond(float(tk), ts_first, float(rv)))
                    for rv in r_vec
                ]
            )
            flt_pv = notional * p_start
        else:
            # Find closest grid index for ts_first (annual coupons align with quarterly grid!)
            s_idx = int(np.argmin(np.abs(grid_times - ts_first)))
            accrued_ratio = ql_df[s_idx] / ql_df[k]  # exp(int_{t_s}^{t_k} r_u du)
            flt_pv = notional * accrued_ratio

        ql_mtm[k] = fix_pv - flt_pv

    ql_pos = np.maximum(ql_mtm, 0.0)
    ql_neg = np.minimum(ql_mtm, 0.0)
    ql_ee = ql_pos.mean(axis=1)
    ql_nee = ql_neg.mean(axis=1)
    ql_pfe95 = np.quantile(ql_pos, 0.95, axis=1)
    ql_dee = (ql_pos * ql_df).mean(axis=1)
    ql_dnee = (ql_neg * ql_df).mean(axis=1)

    # Unilateral & bilateral CVA / DVA trapezoidal integration (matching XVACalculator)
    s_c = np.exp(-cpty_hazard * grid_times)
    s_o = np.exp(-own_hazard * grid_times)
    lgd = 1.0 - recovery
    d_pd_c = s_c[:-1] - s_c[1:]
    d_pd_o = s_o[:-1] - s_o[1:]
    mid_dee = 0.5 * (ql_dee[:-1] + ql_dee[1:])
    mid_dnee = 0.5 * (ql_dnee[:-1] + ql_dnee[1:])
    mid_so = 0.5 * (s_o[:-1] + s_o[1:])
    mid_sc = 0.5 * (s_c[:-1] + s_c[1:])

    ql_ucva = float(lgd * np.sum(mid_dee * d_pd_c))
    ql_udva = float(-lgd * np.sum(mid_dnee * d_pd_o))
    ql_bcva_c = float(lgd * np.sum(mid_dee * mid_so * d_pd_c))
    ql_bcva_d = float(-lgd * np.sum(mid_dnee * mid_sc * d_pd_o))

    profile_df = pd.DataFrame(
        {
            "date": all_dates,
            "t_years": grid_times,
            "ft_ee": exp_ft.ee,
            "ql_ee": ql_ee,
            "ft_pfe95": exp_ft.pfe(0.95),
            "ql_pfe95": ql_pfe95,
            "ft_nee": exp_ft.nee,
            "ql_nee": ql_nee,
        }
    )

    xva_df = pd.DataFrame(
        [
            {
                "metric": "Peak EE (USD)",
                "fintoolsom": float(exp_ft.ee.max()),
                "quantlib": float(ql_ee.max()),
            },
            {
                "metric": "Peak PFE 95% (USD)",
                "fintoolsom": float(exp_ft.pfe(0.95).max()),
                "quantlib": float(ql_pfe95.max()),
            },
            {
                "metric": "EPE (USD)",
                "fintoolsom": float(exp_ft.epe[-1]),
                "quantlib": float(np.trapezoid(ql_ee, grid_times) / grid_times[-1]),
            },
            {
                "metric": "Unilateral CVA (USD)",
                "fintoolsom": float(xva_ft.unilateral_cva),
                "quantlib": ql_ucva,
            },
            {
                "metric": "Unilateral DVA (USD)",
                "fintoolsom": float(xva_ft.unilateral_dva),
                "quantlib": ql_udva,
            },
            {
                "metric": "Bilateral CVA (USD)",
                "fintoolsom": float(xva_ft.cva),
                "quantlib": ql_bcva_c,
            },
            {
                "metric": "Bilateral DVA (USD)",
                "fintoolsom": float(xva_ft.dva),
                "quantlib": ql_bcva_d,
            },
        ]
    )
    xva_df["diff_usd"] = xva_df["fintoolsom"] - xva_df["quantlib"]
    xva_df["rel_diff_pct"] = (xva_df["diff_usd"] / xva_df["quantlib"].abs()) * 100.0

    result = {"profile": profile_df, "xva": xva_df, "par_rate_pct": par_rate * 100.0}
    if fva_cases:
        from funding_helpers import compare_fva

        result["fva"] = compare_fva(
            val,
            sim,
            fva_cases,
            ql_mtm,
            ql_df,
            ql_hw,
            ql_r,
            cpty_surv,
            own_surv,
            borrowing_spread,
            lending_spread,
        )
    return result


def collateral_swap_pair(snap, *, notional=5_000_000_000.0, fixed_rate=0.058):
    """Receive fixed on a 5Y ICP OIS with USD collateral, identical schedules."""
    from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
    from fintoolsom.derivatives.swaps import Swap, fixed_leg, overnight_leg
    from fintoolsom.market import Currency
    from market_snapshot import ICP, SOFR

    qc.set_eval_date(snap.as_of)
    adj = ModifiedFollowingConvention(ICP.calendar)
    start = ICP.calendar.add_business_days(snap.as_of, 2)
    common = dict(
        notional=notional,
        start_date=start,
        term=Term(5, TermUnit.Y, adj),
        frequency="SEMIANNUAL",
        adj_convention=adj,
    )
    fixed = fixed_leg(
        **common, rate=Rate(ICP.rate_convention, fixed_rate), currency=Currency.CLP
    )
    floating = overnight_leg(**common, index=ICP, spread=Rate(ICP.rate_convention, 0.0))
    swap = Swap(receive_leg=fixed, pay_leg=floating, collateral_index=SOFR)
    calendar = qc.to_ql_calendar("CL")
    dates = [start, *fixed.end_dates]
    handle = qc.ft_curve_to_ql_discount_curve(
        snap.market.get_index_curve(ICP), dates=dates
    )
    index = ql.OvernightIndex(
        "ICP", 0, ql.CLPCurrency(), calendar, ql.Actual360(), handle
    )
    schedule = ql.Schedule(
        [qc.to_ql_date(d) for d in dates], calendar, ql.ModifiedFollowing
    )
    benchmark = ql.OvernightIndexedSwap(
        ql.Swap.Receiver,
        notional,
        schedule,
        fixed_rate,
        ql.Actual360(),
        index,
        0.0,
        0,
        ql.ModifiedFollowing,
        calendar,
        True,
    )
    return swap, benchmark


def ql_cash_collateral_pv(snap, benchmark, dates, assets):
    """Construct the deterministic best interval DFs from the three input curves.

    QuantLib discounts the OIS. No fintoolsom CTD or pricing result is used.
    """
    from market_snapshot import ICP

    grid = [snap.as_of, *dates]
    dt = np.diff([d.toordinal() for d in grid]) / 365
    domestic = snap.market.get_index_curve(ICP).get_dfs(grid)
    factors = []
    for asset in assets:
        remuneration = snap.market.get_index_curve(asset.remuneration_index).get_dfs(
            grid
        )
        funding = snap.market.get_discount_curve(asset.currency).get_dfs(grid)
        earned = (
            remuneration[1:]
            / remuneration[:-1]
            * np.exp(-dt * asset.remuneration_spread)
        )
        if asset.remuneration_floor is not None:
            earned = np.minimum(earned, np.exp(-dt * asset.remuneration_floor))
        factors.append(earned * funding[:-1] / funding[1:])
    dfs = domestic * np.r_[1.0, np.cumprod(np.min(factors, axis=0))]
    curve = ql.DiscountCurve(
        [qc.to_ql_date(d) for d in grid], dfs.tolist(), ql.Actual365Fixed()
    )
    benchmark.setPricingEngine(
        ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(curve))
    )
    return benchmark.NPV()
