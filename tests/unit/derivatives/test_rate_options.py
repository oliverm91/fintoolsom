"""Unit tests for trade-level Caplet, Floorlet, Cap, Floor, Collar, and Swaption."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.derivatives import (
    Calculator,
    Caplet,
    Floorlet,
    Swaption,
    SwaptionSettlement,
    cap,
    collar,
    floor,
)
from fintoolsom.market import (
    CapFloorVolSurface,
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    OvernightRateHistory,
    OvernightRateIndex,
    PaymentFrequency,
    SwaptionVolCube,
    SwaptionVolQuote,
)
from fintoolsom.models import SABRModel
from fintoolsom.rates import DAY_BASE, InterpolationMethod, PillarCurve, Rate


def _flat_curve(
    t0: date, rate: float, horizon: date = date(2040, 12, 24)
) -> PillarCurve:
    mid = t0 + timedelta(days=365)
    d1 = (mid - t0).days
    d2 = (horizon - t0).days
    return PillarCurve.from_dfs(
        t0,
        [mid, horizon],
        [float(np.exp(-rate * d1 / DAY_BASE)), float(np.exp(-rate * d2 / DAY_BASE))],
        InterpolationMethod.PiecewiseConstant,
    )


def _build_multicurve_market() -> tuple[Market, OvernightRateIndex, OvernightRateIndex]:
    t0 = date(2026, 12, 24)
    sofr = OvernightRateIndex(name="SOFR", currency=Currency.USD)
    icp = OvernightRateIndex(name="ICP", currency=Currency.CLP)
    sofr_curve = _flat_curve(t0, 0.042)
    usd_csa_curve = _flat_curve(t0, 0.045)
    icp_curve = _flat_curve(t0, 0.055)

    sofr_hist = OvernightRateHistory(sofr)
    for k in range(45):
        d = t0 - timedelta(days=k)
        sofr_hist.add_rate(d, Rate(sofr.rate_convention.copy(), 0.043))

    mkt = Market(
        t0,
        risk_free_index=icp,
        curves={
            icp: icp_curve,
            sofr: sofr_curve,
            Currency.USD: usd_csa_curve,
        },
        indexes_history={"SOFR": sofr_hist},
    )
    mkt.add_fx_rate(t0, FX_Rate(CurrencyPair(Currency.USD, Currency.CLP), 950.0))

    # Attach cap/floor surface and swaption cube for SOFR.
    sabr = SABRModel(alpha=0.0085, beta=0.0, rho=-0.2, nu=0.3)
    cap_surf = CapFloorVolSurface.from_sabr_slices(
        t0, sofr, {0.5: (0.042, sabr), 2.0: (0.042, sabr), 5.0: (0.042, sabr)}
    )
    mkt.set_cap_floor_vol_surface(sofr, cap_surf)

    quotes = []
    for exp in (1.0, 2.0, 5.0):
        for ten in (1.0, 3.0, 5.0):
            for sp, vb in ((-0.005, 88.0), (0.0, 85.0), (0.005, 87.0)):
                quotes.append(
                    SwaptionVolQuote.from_bps(
                        t0, sofr, exp, ten, vb, strike_spread=sp, collateral_index=sofr
                    )
                )
    mkt.set_swaption_vol_cube(sofr, SwaptionVolCube.from_quotes(quotes, mkt))
    return mkt, sofr, icp


def test_caplet_lifecycle_and_greeks():
    mkt, sofr, _ = _build_multicurve_market()
    t0 = mkt.t

    # 1. Paid caplet -> 0.0
    paid = Caplet(
        1_000_000.0,
        0.04,
        t0 - timedelta(days=90),
        t0 - timedelta(days=90),
        t0 - timedelta(days=1),
        t0 - timedelta(days=1),
        sofr,
    )
    assert Calculator.valuate(paid, mkt, Currency.USD) == 0.0

    # 2. Ended / fixed but unpaid caplet -> discounted intrinsic
    ended = Caplet(
        1_000_000.0,
        0.035,
        t0 - timedelta(days=30),
        t0 - timedelta(days=30),
        t0,
        t0 + timedelta(days=2),
        sofr,
    )
    g_ended = Calculator.get_caplet_greeks(ended, mkt, Currency.USD)
    assert g_ended.mtm > 0.0
    assert g_ended.vega == 0.0
    assert g_ended.gamma == 0.0

    # 3. Running in-arrears overnight caplet (start < t0 < end) has positive time value
    running = Caplet(
        1_000_000.0,
        0.042,
        t0 - timedelta(days=15),
        t0 - timedelta(days=15),
        t0 + timedelta(days=75),
        t0 + timedelta(days=75),
        sofr,
    )
    g_run = Calculator.get_caplet_greeks(running, mkt, Currency.USD, vol=0.0085)
    assert g_run.mtm > 0.0
    assert g_run.vega > 0.0

    # 4. Future caplet: check multi-curve valuation, FX reporting conversion, and vega FD
    fut = Caplet(
        1_000_000.0,
        0.042,
        t0 + timedelta(days=365),
        t0 + timedelta(days=365),
        t0 + timedelta(days=455),
        t0 + timedelta(days=455),
        sofr,
        collateral_index=None,  # discounts on USD CSA curve (4.5%) vs SOFR proj (4.2%)
    )
    g_fut = Calculator.get_caplet_greeks(fut, mkt, Currency.USD, vol=0.0085)
    up = Calculator.get_caplet_mtm(fut, mkt, Currency.USD, vol=0.0086)
    dn = Calculator.get_caplet_mtm(fut, mkt, Currency.USD, vol=0.0084)
    assert np.isclose(g_fut.vega, (up - dn) / 2.0, rtol=1e-4)

    mtm_usd = Calculator.valuate(fut, mkt, Currency.USD)
    mtm_clp = Calculator.valuate(fut, mkt, Currency.CLP)
    fx = mkt.get_cash_fx_rate(CurrencyPair(Currency.USD, Currency.CLP)).value
    assert np.isclose(mtm_clp, mtm_usd * fx, rtol=1e-10)

    # Floorlet parity
    fl = Floorlet(
        1_000_000.0,
        0.042,
        fut.fixing_date,
        fut.start_date,
        fut.end_date,
        fut.payment_date,
        sofr,
        collateral_index=None,
    )
    g_fl = Calculator.get_caplet_greeks(fl, mkt, Currency.USD, vol=0.0085)
    df = mkt.get_df(Currency.USD, fut.payment_date, collateral=None)
    assert np.isclose(
        g_fut.mtm - g_fl.mtm,
        1_000_000.0 * fut.accrual * df * (g_fut.forward - 0.042),
        atol=1e-6,
    )


def test_cap_floor_collar_and_swaption_calculator_dispatch():
    mkt, sofr, _ = _build_multicurve_market()
    t0 = mkt.t
    adj = ModifiedFollowingConvention(sofr.calendar)
    term_3y = Term(3, TermUnit.Y, adj)

    c = cap(
        10_000_000.0,
        0.045,
        t0,
        term_3y,
        PaymentFrequency.QUARTERLY,
        adj,
        sofr,
        collateral_index=sofr,
        skip_first_period=True,
    )
    f = floor(
        10_000_000.0,
        0.035,
        t0,
        term_3y,
        PaymentFrequency.QUARTERLY,
        adj,
        sofr,
        collateral_index=sofr,
        skip_first_period=True,
    )
    col = collar(
        10_000_000.0,
        0.045,
        0.035,
        t0,
        term_3y,
        PaymentFrequency.QUARTERLY,
        adj,
        sofr,
        collateral_index=sofr,
        skip_first_period=True,
    )

    c_mtm = Calculator.valuate(c, mkt, Currency.USD)
    f_mtm = Calculator.valuate(f, mkt, Currency.USD)
    col_mtm = Calculator.valuate(col, mkt, Currency.USD)
    assert c_mtm > 0.0
    assert f_mtm > 0.0
    assert np.isclose(col_mtm, c_mtm - f_mtm, atol=1e-6)

    sw_phys = Swaption.from_terms(
        notional=10_000_000.0,
        strike=0.042,
        expiry_date=t0 + timedelta(days=365),
        swap_term=Term(3, TermUnit.Y, adj),
        index=sofr,
        frequency=PaymentFrequency.SEMIANNUAL,
        adj_convention=adj,
        payer=True,
        collateral_index=sofr,
    )
    sw_cash = Swaption.from_terms(
        notional=10_000_000.0,
        strike=0.042,
        expiry_date=t0 + timedelta(days=365),
        swap_term=Term(3, TermUnit.Y, adj),
        index=sofr,
        frequency=PaymentFrequency.SEMIANNUAL,
        adj_convention=adj,
        payer=True,
        collateral_index=sofr,
        settlement_type=SwaptionSettlement.CASH_PAR_YIELD,
    )
    g_sw = Calculator.get_swaption_greeks(sw_phys, mkt, Currency.USD)
    assert g_sw.mtm > 0.0
    assert g_sw.vega > 0.0
    assert Calculator.valuate(sw_cash, mkt, Currency.USD) > 0.0

    # valuate_many dispatches all rate option types cleanly
    vals = Calculator.valuate_many([c, f, col, sw_phys], mkt, Currency.USD)
    assert np.allclose(vals, [c_mtm, f_mtm, col_mtm, g_sw.mtm], rtol=1e-12)
