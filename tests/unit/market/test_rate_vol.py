"""Unit tests for rate vol quotes, caplet stripping, surfaces/cubes, and Market.age."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.derivatives import Calculator, cap
from fintoolsom.market import (
    CapFloorVolQuote,
    Currency,
    Market,
    MarketHistory,
    OvernightRateIndex,
    PaymentFrequency,
    SwaptionVolCube,
    SwaptionVolQuote,
    strip_caplet_vols,
)
from fintoolsom.models import RateVolType
from fintoolsom.rates import DAY_BASE, InterpolationMethod, PillarCurve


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


def _sample_market() -> tuple[Market, OvernightRateIndex]:
    t0 = date(2026, 12, 24)
    sofr = OvernightRateIndex(name="SOFR", currency=Currency.USD)
    mkt = Market(
        t0,
        risk_free_index=sofr,
        curves={sofr: _flat_curve(t0, 0.042)},
    )
    return mkt, sofr


def test_strip_caplet_vols_reprices_flat_caps_and_ages():
    mkt, sofr = _sample_market()
    t0 = mkt.t
    adj = ModifiedFollowingConvention(sofr.calendar)

    # Multi-maturity, multi-strike flat normal cap quotes (in bps).
    term_vols = {
        1: (-0.005, 86.0, 0.0, 82.0, 0.005, 84.0),
        2: (-0.005, 92.0, 0.0, 88.0, 0.005, 90.0),
        3: (-0.005, 95.0, 0.0, 91.0, 0.005, 93.0),
    }
    quotes = []
    for yr, (s1, v1, s2, v2, s3, v3) in term_vols.items():
        for sp, vb in ((s1, v1), (s2, v2), (s3, v3)):
            quotes.append(
                CapFloorVolQuote.from_bps(
                    t0,
                    sofr,
                    Term(yr, TermUnit.Y, adj),
                    vb,
                    strike_spread=sp,
                    frequency=PaymentFrequency.QUARTERLY,
                    collateral_index=sofr,
                )
            )

    surf = strip_caplet_vols(quotes, mkt, beta=0.0, fit_sabr=True, anchor_atm=True)
    mkt.set_cap_floor_vol_surface(sofr, surf)

    # Every ATM flat cap quote should be repriced accurately using stripped caplet vols.
    for yr, (_, _, _, atm_bps, _, _) in term_vols.items():
        c = cap(
            1.0,
            0.042,
            t0,
            Term(yr, TermUnit.Y, adj),
            PaymentFrequency.QUARTERLY,
            adj,
            sofr,
            collateral_index=sofr,
            skip_first_period=True,
        )
        # Reprice ATM cap with flat vol vs stripped surface.
        # Compute exact par strike of cap to match the ATM quote:
        from fintoolsom.market.caplet_stripper import _atm_cap_strike

        k_atm = _atm_cap_strike(c.caplets, mkt)
        c_atm = cap(
            1.0,
            k_atm,
            t0,
            Term(yr, TermUnit.Y, adj),
            PaymentFrequency.QUARTERLY,
            adj,
            sofr,
            collateral_index=sofr,
            skip_first_period=True,
        )
        pv_flat = Calculator.get_cap_floor_mtm(
            c_atm, mkt, Currency.USD, vol=atm_bps * 1e-4, vol_type=RateVolType.NORMAL
        )
        pv_surf = Calculator.get_cap_floor_mtm(c_atm, mkt, Currency.USD)
        assert np.isclose(pv_surf, pv_flat, rtol=1e-3)

    # Market.age rolls the cap/floor surface forward cleanly via forward variance.
    aged = mkt.age(date(2027, 6, 24))
    aged_surf = aged.get_cap_floor_vol_surface(sofr)
    assert aged_surf.as_of == date(2027, 6, 24)
    v_aged = aged_surf.get_caplet_vol(1.5, 0.042, forward=0.042)
    assert 0.005 < v_aged < 0.02


def test_swaption_vol_cube_interpolation_history_and_aging():
    mkt, sofr = _sample_market()
    t0 = mkt.t
    quotes = []
    for exp, base_bps in ((1.0, 95.0), (2.0, 90.0), (5.0, 82.0)):
        for ten, ten_adj in ((1.0, 4.0), (3.0, 0.0), (5.0, -3.0)):
            atm = base_bps + ten_adj
            for sp, skew in (
                (-0.01, 5.0),
                (-0.005, 2.0),
                (0.0, 0.0),
                (0.005, 1.5),
                (0.01, 4.0),
            ):
                quotes.append(
                    SwaptionVolQuote.from_bps(
                        t0,
                        sofr,
                        exp,
                        ten,
                        atm + skew,
                        strike_spread=sp,
                        collateral_index=sofr,
                    )
                )

    cube = SwaptionVolCube.from_quotes(quotes, mkt, beta=0.0, anchor_atm=True)
    mkt.set_swaption_vol_cube(sofr, cube)

    # Exact ATM recovery on pillars
    v_2x3 = cube.get_vol(2.0, 3.0)
    assert np.isclose(v_2x3, 0.0090, atol=1e-6)

    # Smile interpolation off-grid
    v_mid = cube.get_vol(1.5, 2.0, strike=0.045, forward=0.042)
    assert 0.0080 < v_mid < 0.0110

    # MarketHistory preserves cap/floor surfaces & swaption cubes
    hist = MarketHistory({t0: mkt})
    restored = hist.get_market(t0)
    assert np.isclose(restored.get_swaption_vol_cube(sofr).get_vol(2.0, 3.0), v_2x3)

    # Market.age rolls SwaptionVolCube forward by forward variance
    aged = mkt.age(date(2027, 6, 24))
    aged_cube = aged.get_swaption_vol_cube(sofr)
    assert aged_cube.as_of == date(2027, 6, 24)
    assert aged_cube.expiries[0] < cube.expiries[0]
    assert aged_cube.get_vol(1.5, 3.0) > 0.005
