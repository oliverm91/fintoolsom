"""Tests for piecewise-constant sigma(t), bootstrap, regularized calibration, and MC repricing."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from fintoolsom.calibration import (
    CapFloor,
    FXOption,
    HybridCalibrator,
    MarketCalibrator,
    Swaption,
)
from fintoolsom.market import (
    CapFloorVolSurface,
    Currency,
    CurrencyPair,
    CurveHistory,
    FX_Rate,
    Market,
    OvernightRateIndex,
    SwaptionVolCube,
    SwaptionVolQuote,
)
from fintoolsom.models import (
    G2PlusPlus,
    GBM,
    HullWhite1F,
    PiecewiseVol,
    SABRModel,
    Vasicek,
)
from fintoolsom.models.processes import (
    B,
    factor_covariance_interval,
    integral_variance_interval,
    joint_covariance_interval,
)
from fintoolsom.rates import DAY_BASE, InterpolationMethod, PillarCurve
from fintoolsom.simulation import MarketSimulator, ModelSet


def _flat_curve(
    t0: date, rate: float, horizon: date = date(2042, 12, 24)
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


def _make_rates_market() -> tuple[Market, OvernightRateIndex, OvernightRateIndex]:
    t0 = date(2026, 12, 24)
    icp = OvernightRateIndex(name="ICP", currency=Currency.CLP)
    sofr = OvernightRateIndex(name="SOFR", currency=Currency.USD)
    mkt = Market(
        t0,
        risk_free_index=icp,
        curves={
            icp: _flat_curve(t0, 0.055),
            sofr: _flat_curve(t0, 0.042),
            Currency.USD: _flat_curve(t0, 0.044),
        },
    )
    mkt.add_fx_rate(t0, FX_Rate(CurrencyPair(Currency.USD, Currency.CLP), 950.0))
    return mkt, icp, sofr


def test_piecewise_interval_covariances_match_quadrature():
    speeds = np.array([0.15, 0.75])
    sig = PiecewiseVol((1.0, 2.5, 4.0), (0.008, 0.013, 0.009))
    eta = PiecewiseVol((1.5, 3.0), (0.011, 0.007, 0.012))
    rho = -0.6
    corr = np.array([[1.0, rho], [rho, 1.0]])

    t0, t1 = 0.4, 3.3
    jc = joint_covariance_interval(speeds, (sig, eta), corr, t0, t1)
    fc = factor_covariance_interval(speeds, (sig, eta), corr, t0, t1)
    iv = integral_variance_interval(speeds, (sig, eta), corr, t0, t1)

    # Fine midpoint quadrature on [t0, t1]
    n_grid = 20_000
    u = np.linspace(t0, t1, n_grid + 1)
    mid = 0.5 * (u[:-1] + u[1:])
    du = (t1 - t0) / n_grid
    s1 = np.array([sig.at(m) for m in mid])
    s2 = np.array([eta.at(m) for m in mid])
    e1, e2 = np.exp(-speeds[0] * (t1 - mid)), np.exp(-speeds[1] * (t1 - mid))
    b1, b2 = B(speeds[0], t1 - mid), B(speeds[1], t1 - mid)

    q_xx = np.array(
        [
            [np.sum((s1 * e1) ** 2) * du, rho * np.sum(s1 * s2 * e1 * e2) * du],
            [rho * np.sum(s1 * s2 * e1 * e2) * du, np.sum((s2 * e2) ** 2) * du],
        ]
    )
    q_xi = np.array(
        [
            [np.sum(s1**2 * e1 * b1) * du, rho * np.sum(s1 * s2 * e1 * b2) * du],
            [rho * np.sum(s1 * s2 * e2 * b1) * du, np.sum(s2**2 * e2 * b2) * du],
        ]
    )
    q_ii = np.array(
        [
            [np.sum((s1 * b1) ** 2) * du, rho * np.sum(s1 * s2 * b1 * b2) * du],
            [rho * np.sum(s1 * s2 * b1 * b2) * du, np.sum((s2 * b2) ** 2) * du],
        ]
    )
    expected = np.block([[q_xx, q_xi], [q_xi.T, q_ii]])

    assert np.allclose(fc, q_xx, rtol=1e-4, atol=1e-10)
    assert np.allclose(jc, expected, rtol=1e-4, atol=1e-10)
    assert np.isclose(iv, q_ii.sum(), rtol=1e-4)


def test_bootstrap_piecewise_sigma_and_mc_repricing():
    mkt, icp, sofr = _make_rates_market()
    t0 = mkt.t
    curve = mkt.get_index_curve(sofr)

    # Co-terminal 5Y swaptions: 1x4, 2x3, 3x2, 4x1 with distinct normal vols
    quotes = []
    specs = [(1.0, 4.0, 95.0), (2.0, 3.0, 105.0), (3.0, 2.0, 88.0), (4.0, 1.0, 82.0)]
    for exp, ten, bps in specs:
        quotes.append(
            SwaptionVolQuote.from_bps(t0, sofr, exp, ten, bps, collateral_index=sofr)
        )
    mkt.set_swaption_vol_cube(sofr, SwaptionVolCube.from_quotes(quotes, mkt))

    targets = [
        Swaption.from_market(mkt, sofr, exp, ten, collateral_index=sofr)
        for exp, ten, _ in specs
    ]

    cal = MarketCalibrator()
    res = cal.bootstrap_piecewise_sigma(
        HullWhite1F(a=0.10, sigma=0.009), curve, targets
    )
    assert isinstance(res.model.sigma, PiecewiseVol)
    assert np.max(np.abs(res.diagnostics["normal_vol_errors_bps"])) < 1e-4
    assert np.max(np.abs(res.diagnostics["pv_errors"])) < 1e-10

    # Verify MarketSimulator Monte Carlo reprices both the curve and the swaption!
    ms = ModelSet()
    ms.add_curve(sofr, res.model)
    sim_dates = [
        t0 + timedelta(days=365),
        t0 + timedelta(days=730),
        t0 + timedelta(days=1095),
    ]
    sim = MarketSimulator(ms).simulate(mkt, sim_dates, n_paths=12_000, seed=42)

    # Check 2Y martingale discount factor and 2x3 swaption PV under MC vs analytical
    d2 = sim_dates[1]
    t2 = (d2 - t0).days / DAY_BASE
    df_mc = float(np.mean(sim.discounts[sofr][d2]))
    assert np.isclose(df_mc, curve.get_df(d2), rtol=2e-3)

    sw2 = targets[1]
    ends = np.array(sw2.times[1:], float)
    states = sim.states[d2]
    bonds = res.model.bond_price(
        t2, ends[:, None], states[None, :, :]
    ).T  # (n_paths, n_ends)
    acc = np.array(sw2.accruals, float)
    cash = sw2.strike * acc
    cash[-1] += 1.0
    payoff = np.maximum(1.0 - bonds @ cash, 0.0)
    mc_pv = float(np.mean(sim.discounts[sofr][d2] * payoff))
    se = float(np.std(sim.discounts[sofr][d2] * payoff, ddof=1) / np.sqrt(len(payoff)))
    assert abs(mc_pv - sw2.price) < 3.5 * se


def test_piecewise_global_smoothness_and_custom_bounds():
    mkt, _, sofr = _make_rates_market()
    t0 = mkt.t
    curve = mkt.get_index_curve(sofr)

    # Synthetic swaption grid generated from a known piecewise HW1F model
    true_hw = HullWhite1F(
        a=0.12,
        sigma=PiecewiseVol((1.0, 2.0, 4.0), (0.0085, 0.0110, 0.0095)),
        curve=curve,
    )
    grid_targets = []
    for exp in (1.0, 2.0, 3.0):
        for ten in (1.0, 2.0, 4.0):
            times = tuple(exp + 0.5 * k for k in range(int(2 * ten) + 1))
            base = Swaption(times=times, strike=0.042, price=0.0)
            pv = base.value(true_hw)
            grid_targets.append(
                Swaption(times=times, strike=0.042, price=pv, weight=100.0)
            )

    cal = MarketCalibrator()
    res = cal.calibrate_piecewise(
        HullWhite1F(a=0.08, sigma=0.010),
        curve,
        grid_targets,
        knots=(1.0, 2.0, 4.0),
        smoothness_weight=0.0,
        bounds={"a": (0.03, 1.0)},
    )
    assert np.isclose(res.model.a, 0.12, atol=1e-3)
    assert np.allclose(res.model.sigma.values, (0.0085, 0.0110, 0.0095), atol=5e-4)

    # With smoothness_weight > 0, jumps between adjacent buckets shrink
    res_smooth = cal.calibrate_piecewise(
        HullWhite1F(a=0.08, sigma=0.010),
        curve,
        grid_targets,
        knots=(1.0, 2.0, 4.0),
        smoothness_weight=10.0,
    )
    tv_unreg = float(np.sum(np.abs(np.diff(res.model.sigma.values))))
    tv_reg = float(np.sum(np.abs(np.diff(res_smooth.model.sigma.values))))
    assert tv_reg < tv_unreg

    # Multi-curve Swaption.from_market and CapFloor.from_market work with CSA != projection
    mkt.set_cap_floor_vol_surface(
        sofr,
        CapFloorVolSurface.from_sabr_slices(
            t0, sofr, {1.0: (0.042, SABRModel(0.009, 0.0, 0.0, 0.0))}
        ),
    )
    cf_mc = CapFloor.from_market(mkt, sofr, 2.0, collateral_index=None)
    assert cf_mc.discount_ratios is not None
    assert cf_mc.vega > 0.0
    assert cf_mc.value(true_hw) > 0.0


def test_rate_adjusted_fx_calibration_and_mc_repricing():
    mkt, icp, sofr = _make_rates_market()
    t0 = mkt.t
    dom = HullWhite1F(
        a=0.15, sigma=PiecewiseVol((1.0, 3.0), (0.012, 0.015)), curve=mkt.curves[icp]
    )
    fgn = HullWhite1F(a=0.10, sigma=0.009, curve=mkt.curves[Currency.USD])
    # Correlation order: [dom_0, fgn_0, fx]
    corr = np.array(
        [
            [1.0, 0.35, -0.25],
            [0.35, 1.0, 0.15],
            [-0.25, 0.15, 1.0],
        ]
    )
    pair = CurrencyPair(Currency.USD, Currency.CLP)

    # Target FX implied vols: 1Y = 12%, 2Y = 13.5%
    targets = []
    for yr, iv in ((1.0, 0.12), (2.0, 0.135)):
        exp_d = t0 + timedelta(days=int(round(yr * DAY_BASE)))
        fwd = mkt.get_future_fx_rate(exp_d, pair).value
        df = mkt.get_df(Currency.CLP, exp_d)
        from fintoolsom.models.short_rate import black_price

        pv = float(df * black_price(fwd, fwd, iv * np.sqrt(yr), True))
        targets.append(FXOption(yr, fwd, fwd, df, pv, is_call=True, implied_vol=iv))

    cal = MarketCalibrator()
    fx_res = cal.calibrate_fx_with_rates(
        GBM(mu=0.0, sigma=0.12), targets, dom, fgn, corr, piecewise=True
    )
    assert isinstance(fx_res.model.sigma, PiecewiseVol)
    assert np.max(np.abs(fx_res.diagnostics["black_vol_errors"])) < 1e-7

    # Simulate joint dom + fgn + FX in MarketSimulator under Q and reprice the 2Y FX call!
    ms = ModelSet()
    ms.add_curve(icp, dom)
    ms.add_curve(Currency.USD, fgn)
    ms.add_fx(pair, fx_res.model)
    ms.set_correlation(corr)

    d1 = t0 + timedelta(days=365)
    d2 = t0 + timedelta(days=730)
    sim = MarketSimulator(ms).simulate(mkt, [d1, d2], n_paths=15_000, seed=7)

    # Check both 1Y and 2Y ATM FX call repricing under MC!
    for d, opt in zip((d1, d2), targets):
        spot_t = sim.cash_fx[pair][d]
        payoff = sim.discounts[icp][d] * np.maximum(spot_t - opt.strike, 0.0)
        mc_pv = float(np.mean(payoff))
        se = float(np.std(payoff, ddof=1) / np.sqrt(len(payoff)))
        assert abs(mc_pv - opt.price) < 3.5 * se


def test_hybrid_calibrator_propagates_tenors_and_bounds():
    t0 = date(2026, 12, 24)
    curves = {
        t0 - timedelta(days=k): _flat_curve(
            t0 - timedelta(days=k), 0.04 + 0.0001 * (k % 5)
        )
        for k in range(20)
    }
    ch = CurveHistory(curves)
    res = HybridCalibrator().calibrate(
        Vasicek(a=0.2, theta=0.04, sigma=0.01, r0=0.04),
        ch,
        curve=curves[t0],
        tenors=(1.0, 2.0, 5.0),
        bounds={"theta": (0.01, 0.10)},
        curve_residual="zero",
    )
    assert 0.01 <= res.model.theta <= 0.10
    assert res.converged


def test_g2_piecewise_calibration_and_mc_swaption_repricing():
    mkt, icp, _ = _make_rates_market()
    t0 = mkt.t
    curve = mkt.get_index_curve(icp)
    quotes = [
        SwaptionVolQuote.from_bps(t0, icp, exp, ten, bps, collateral_index=icp)
        for exp, ten, bps in (
            (1.0, 2.0, 115.0),
            (1.0, 4.0, 108.0),
            (2.0, 2.0, 106.0),
            (2.0, 4.0, 100.0),
            (3.0, 2.0, 98.0),
            (3.0, 3.0, 95.0),
        )
    ]
    mkt.set_swaption_vol_cube(icp, SwaptionVolCube.from_quotes(quotes, mkt))
    targets = [
        Swaption.from_market(mkt, icp, exp, ten, collateral_index=icp)
        for exp, ten, _ in (
            (1.0, 2.0, 115.0),
            (1.0, 4.0, 108.0),
            (2.0, 2.0, 106.0),
            (2.0, 4.0, 100.0),
            (3.0, 2.0, 98.0),
            (3.0, 3.0, 95.0),
        )
    ]

    cal = MarketCalibrator()
    # Fit G2++ with piecewise sigma(t) and eta(t), smoothness regularization
    res = cal.calibrate_piecewise(
        G2PlusPlus(a=0.15, b=0.80, sigma=0.012, eta=0.015, rho=-0.65),
        curve,
        targets,
        knots=(1.0, 2.0, 3.0),
        fixed={"a": 0.15, "b": 0.80, "rho": -0.65},
        smoothness_weight=0.05,
    )
    assert isinstance(res.model.sigma, PiecewiseVol)
    assert isinstance(res.model.eta, PiecewiseVol)
    assert res.diagnostics["normal_vol_rmse_bps"] < 1.5

    # Verify implied_vol residual mode on scalar G2++
    res_iv = cal.calibrate(
        G2PlusPlus(a=0.15, b=0.80, sigma=0.012, eta=0.015, rho=-0.65),
        curve,
        targets,
        fixed={"a": 0.15, "b": 0.80, "rho": -0.65},
        residual_type="implied_vol",
    )
    assert res_iv.converged

    # Verify MarketSimulator MC reprices 2x2 swaption under piecewise G2++!
    ms = ModelSet()
    ms.add_curve(icp, res.model)
    d1 = t0 + timedelta(days=365)
    d2 = t0 + timedelta(days=730)
    sim = MarketSimulator(ms).simulate(mkt, [d1, d2], n_paths=12_000, seed=11)

    sw = targets[2]  # 2x2
    t2 = (d2 - t0).days / DAY_BASE
    ends = np.array(sw.times[1:], float)
    states = sim.states[d2]  # (n_paths, 2)
    bonds = res.model.bond_price(t2, ends[:, None], states[None, :, :]).T
    acc = np.array(sw.accruals, float)
    cash = sw.strike * acc
    cash[-1] += 1.0
    payoff = np.maximum(1.0 - bonds @ cash, 0.0)
    mc_pv = float(np.mean(sim.discounts[icp][d2] * payoff))
    se = float(np.std(sim.discounts[icp][d2] * payoff, ddof=1) / np.sqrt(len(payoff)))
    model_pv = sw.value(res.model)
    assert abs(mc_pv - model_pv) < 3.5 * se


def test_caplet_from_market_bootstrap():
    mkt, _, sofr = _make_rates_market()
    t0 = mkt.t
    curve = mkt.get_index_curve(sofr)
    mkt.set_cap_floor_vol_surface(
        sofr,
        CapFloorVolSurface.from_sabr_slices(
            t0,
            sofr,
            {
                0.5: (0.042, SABRModel(0.0085, 0.0, 0.0, 0.0)),
                1.0: (0.042, SABRModel(0.0095, 0.0, 0.0, 0.0)),
                2.0: (0.042, SABRModel(0.0090, 0.0, 0.0, 0.0)),
            },
        ),
    )
    caplets = [
        CapFloor.caplet_from_market(
            mkt,
            sofr,
            t0 + timedelta(days=int(yr * 365)),
            t0 + timedelta(days=int((yr + 0.25) * 365)),
            collateral_index=sofr,
        )
        for yr in (0.5, 1.0, 2.0)
    ]
    res = MarketCalibrator().bootstrap_piecewise_sigma(
        HullWhite1F(a=0.10, sigma=0.009), curve, caplets
    )
    assert np.max(np.abs(res.diagnostics["pv_errors"])) < 1e-10
