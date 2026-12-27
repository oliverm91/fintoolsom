"""Carry a single close with no access to subsequent observations."""

from datetime import date, timedelta
import numpy as np
import pytest

from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.market import (
    Market,
    MarketHistory,
    Currency,
    CurrencyPair,
    FX_Rate,
    OvernightRateHistory,
    OvernightInterestPriceHistory,
    TermRateIndex,
    VolatilitySurface,
    VolatilitySurfaceInterpolationMethod,
)
from fintoolsom.rates import Rate, SOFR_CONVENTION, InterpolationMethod
from fintoolsom.derivatives import Calculator, Forward
from tests.factories.curve_factory import flat_curve, curve_from_dfs
from tests.factories.quote_factory import ICP, SOFR, USDCLP

T = date(2024, 7, 8)
U = date(2024, 7, 18)
END = date(2025, 2, 11)
CLP, USD, UF = Currency.CLP, Currency.USD, Currency.CLF
UFCLP = CurrencyPair(UF, CLP)


def close():
    m = Market(
        T,
        risk_free_index=ICP,
        curves={
            ICP: flat_curve(T, 0.05),
            SOFR: flat_curve(T, 0.043),
            USD: flat_curve(T, 0.04),
            UF: flat_curve(T, 0.02),
        },
    )
    m.add_index(OvernightInterestPriceHistory(ICP, {T: 140000.0}))
    m.add_fx_rate(T, FX_Rate(USDCLP, 960.0))
    m.add_fx_rate(T, FX_Rate(UFCLP, 40000.0))
    return m


@pytest.mark.parametrize(
    "method",
    [
        InterpolationMethod.PiecewiseConstant,
        InterpolationMethod.CubicSpline,
        InterpolationMethod.HermiteCubicSpline,
    ],
)
def test_exact_rebasing_even_between_knots_and_in_final_segment(method):
    m = close()
    curve = curve_from_dfs(
        T, [T + timedelta(days=d) for d in (4, 40, 365)], [0.999, 0.995, 0.951], method
    )
    m.set_curve(ICP, curve)
    future = m.age(U)
    dates = [U, U + timedelta(days=23), END]
    for ccy, collateral in [
        (CLP, None),
        (USD, None),
        (CLP, SOFR),
        (USD, SOFR),
        (UF, SOFR),
    ]:
        original = m.get_dfs(ccy, dates, collateral=collateral)
        np.testing.assert_allclose(
            future.get_dfs(ccy, dates, collateral=collateral),
            original / original[0],
            rtol=1e-13,
        )
    later = U + timedelta(days=100)
    rolled = future.age(later).curves[ICP]
    assert rolled.curve_date == later
    assert rolled.copy().get_df(END) == pytest.approx(curve.get_df_fwd(later, END))
    assert rolled.parallel_bump_bps(10).get_df(END) == pytest.approx(
        rolled.get_df(END) * np.exp(-0.001 * (END - later).days / 365)
    )
    assert curve.curve_date == T
    with pytest.raises(ValueError):
        m.age(curve.last_date)


def test_sofr_and_icp_use_their_own_projection_curves():
    m = close()
    aged = m.age(U)
    sofr = aged.get_index("SOFR")
    friday = date(2024, 7, 12)
    assert sofr.get_rate(friday).rate == pytest.approx(
        np.expm1(0.043 * 3 / 365) * 360 / 3
    )
    assert friday + timedelta(days=1) not in sofr.rates
    assert sofr.get_rate(U).rate == pytest.approx(np.expm1(0.043 / 365) * 360)
    assert sofr.get_accrued_interest(1, T, U) == pytest.approx(
        m.get_accrual(SOFR, T, U)
    )
    assert aged.get_index("ICP").get_value(U) == pytest.approx(
        140000 / m.curves[ICP].get_df(U)
    )
    assert "SOFR" not in m.indexes_history
    assert m.get_index("ICP").values == {T: 140000.0}


def test_known_fixing_wins_and_weekend_is_an_accrual_boundary():
    m = close()
    rate = Rate(SOFR_CONVENTION, 0.08)
    m.add_index(OvernightRateHistory(SOFR, {T: rate}))
    sat = date(2024, 7, 13)
    fri = sat - timedelta(days=1)
    aged = m.age(sat)
    sofr = aged.get_index("SOFR")
    assert sofr.get_rate(T).rate == rate.rate
    assert sat not in sofr.rates
    assert sofr.get_accrued_interest(1, fri, sat) == pytest.approx(
        sofr.get_rate(fri).rate / 360
    )
    assert aged.get_index("ICP").get_value(sat) == pytest.approx(
        140000 / m.curves[ICP].get_df(sat)
    )
    assert aged.age(U).get_index("SOFR").get_accrued_interest(1, T, U) == pytest.approx(
        m.age(U).get_index("SOFR").get_accrued_interest(1, T, U)
    )
    assert list(m.get_index("SOFR").rates) == [T]


def test_term_fixings_use_spot_lag_and_full_tenor():
    index = TermRateIndex(
        "TERM",
        Term(3, TermUnit.M, ModifiedFollowingConvention("US")),
        currency=USD,
        spot_lag=2,
    )
    curve = curve_from_dfs(T, [U, END], [0.998, 0.98])
    aged = Market(T, curves={index: curve}).age(U)
    start = index.calendar.add_business_days(U, 2)
    expected = curve.get_forward_rate(
        start, index.get_maturity(start), index.rate_convention
    )
    assert aged.get_index("TERM").get_rate(U).rate == pytest.approx(expected.rate)


def test_fx_spot_has_lag_cash_equals_original_forward_and_trade_carries():
    m = close()
    aged = m.age(U)
    for day in (T + timedelta(days=1), U):
        expected = m.get_future_fx_rate(USDCLP.get_spot_date(day), USDCLP).value
        assert aged.get_fx_rate(day, USDCLP).value == pytest.approx(expected)
        assert aged.get_fx_rate(day, USDCLP.invert()).value == pytest.approx(
            1 / expected
        )
    assert aged.get_cash_fx_rate(USDCLP).value == pytest.approx(
        m.get_future_fx_rate(U, USDCLP).value
    )
    assert aged.get_future_fx_rate(END, USDCLP).value == pytest.approx(
        m.get_future_fx_rate(END, USDCLP).value
    )
    trade = Forward(1e6, 930, END, True, USDCLP)
    assert Calculator.valuate(trade, aged, CLP) * m.get_df(CLP, U) == pytest.approx(
        Calculator.valuate(trade, m, CLP)
    )
    assert m.get_fx_known_until(USDCLP) == T


def test_published_uf_and_projected_levels_are_separate():
    m = close()
    for i in range(1, 5):
        m.add_fx_rate(T + timedelta(days=i), FX_Rate(UFCLP, 40000 + 8 * i))
    early = m.age(T + timedelta(days=2))
    assert early.get_fx_known_until(UFCLP) == T + timedelta(days=4)
    assert early.get_fx_rate(early.t, UFCLP).value == 40016
    aged = early.age(U)
    assert aged.get_fx_rate(U, UFCLP).value == pytest.approx(
        m.get_future_fx_rate(U, UFCLP).value
    )
    assert aged.get_future_fx_rate(END, UFCLP).value == pytest.approx(
        m.get_future_fx_rate(END, UFCLP).value
    )
    del m.curves[UF]
    with pytest.warns(UserWarning, match="funding curves"):
        partial = m.age(U)
    with pytest.raises(KeyError):
        partial.get_fx_rate(U, UFCLP)


def test_history_and_newer_closes_are_never_read():
    m = close()
    m.interest_rates["TPM"] = {T: Rate(SOFR_CONVENTION, 0.07)}
    tomorrow = Market(U, risk_free_index=ICP, curves={ICP: flat_curve(U, 0.09)})
    tomorrow.add_fx_rate(U, FX_Rate(USDCLP, 17))
    history = MarketHistory.from_markets({T: m, U: tomorrow})
    original = history.get_market(T)
    aged = original.age(U)
    assert aged.history is None
    assert aged.get_fx_rate(U, USDCLP).value != 17
    aged.interest_rates["TPM"].clear()
    assert original.get_rate(T, "TPM").rate == 0.07
    for d in [T, T - timedelta(days=1)]:
        with pytest.raises(ValueError, match="later"):
            m.age(d)


def test_volatility_surface_carries_forward_variance_and_remaps_delta():
    m = close()
    vols = np.array([[0.16, 0.15, 0.17], [0.19, 0.17, 0.18], [0.20, 0.18, 0.19]])
    method = VolatilitySurfaceInterpolationMethod.DoubleLinear
    surface = VolatilitySurface(
        [10, 40, 90], [25, "atm", 75], vols, m.curves[USD], method
    )
    m.volatility_surfaces[USDCLP] = surface
    aged = m.age(U)
    rolled = aged.get_volatility_surface(USDCLP)
    assert rolled.interpolation_method == method
    np.testing.assert_array_equal(rolled.days, [30, 80])
    expected = np.sqrt(
        (vols[1:] ** 2 * np.array([[40], [90]]) - 10 * vols[0] ** 2)
        / np.array([[30], [80]])
    )
    np.testing.assert_allclose(rolled.vols, expected)
    control = VolatilitySurface(
        [30, 80], surface.deltas, expected, aged.curves[USD], method
    )
    np.testing.assert_allclose(rolled.log_moneyness, control.log_moneyness)
    assert rolled.get_volatility(0, 30) == pytest.approx(expected[0, 1])
    second = m.age(T + timedelta(days=25)).get_volatility_surface(USDCLP)
    np.testing.assert_allclose(
        second.vols,
        aged.age(T + timedelta(days=25)).get_volatility_surface(USDCLP).vols,
    )
    late = m.age(END).get_volatility_surface(USDCLP)
    chained = aged.age(END).get_volatility_surface(USDCLP)
    np.testing.assert_allclose(late.vols, chained.vols)
    np.testing.assert_allclose(late.vols, np.broadcast_to(vols[-1], vols.shape))
    np.testing.assert_array_equal(surface.vols, vols)


def test_invalid_forward_variance_is_explicit():
    m = close()
    m.volatility_surfaces[USDCLP] = VolatilitySurface(
        [10, 20], [25, "atm", 75], [[0.5] * 3, [0.1] * 3], m.curves[USD]
    )
    with pytest.raises(ValueError, match="forward variance"):
        m.age(U)
