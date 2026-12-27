from datetime import date, timedelta

import numpy as np
import pytest

from fintoolsom.market import (
    MarketHistory,
    Market,
    CurveHistory,
    Currency,
    CurrencyPair,
    DiscountCurveKey,
    FX_Rate,
    OvernightInterestPriceIndex,
    OvernightInterestPriceHistory,
    OvernightRateIndex,
)
from fintoolsom.rates import PillarCurve, InterpolationMethod
from fintoolsom.risk_factors import AdditiveSpread, InflationSpread
from fintoolsom.dates import last_known_uf_date


ICP = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)
USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
UF = CurrencyPair(Currency.CLF, Currency.CLP)
T = date(2025, 1, 2)


def flat(day, rate):
    years = np.array([1, 2, 5])
    return PillarCurve.from_dfs(
        day,
        [day + timedelta(days=int(t) * 365) for t in years],
        np.exp(-years * rate),
        InterpolationMethod.PiecewiseConstant,
    )


def test_as_of_preserves_vintages_and_publication_cutoff():
    later = T + timedelta(days=4)
    first = Market(T, risk_free_index=ICP, curves={ICP: flat(T, 0.05)})
    first.add_index(OvernightInterestPriceHistory(ICP, {T: 100, later: 400}))
    first.add_fx_rate(T, FX_Rate(USDCLP, 900))
    first.add_fx_rate(later, FX_Rate(USDCLP, 999))
    limit = last_known_uf_date(T)
    first.add_fx_rate(limit, FX_Rate(UF, 40000))
    first.add_fx_rate(limit + timedelta(days=1), FX_Rate(UF, 99999))
    second = Market(later, risk_free_index=ICP, curves={ICP: flat(later, 0.04)})
    second.add_fx_rate(T, FX_Rate(USDCLP, 905))
    second.add_index(OvernightInterestPriceHistory(ICP, {T: 101, later: 102}))
    h = MarketHistory.from_markets({later: second, T: first})
    assert h.dates == (T, later)
    view = h.as_of(T)
    assert view.dates == (T,)
    assert view.get_curve_history(Currency.CLP).dates == (T,)
    close = view.get_market()
    assert close.get_fx_rate(T, USDCLP).value == 900
    assert close.get_fx_known_until(UF) == limit
    assert close.get_index("ICP").values == {T: 100}
    assert close.get_fx_known_until(USDCLP) == T
    close.add_fx_rate(T, FX_Rate(USDCLP, 1))
    assert h.get_market(T).get_fx_rate(T, USDCLP).value == 900
    assert h.get_market(later).get_fx_rate(T, USDCLP).value == 905
    assert h.get_index_history(ICP).values[T] == 101
    assert h.get_index_history(ICP)._filled_dates == {date(2025, 1, 3)}
    with pytest.raises(ValueError, match="cutoff"):
        Market(later, history=view)


def test_discounting_does_not_pool_funding_regimes():
    d = T + timedelta(days=1)
    a = Market(
        T,
        risk_free_index=ICP,
        curves={Currency.USD: flat(T, 0.04), SOFR: flat(T, 0.03)},
    )
    b = Market(d, risk_free_index=SOFR, curves={SOFR: flat(d, 0.02)})
    history = MarketHistory({T: a, d: b})
    with pytest.raises(ValueError, match="Specify collateral"):
        history.get_curve_history(Currency.USD)
    assert history.get_curve_history(DiscountCurveKey(Currency.USD, ICP)).dates == (T,)
    assert history.get_curve_history(SOFR).dates == (T, d)
    assert history.as_of(T).get_curve_history(Currency.USD).dates == (T,)


def test_panels_spreads_and_pca():
    days = [T + timedelta(days=i) for i in range(5)]
    r = np.array([0.03, 0.02, 0.04, 0.03, 0.06])
    history = CurveHistory({d: flat(d, y) for d, y in zip(days, r)})
    base = CurveHistory({d: flat(d, 0.05) for d in days[1:]})
    np.testing.assert_allclose(
        history.get_zero_rates(["1M", "1Y", 4]), np.repeat(r[:, None], 3, axis=1)
    )
    np.testing.assert_allclose(history.get_forward_rates([1], [2])[:, 0], r)
    np.testing.assert_allclose(
        history.get_spread_history(base, [1])[:, 0], r[1:] - 0.05
    )
    pca = history.pca([1, 2])
    assert pca.explained_variance_ratio[0] == pytest.approx(1)
    for transform in (AdditiveSpread(), InflationSpread()):
        factors = transform.extract_history(history, base)
        assert factors.dates == tuple(days[1:])
        d = days[2]
        curve = transform.reconstruct(base[d], factors[d])
        assert curve.get_df(d + timedelta(days=365)) == pytest.approx(np.exp(-0.04))
    with pytest.raises(ValueError):
        history.get_forward_rates([1], [0.5])
