from datetime import date
from math import exp

import pytest

from fintoolsom.cashflows import (
    OvernightCoupon,
    OvernightLeg,
    TermRateCoupon,
    TermRateLeg,
    accrued_interest,
    project_flows,
)
from fintoolsom.dates import ModifiedFollowingConvention
from fintoolsom.market import (
    Currency,
    Market,
    OvernightRateHistory,
    OvernightRateIndex,
    Term,
    TermRateHistory,
    TermRateIndex,
    TermUnit,
)
from fintoolsom.rates import Rate, SOFR_CONVENTION
from tests.factories.curve_factory import flat_curve

A, T, B, C = date(2025, 1, 3), date(2025, 1, 6), date(2025, 4, 3), date(2025, 7, 3)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)
TERM = TermRateIndex(
    "TERM",
    Term(3, TermUnit.M, ModifiedFollowingConvention()),
    currency=Currency.USD,
    spot_lag=0,
)
SPREAD = Rate(SOFR_CONVENTION, 0.012)


def test_started_overnight():
    c = OvernightCoupon(100, 100, A, B, B, SPREAD, index=SOFR)
    market = Market(T, curves={SOFR: flat_curve(T, 0.05)})
    with pytest.raises(KeyError):
        accrued_interest(c, T, market)
    market.add_index(OvernightRateHistory(SOFR, {A: Rate(SOFR_CONVENTION, 0.03)}))
    realised = 0.03 * 3 / 360
    assert accrued_interest(c, T, market) == pytest.approx(
        100 * (realised + 0.012 * 3 / 360)
    )
    settlement = date(2025, 1, 8)
    expected = 100 * ((1 + realised) * exp(0.05 * 2 / 365) - 1 + 0.012 * 5 / 360)
    assert accrued_interest(c, settlement, market) == pytest.approx(expected)
    leg = OvernightLeg([c], SOFR, SPREAD)
    assert project_flows(leg, market)[1][0] == pytest.approx(
        100 + accrued_interest(c, B, market)
    )
    assert project_flows(leg, market, settlement=B)[1].size == 0
    with pytest.raises(ValueError, match="precedes"):
        project_flows(leg, market, settlement=A)


def test_fixings_and_settlement_are_separate():
    c1 = TermRateCoupon(100, 0, A, B, B, SPREAD, index=TERM)
    c2 = TermRateCoupon(100, 100, B, C, C, SPREAD, index=TERM)
    leg = TermRateLeg([c1, c2], TERM, SPREAD, [A, B])
    market = Market(T, curves={TERM: flat_curve(T, 0.04)})
    with pytest.raises(KeyError):
        project_flows(leg, market)
    mask, flows = project_flows(leg, market, settlement=B)
    assert list(mask) == [False, True]
    expected = 100 * (exp(0.04 * 91 / 365) + 0.012 * 91 / 360)
    assert flows[0] == pytest.approx(expected)
    assert accrued_interest(c2, C, market) == pytest.approx(expected - 100)
    market.add_index(TermRateHistory(TERM, {A: Rate(SOFR_CONVENTION, 0.031)}))
    assert accrued_interest(c1, T, market) == pytest.approx(100 * 0.043 * 3 / 360)
    assert project_flows(leg, market)[1][0] == pytest.approx(100 * 0.043 * 90 / 360)
