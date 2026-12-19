"""Project TERM3M over an existing USD discount curve via the public builder."""

from datetime import timedelta

import numpy as np
import pytest

from fintoolsom.curve_builder import InsufficientQuotesError, build_curves
from fintoolsom.derivatives import Calculator
from fintoolsom.market import Currency
from fintoolsom.rates import InterpolationMethod, PillarCurve
from tests.factories.quote_factory import (
    QUOTE_DATE,
    SOFR,
    TERM3M,
    load_quotes,
    term_irs_quotes,
    term_market,
)


@pytest.fixture
def market():
    market = term_market()
    market.risk_free_index = SOFR
    market.set_curve(
        SOFR,
        PillarCurve(
            QUOTE_DATE,
            [QUOTE_DATE + timedelta(days=n) for n in (0, 365, 1095)],
            [0.05, 0.05],
            InterpolationMethod.PiecewiseConstant,
        ),
    )
    return market


@pytest.fixture
def quotes():
    return term_irs_quotes(load_quotes(), tenors=["12M", "18M", "2Y"])


def test_independent_projection_reprices_all_swaps(market, quotes):
    discount = market.get_index_curve(SOFR)
    build_curves(quotes, market, report_currency=Currency.USD)
    assert market.get_index_curve(SOFR) is discount
    curve = market.get_index_curve(TERM3M)
    assert len(curve.forward_rates) == 1 + len(quotes)
    assert np.all((0 < curve.forward_rates) & (curve.forward_rates < 0.20))
    for quote in quotes:
        mtm = Calculator.get_swap_mtm(quote.get_instrument(), market, Currency.USD)
        assert mtm == pytest.approx(0.0, abs=1e-6)


def test_duplicate_projection_pillar_raises(market, quotes):
    duplicate = term_irs_quotes(load_quotes(), spread_bps=50, tenors=["12M"])
    with pytest.raises(InsufficientQuotesError):
        build_curves(quotes + duplicate, market, report_currency=Currency.USD)


def test_projection_index_without_rate_history_cannot_be_anchored(market, quotes):
    del market.indexes_history[TERM3M.name]
    with pytest.raises(InsufficientQuotesError, match="no rate history"):
        build_curves(quotes, market, report_currency=Currency.USD)
