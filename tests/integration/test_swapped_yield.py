"""Real CLP/USD inputs and the basis sign on the USD leg."""

from pathlib import Path

import pytest

from fintoolsom.market import (
    CrossCurrencyFloatFloatQuote,
    Currency,
    OvernightInterestPriceIndex,
)
from notebooks.build_quotes import build_quotes
from tests.factories.quote_factory import QUOTE_DATE

QUOTES = Path(__file__).resolve().parents[2] / "notebooks" / "quotes.json"


def test_notebook_loads_quoted_basis_in_basis_points():
    quotes = build_quotes(QUOTE_DATE, QUOTES)
    basis = next(
        q
        for q in quotes
        if isinstance(q, CrossCurrencyFloatFloatQuote) and str(q.term) == "5Y"
    )
    assert basis.pay_leg.currency == Currency.USD
    assert basis.pay_leg.index.name == "SOFR"
    assert basis.pay_leg.spread.rate == pytest.approx(9.5 / 10_000)
    assert isinstance(basis.receive_leg.index, OvernightInterestPriceIndex)
    assert basis.receive_leg.spread.rate == 0
