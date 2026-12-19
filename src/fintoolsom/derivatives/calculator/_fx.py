"""Vectorized FX fixings for Calculator."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import numpy as np

from ...dates.date_counts import date_ordinals
from ...market.currencies import CurrencyPair

if TYPE_CHECKING:
    from ...market import Market
    from ...market.currencies import Currency


def get_fx_fixings(
    base_currency: Currency,
    quote_currency: Currency,
    fixing_dates: list[date],
    market: Market,
) -> np.ndarray:
    """FX rates (quote per unit of base) fixed on `fixing_dates`, known or
    projected; see :meth:`Market.get_future_fx_rate`.

    Returns
    -------
    numpy.ndarray
        One FX rate per fixing date.
    """
    return market._future_fx_rates_at_ordinals(
        CurrencyPair(base_currency, quote_currency), date_ordinals(fixing_dates)
    )
