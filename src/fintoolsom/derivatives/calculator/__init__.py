"""Valuation of derivative instruments.

The functions live in topic modules (``_fx``, ``_forwards``, ``_options``,
``_swap_pv``, ``_swap_risk``); :class:`Calculator` exposes them as staticmethods
so ``from fintoolsom.derivatives.calculator import Calculator`` keeps working.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..forwards.forwards import NDF, Forward
from ..options.cap_floor import CapFloorOption, Caplet, Collar
from ..options.options import Option
from ..options.swaption import Swaption
from ..swaps.simplified import NonStartedSimplifiedSwap, SimplifiedSwap
from ..swaps.swaps import Swap
from . import (
    _forwards,
    _fx,
    _options,
    _rate_options,
    _simplified_swap_pv,
    _swap_pv,
    _swap_risk,
)
from ._batch import ValuationBatch
from ._rate_options import RateOptionGreeks

if TYPE_CHECKING:
    from ...market import Market
    from ...market.currencies import Currency

__all__ = ["Calculator", "ValuationBatch", "RateOptionGreeks"]


class Calculator:
    """Valuation of derivative instruments.

    Instruments only hold data. Every method is a staticmethod taking the
    instrument plus the market data it needs; nothing is cached or stored.
    """

    # --- FX ---
    get_fx_fixings = staticmethod(_fx.get_fx_fixings)

    # --- Forwards ---
    get_forward_mtm = staticmethod(_forwards.get_forward_mtm)
    get_ndf_mtm = staticmethod(_forwards.get_ndf_mtm)

    # --- Options (Garman-Kohlhagen / Black-Scholes for FX) ---
    get_option_log_moneyness = staticmethod(_options.get_option_log_moneyness)
    get_option_mtm = staticmethod(_options.get_option_mtm)
    get_option_delta = staticmethod(_options.get_option_delta)
    get_option_gamma = staticmethod(_options.get_option_gamma)
    get_option_vega = staticmethod(_options.get_option_vega)
    get_strike_from_delta = staticmethod(_options.get_strike_from_delta)
    get_call_strike_from_delta = staticmethod(_options.get_call_strike_from_delta)
    get_put_strike_from_delta = staticmethod(_options.get_put_strike_from_delta)
    get_mtm_option = staticmethod(_options.get_mtm_option)

    # --- Rate Options (Bachelier / Shifted Black) ---
    get_caplet_mtm = staticmethod(_rate_options.get_caplet_mtm)
    get_caplet_greeks = staticmethod(_rate_options.get_caplet_greeks)
    get_cap_floor_mtm = staticmethod(_rate_options.get_cap_floor_mtm)
    get_cap_floor_greeks = staticmethod(_rate_options.get_cap_floor_greeks)
    get_collar_mtm = staticmethod(_rate_options.get_collar_mtm)
    get_swaption_mtm = staticmethod(_rate_options.get_swaption_mtm)
    get_swaption_greeks = staticmethod(_rate_options.get_swaption_greeks)
    implied_normal_vol = staticmethod(_rate_options.implied_normal_vol)
    implied_black_vol = staticmethod(_rate_options.implied_black_vol)

    # --- Swaps ---
    get_swap_mtm = staticmethod(_swap_pv.get_swap_mtm)
    get_leg_pv = staticmethod(_swap_pv.get_leg_pv)
    get_leg_duration = staticmethod(_swap_risk.get_leg_duration)
    get_leg_dv01 = staticmethod(_swap_risk.get_leg_dv01)

    # --- Simplified swaps (curve building) ---
    get_simplified_swap_mtm = staticmethod(_simplified_swap_pv.get_simplified_swap_mtm)
    get_non_started_swap_mtm = staticmethod(
        _simplified_swap_pv.get_non_started_swap_mtm
    )

    # --- Dispatcher ---

    @staticmethod
    def valuate(
        instrument: (
            Forward | NDF | Option | Swap | Caplet | CapFloorOption | Collar | Swaption
        ),
        market: Market,
        currency: Currency,
    ) -> float:
        """Mark-to-market of any supported instrument.

        NDF is checked before Forward, since NDF subclasses Forward, and the
        simplified swaps before Swap, most specific first.

        Parameters
        ----------
        instrument : Forward, NDF, Option or Swap
            Instrument to value.
        market : Market
            Market at the valuation date.
        currency : Currency
            Reporting currency.

        Returns
        -------
        float

        Raises
        ------
        NotImplementedError
            For an unsupported instrument type.
        """
        if isinstance(instrument, NDF):
            return _forwards.get_ndf_mtm(instrument, market, currency)
        if isinstance(instrument, Forward):
            return _forwards.get_forward_mtm(instrument, market, currency)
        if isinstance(instrument, Swap):
            if isinstance(instrument, NonStartedSimplifiedSwap):
                return _simplified_swap_pv.get_non_started_swap_mtm(
                    instrument, market, currency
                )
            if isinstance(instrument, SimplifiedSwap):
                return _simplified_swap_pv.get_simplified_swap_mtm(
                    instrument, market, currency
                )
            return _swap_pv.get_swap_mtm(instrument, market, currency)
        if isinstance(instrument, Option):
            return _options.get_mtm_option(instrument, market, currency)
        if isinstance(instrument, Caplet):
            return _rate_options.get_caplet_mtm(instrument, market, currency)
        if isinstance(instrument, CapFloorOption):
            return _rate_options.get_cap_floor_mtm(instrument, market, currency)
        if isinstance(instrument, Collar):
            return _rate_options.get_collar_mtm(instrument, market, currency)
        if isinstance(instrument, Swaption):
            return _rate_options.get_swaption_mtm(instrument, market, currency)

        from ...fixedIncome.Repo import _SecuredFinancing
        from ...portfolio.positions import Position, BondPosition

        if isinstance(instrument, _SecuredFinancing):
            return instrument.valuate(market, currency)
        if isinstance(instrument, BondPosition):
            return instrument.valuate(market, currency)
        if isinstance(instrument, Position):
            return instrument.quantity * Calculator.valuate(
                instrument.instrument, market, currency
            )
        raise NotImplementedError(
            f"No valuation routing implemented for instrument type {type(instrument).__name__}."
        )

    @staticmethod
    def valuate_many(instruments, market: Market, currency: Currency) -> np.ndarray:
        """Mark-to-market of each of `instruments`, the curves read once per source.

        The values of :meth:`valuate` on each instrument, to the bit. To value the same
        instruments again as the curves move (a solver), compile them once with
        :class:`ValuationBatch` and call its ``values``.

        Parameters
        ----------
        instruments : list
            Instruments :meth:`valuate` supports.
        market : Market
            Market at the valuation date.
        currency : Currency
            Reporting currency.

        Returns
        -------
        numpy.ndarray
            One MTM per instrument, in order.
        """
        return ValuationBatch(instruments, market, currency).values()
