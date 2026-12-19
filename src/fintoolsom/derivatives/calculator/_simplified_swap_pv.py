"""Present values of simplified swaps (:mod:`fintoolsom.derivatives.swaps.simplified`).

Every leg settles in its own currency and pays on its accrual end dates, so a
leg PV is its unpaid flows discounted in the leg currency; no FX fixing is
projected. A non-started swap also skips the split into paid, running and
future coupons: every coupon is projected and discounted.

A floating leg discounted on its own index curve, with no coupon realised, is
valued at par (:func:`._swap_pv._par_leg_pv`) without checking the leg's
``_par_eligible``: a simplified leg pays on its end dates by construction, and its
schedule is assumed contiguous with the notional repaid through the amortizations,
as every builder makes it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...cashflows.legs import FixedLeg
from ._swap_pv import (
    _discounted_on_index_curve,
    _flows_pv,
    _nothing_realised,
    _par_leg_pv,
    _sum_products,
    _with_initial_exchange,
)

if TYPE_CHECKING:
    from ...market import Market
    from ...market.currencies import Currency
    from ..swaps.simplified import NonStartedSimplifiedSwap, SimplifiedSwap


def get_simplified_swap_mtm(
    swap: SimplifiedSwap, market: Market, currency: Currency
) -> float:
    """Mark-to-market of a :class:`SimplifiedSwap` in the reporting `currency`.

    Each leg's unpaid flows (:func:`~fintoolsom.cashflows.projection.project_flows`) are discounted in the leg
    currency under the swap collateral, and the leg PV is converted at the cash FX rate.

    Parameters
    ----------
    swap : SimplifiedSwap
        Swap to value.
    market : Market
        Market at the valuation date.
    currency : Currency
        Reporting currency.

    Returns
    -------
    float
        PV of the received leg minus PV of the paid leg, in `currency`.
    """
    collateral = swap.collateral_index

    def leg_pv(leg) -> float:
        pv = _simplified_leg_pv(leg, collateral, market)
        if swap.initial_exchange:
            pv = _with_initial_exchange(pv, leg, collateral, market)
        return market.convert_value_currency(pv, leg.currency, currency)

    return leg_pv(swap.receive_leg) - leg_pv(swap.pay_leg)


def _simplified_leg_pv(leg, collateral, market: Market) -> float:
    """PV of a simplified leg in its own currency: at par when it is floating,
    discounted on its index curve and not yet realised; else its unpaid flows."""
    if (
        not isinstance(leg, FixedLeg)
        and leg._projects_on_accrual
        and _nothing_realised(leg, market.t.toordinal())
        and _discounted_on_index_curve(leg, collateral, market)
    ):
        return _par_leg_pv(leg, market)
    return _flows_pv(leg, collateral, market)


def _non_started_leg_pv(leg, collateral, market: Market) -> float:
    """PV of a leg none of whose coupons has started, in the leg currency.

    A floating leg projects every coupon over its projection window on its index
    curve (``[start, end]``, or a term-rate coupon's fixing window), or is valued at
    par when that curve also discounts it and every window is the accrual period.
    """
    if isinstance(leg, FixedLeg):
        flows = leg.flows
    elif leg._projects_on_accrual and _discounted_on_index_curve(
        leg, collateral, market
    ):
        return _par_leg_pv(leg, market)
    else:
        accruals = market._accrual_at_ordinals(
            leg.index, leg._window_start_ordinals, leg._window_end_ordinals
        )
        every = np.ones(len(leg.coupons), dtype=bool)
        flows = (
            leg.residuals * leg._projected_interest(accruals, every) + leg.fixed_flows
        )
    dfs = market._dfs_at_ordinals(
        leg.currency, leg._payment_ordinals, collateral=collateral
    )
    return _sum_products(flows, dfs)


def get_non_started_swap_mtm(
    swap: NonStartedSimplifiedSwap, market: Market, currency: Currency
) -> float:
    """Mark-to-market of a :class:`NonStartedSimplifiedSwap` in `currency`.

    As :func:`get_simplified_swap_mtm`, with every coupon unpaid and projected.

    Parameters
    ----------
    swap : NonStartedSimplifiedSwap
        Swap to value.
    market : Market
        Market at the valuation date, on or before ``swap.effective_date``.
    currency : Currency
        Reporting currency.

    Returns
    -------
    float
        PV of the received leg minus PV of the paid leg, in `currency`.

    Raises
    ------
    ValueError
        If ``market.t`` is after ``swap.effective_date``: a coupon may have
        started or been paid. Curves would still return discount factors there
        (an index curve's spot segment reaches back past its curve date), so the
        value would be wrong without an error.
    """
    if market.t > swap.effective_date:
        raise ValueError(
            f"A NonStartedSimplifiedSwap effective {swap.effective_date} cannot be "
            f"valued on {market.t}, after it starts: use a SimplifiedSwap or a Swap."
        )
    collateral = swap.collateral_index

    def leg_pv(leg) -> float:
        pv = _non_started_leg_pv(leg, collateral, market)
        if swap.initial_exchange:
            pv = _with_initial_exchange(pv, leg, collateral, market)
        return market.convert_value_currency(pv, leg.currency, currency)

    return leg_pv(swap.receive_leg) - leg_pv(swap.pay_leg)
