"""Swap leg flows and present values, deliverable or not."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ...cashflows.legs import FloatingLeg, TermRateLeg
from ...cashflows.projection import (
    project_flows as _leg_flows,
    _index_history as _index_history,
)
from ..swaps.swaps import LegSide
from ...market.currencies import CurrencyPair

if TYPE_CHECKING:
    from ...market import Market
    from ...market.currencies import Currency
    from ..swaps.swaps import Swap


def _sum_products(a: np.ndarray, b: np.ndarray) -> float:
    """``sum(a * b)``, correctly rounded (:func:`math.fsum`).

    PVs sum with ``math.fsum`` rather than ``np.dot``: BLAS kernels choose their own
    summation order (and fused multiply-adds), so ``np.dot`` cannot be reproduced
    exactly elsewhere; the correctly rounded sum is the same in the C++ backend.
    """
    return math.fsum((a * b).tolist())


def _leg_pv(leg, collateral, market: Market) -> float:
    """PV of a leg settled in its own currency.

    Parameters
    ----------
    leg : SwapLeg
        Leg to value.
    collateral : InterestIndex or None
        CSA collateral index; None means uncollateralised.
    market : Market
        Market at the valuation date.

    Returns
    -------
    float
        PV in the leg currency.
    """
    if (
        isinstance(leg, FloatingLeg)
        and leg._par_eligible
        and _nothing_realised(leg, market.t.toordinal())
        and _discounted_on_index_curve(leg, collateral, market)
    ):
        return _par_leg_pv(leg, market)
    return _flows_pv(leg, collateral, market)


def _flows_pv(leg, collateral, market: Market) -> float:
    """PV of a leg settled in its own currency: every unpaid flow discounted."""
    future_payment, flows = _leg_flows(leg, market)
    if not future_payment.any():
        return 0.0
    dfs = market._dfs_at_ordinals(
        leg.currency, leg._payment_ordinals[future_payment], collateral=collateral
    )
    return _sum_products(flows, dfs)


def _nothing_realised(leg, t: int) -> bool:
    """No coupon of the floating `leg` has started accruing (overnight) or fixed
    (term rate) by the ordinal `t`: every flow is projected."""
    first = (
        leg._fixing_ordinals if isinstance(leg, TermRateLeg) else leg._start_ordinals
    )
    return first.size > 0 and first[0] > t


def _discounted_on_index_curve(leg, collateral, market: Market) -> bool:
    """The curve discounting the leg is the one projecting its index.

    As :meth:`Market._dfs_at_ordinals` resolves it: the collateral's curve when the
    collateral is in the leg currency, else (uncollateralised) the risk-free index's
    curve when the risk-free index is in the leg currency. Curves are stored by index
    name.
    """
    index = collateral if collateral is not None else market.risk_free_index
    return (
        index is not None
        and index.currency == leg.currency
        and index.name == leg.index.name
    )


def _par_leg_pv(leg, market: Market) -> float:
    """PV of a par-eligible floating leg discounted on its index curve, before any
    coupon is realised.

    With ``df`` the index curve, coupon ``i`` pays at its end ``e_i``
    ``residual_i * (df(s_i) / df(e_i) - 1) + spread_i + amortization_i``. Since
    ``s_{i+1} = e_i`` and ``residual_{i+1} = residual_i - amortization_i``, the index
    interest and amortizations discount to ``residuals[0] * df(s_0)``; only the
    spreads need the end-date dfs.
    """
    curve = market.get_index_curve(leg.index)
    pv = leg.residuals[0] * curve._dfs_at_ordinals(leg._start_ordinals[:1])[0]
    if leg._has_spread:
        pv += _sum_products(
            leg.spreads_values, curve._dfs_at_ordinals(leg._end_ordinals)
        )
    return float(pv)


def _leg_pv_non_deliverable(
    leg, collateral, market: Market, settlement_currency: Currency
) -> float:
    """PV of a leg settled non-deliverably in `settlement_currency`.

    Each unpaid flow is converted at its FX fixing (realised if fixed on or
    before ``market.t``, including a flow fixed but not yet paid; projected
    otherwise) and discounted from its payment date in `settlement_currency`.

    Parameters
    ----------
    leg : SwapLeg
        Leg to value.
    collateral : InterestIndex or None
        CSA collateral index; None means uncollateralised.
    market : Market
        Market at the valuation date.
    settlement_currency : Currency
        Currency the flows are paid in.

    Returns
    -------
    float
        PV in `settlement_currency`.
    """
    if leg.currency == settlement_currency:
        return _leg_pv(leg, collateral, market)
    future_payment, flows = _leg_flows(leg, market)
    if not future_payment.any():
        return 0.0
    fx = market._future_fx_rates_at_ordinals(
        CurrencyPair(leg.currency, settlement_currency),
        leg._fx_fixing_ordinals[future_payment],
    )
    dfs = market._dfs_at_ordinals(
        settlement_currency,
        leg._payment_ordinals[future_payment],
        collateral=collateral,
    )
    return math.fsum((flows * fx * dfs).tolist())


def get_swap_mtm(swap: Swap, market: Market, currency: Currency) -> float:
    """Swap mark-to-market in the reporting `currency`.

    Each leg settles in :meth:`Swap.leg_settlement_currency`. A leg settled in
    its own currency is valued there; otherwise (non-deliverable swap, or a
    UF leg, always paid in CLP) every flow is converted at its FX fixing and
    discounted in the settlement currency. Each leg PV is then converted to
    `currency` at the cash FX rate. The final notional exchange is the last coupon's
    amortization; a deliverable swap with ``initial_exchange`` also pays each
    leg's first residual on its first start date (:func:`_initial_exchange_pv`).

    Parameters
    ----------
    swap : Swap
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
    return get_leg_pv(swap, LegSide.RECEIVE, market, currency) - get_leg_pv(
        swap, LegSide.PAY, market, currency
    )


def get_leg_pv(swap: Swap, side: LegSide, market: Market, currency: Currency) -> float:
    """PV of one leg of `swap`, in the reporting `currency`.

    The leg settles in :meth:`Swap.leg_settlement_currency` and is discounted
    under the swap's collateral, as in :func:`get_swap_mtm`.

    Parameters
    ----------
    swap : Swap
        Swap to value one leg of.
    side : LegSide
        Which leg: ``LegSide.RECEIVE`` or ``LegSide.PAY``.
    market : Market
        Market at the valuation date.
    currency : Currency
        Reporting currency.

    Returns
    -------
    float
        PV of the unpaid flows, positive for a leg that pays to its holder.
    """
    leg = swap.leg(side)
    settlement = swap.leg_settlement_currency(leg)
    pv = _leg_pv_non_deliverable(leg, swap.collateral_index, market, settlement)
    if swap.initial_exchange:  # deliverable: settlement is the leg currency
        pv = _with_initial_exchange(pv, leg, swap.collateral_index, market)
    return market.convert_value_currency(pv, settlement, currency)


def _initial_exchange_pv(leg, collateral, market: Market) -> float | None:
    """PV, in the leg currency, of the leg paying its first residual on its first
    start date (a deliverable swap's initial exchange); None once that date is on or
    before ``market.t``: paid, like a coupon."""
    start = leg._start_ordinals[:1]
    if start.size == 0 or start[0] <= market.t.toordinal():
        return None
    df = market._dfs_at_ordinals(leg.currency, start, collateral=collateral)[0]
    return -float(leg.residuals[0]) * df


def _with_initial_exchange(pv: float, leg, collateral, market: Market) -> float:
    """`pv` plus the leg's unpaid initial exchange. ``ValuationBatch`` adds it the
    same way, after the leg's flows, so the two agree to the bit."""
    exchange = _initial_exchange_pv(leg, collateral, market)
    return pv if exchange is None else float(pv + exchange)
