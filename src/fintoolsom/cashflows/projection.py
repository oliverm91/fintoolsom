"""Projection of fixed and floating coupons shared by swaps and bonds."""

from datetime import date

import numpy as np

from ..market import Market
from .legs import FixedLeg, SwapLeg, TermRateLeg
from .coupons import FixedCoupon, OvernightCoupon, TermRateCoupon


def project_flows(
    leg: SwapLeg, market: Market, *, settlement: date | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Flows, in the leg currency, of the coupons not yet paid.

    The settlement date filters payments. The market date determines which
    fixings are known. Settlement defaults to the market date.

    Realised fixings come from the index history (``market.get_index``).

    OvernightLeg and XCCYFloatingLeg, split by start date:

    * running (``start < t < payment``): realised ``[start, t]`` (index business
      days, or ICP level ratio) compounded with the projection ``[t, end]``, or
      fully realised when ``end <= t``.
    * future (``start >= t``): forward accrual from the projection curve.

    TermRateLeg, split by fixing date:

    * fixed (``fixing_date <= t``): the fixed rate over the whole coupon.
    * to project (``fixing_date > t``): forward accrual from the projection curve.

    Parameters
    ----------
    leg : SwapLeg
        Fixed, term-rate, overnight or cross-currency floating leg.
    market : Market
        Market at the valuation date.

    Returns
    -------
    future_payment : numpy.ndarray of bool
        Per-coupon mask of the coupons paid after settlement.
    flows : numpy.ndarray
        Flows of those coupons (interest + spread + amortization).

    Raises
    ------
    KeyError
        If a realised fixing is needed and is missing from the index history.
    """
    t = market.t.toordinal()
    cutoff = t if settlement is None else settlement.toordinal()
    if cutoff < t:
        raise ValueError("Settlement precedes the market date.")
    future_payment = leg._payment_ordinals > cutoff
    if not future_payment.any():
        return future_payment, np.zeros(0)

    if isinstance(leg, FixedLeg):
        return future_payment, leg.flows[future_payment]

    # Projection goes through the market's accrual (interest per unit notional) of
    # the leg's index, on that index's curve.

    # Overnight and cross-currency legs first: most swaps are not on a term rate.
    if not isinstance(leg, TermRateLeg):
        # Running: started, not yet paid. With a payment lag there can be two: one
        # ended (fully realised) awaiting payment, and the next one accruing.
        running = future_payment & (leg._start_ordinals < t)
        if not running.any():  # nothing started yet: every unpaid coupon projects
            return future_payment, _projected_flows(leg, market, future_payment)
        pure_future = future_payment & ~running

        flows = np.zeros(int(future_payment.sum()))
        if pure_future.any():
            flows[pure_future[future_payment]] = _projected_flows(
                leg, market, pure_future
            )
        flows[running[future_payment]] = _running_flows(leg, market, running)
        return future_payment, flows

    # Term-rate leg: once fixing_date <= t the rate is locked, wherever
    # start_date falls.
    set_mask = future_payment & (leg._fixing_ordinals <= t)
    if not set_mask.any():  # nothing fixed yet: every unpaid coupon projects
        return future_payment, _projected_flows(leg, market, future_payment)
    to_proj_mask = future_payment & ~set_mask

    flows = np.zeros(int(future_payment.sum()))
    history = _index_history(leg, market)
    flows[set_mask[future_payment]] = [
        history.get_rate(leg.fixing_dates[i]).get_accrued_interest(
            leg.residuals[i], leg.start_dates[i], leg.end_dates[i]
        )
        + leg.fixed_flows[i]
        for i in np.flatnonzero(set_mask)
    ]
    if to_proj_mask.any():
        flows[to_proj_mask[future_payment]] = _projected_flows(
            leg, market, to_proj_mask
        )
    return future_payment, flows


def _projected_flows(leg, market: Market, mask: np.ndarray) -> np.ndarray:
    """Flows of the `mask` coupons, interest projected over their whole period.

    The index accrues over each coupon's projection window: its period, or for a
    term-rate coupon its fixing window, whose forward is then accrued over the
    period (:meth:`FloatingLeg._projected_interest`). One vectorised curve read for
    all the coupons.

    ``fixed_flows`` holds the spread and the notional repaid with the final
    coupon (final exchange): same-currency legs cancel it, cross-currency legs
    exchange it.
    """
    accruals = market._accrual_at_ordinals(
        leg.index, leg._window_start_ordinals[mask], leg._window_end_ordinals[mask]
    )
    return (
        leg.residuals[mask] * leg._projected_interest(accruals, mask)
        + leg.fixed_flows[mask]
    )


def _running_flows(leg, market: Market, mask: np.ndarray) -> np.ndarray:
    """Flows of the started, unpaid overnight coupons in `mask`.

    The realised part ``[start, min(t, end)]`` comes from the index history
    (compounded on the index's business days, or the ratio of published ICP
    levels), compounded with the projection over ``[t, end]``, which is zero
    for a coupon already ended.

    A scalar loop: `mask` holds one or two coupons, too few for array
    projection to beat scalar ``get_accrual`` (measured ~8 us slower per call).
    """
    flows = []
    for i in np.flatnonzero(mask):
        interest = _overnight_interest(
            leg.index, leg.residuals[i], leg.start_dates[i], leg.end_dates[i], market
        )
        flows.append(interest + leg.fixed_flows[i])
    return np.array(flows)


def _overnight_interest(index, residual, start, end, market):
    interest = 0.0
    if start < market.t:
        history = market.get_index(index.name)
        interest = history.get_accrued_interest(residual, start, min(market.t, end))
    if end > market.t:
        interest += (residual + interest) * market.get_accrual(
            index, max(start, market.t), end
        )
    return interest


def accrued_interest(
    coupon: FixedCoupon | OvernightCoupon | TermRateCoupon,
    settlement: date,
    market: Market,
    *,
    termination_date: date | None = None,
) -> float:
    """Interest earned through settlement, excluding amortization.

    Observations stop at the market date. Project only the additional days
    up to settlement, independently of the rest of the coupon.
    """
    if settlement < market.t:
        raise ValueError("Settlement precedes the market date.")
    start, end = coupon.start_date, min(settlement, coupon.end_date)
    if end <= start:
        return 0.0
    n = coupon.residual
    if isinstance(coupon, FixedCoupon):
        return coupon.rate.get_accrued_interest(
            n,
            start,
            end,
            coupon.termination_date if coupon.context is None else None,
            context=coupon.context,
        )
    index = coupon.index
    if index is None:
        raise ValueError("A standalone floating coupon requires its index.")
    if isinstance(coupon, TermRateCoupon):
        if coupon.fixing_date <= market.t:
            rate = market.get_index(index.name).get_rate(coupon.fixing_date)
        else:
            window = index.calendar.add_business_days(
                coupon.fixing_date, index.spot_lag
            )
            rate = market.get_index_curve(index).get_forward_rate(
                window, index.get_maturity(window), index.rate_convention
            )
        interest = rate.get_accrued_interest(n, start, end)
    else:
        interest = _overnight_interest(index, n, start, end, market)
    return float(
        interest + coupon.spread.get_accrued_interest(n, start, end, termination_date)
    )


def _index_history(leg, market: Market):
    """History of the leg index, holding its realised fixings.

    Raises
    ------
    KeyError
        If `market` has no history for the index.
    """
    return market.get_index(leg.index.name)
