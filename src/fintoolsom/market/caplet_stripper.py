"""Caplet volatility stripping from flat market cap/floor quotes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.optimize import brentq

from ..dates import ModifiedFollowingConvention, Term, TermUnit
from ..models.sabr import RateVolType
from .rate_vol_quotes import CapFloorVolQuote

if TYPE_CHECKING:
    from ..derivatives.options.cap_floor import CapFloorOption, Caplet
    from .market import Market
    from .rate_vol_surface import CapFloorVolSurface


@dataclass(frozen=True)
class StrippedCapletPoint:
    """Single stripped forward caplet volatility node."""

    expiry: float
    strike: float
    forward: float
    vol: float
    vol_type: RateVolType
    shift: float


def _as_term(maturity: Term | float, index) -> Term:
    if isinstance(maturity, Term):
        return maturity
    adj = ModifiedFollowingConvention(index.calendar)
    days = max(int(round(float(maturity) * 365.0)), 1)
    if abs(float(maturity) - round(float(maturity))) < 1e-6:
        return Term(int(round(float(maturity))), TermUnit.Y, adj)
    months = float(maturity) * 12.0
    if abs(months - round(months)) < 1e-6:
        return Term(int(round(months)), TermUnit.M, adj)
    return Term(days, TermUnit.D, adj)


def _atm_cap_strike(caplets: Sequence[Caplet], market: Market) -> float:
    """Multi-curve par (ATM) strike for a strip of caplets."""
    from ..derivatives.calculator._rate_options import _caplet_forward_and_expiry

    num = 0.0
    den = 0.0
    for c in caplets:
        if c.payment_date <= market.t:
            continue
        df = market.get_df(c.currency, c.payment_date, collateral=c.collateral_index)
        fwd, _ = _caplet_forward_and_expiry(c, market)
        w = c.accrual * df
        num += w * fwd
        den += w
    if den <= 0:
        raise ValueError("Cannot determine ATM cap strike: no unpaid caplets.")
    return float(num / den)


def _build_cap_floor(
    quote: CapFloorVolQuote, market: Market, strike_override: float | None = None
) -> CapFloorOption:
    from ..derivatives.options.cap_floor import cap, floor

    start = market.t
    term = _as_term(quote.maturity, quote.index)
    adj = ModifiedFollowingConvention(quote.index.calendar)
    builder = cap if quote.is_cap else floor
    dummy = builder(
        notional=1.0,
        strike=0.0 if strike_override is None else strike_override,
        start_date=start,
        term=term,
        frequency=quote.frequency,
        adj_convention=adj,
        index=quote.index,
        collateral_index=quote.collateral_index,
        skip_first_period=quote.skip_first_period,
    )
    if strike_override is not None:
        return dummy
    if quote.strike is not None:
        k = float(quote.strike)
    else:
        atm = _atm_cap_strike(dummy.caplets, market)
        k = atm + (0.0 if quote.strike_spread is None else float(quote.strike_spread))
    return builder(
        notional=1.0,
        strike=k,
        start_date=start,
        term=term,
        frequency=quote.frequency,
        adj_convention=adj,
        index=quote.index,
        collateral_index=quote.collateral_index,
        skip_first_period=quote.skip_first_period,
    )


def strip_caplet_vols(
    quotes: Sequence[CapFloorVolQuote],
    market: Market,
    *,
    beta: float = 0.0,
    shift: float | None = None,
    fit_sabr: bool = True,
    anchor_atm: bool = True,
    min_vol: float = 1e-6,
) -> CapFloorVolSurface:
    """Bootstrap forward caplet volatilities from flat cap/floor quotes.

    Quotes are grouped by strike level (absolute strike or ATM offset) and
    sorted by increasing maturity. On each maturity step ``(T_{k-1}, T_k]``,
    the constant forward caplet volatility over the newly added caplets is
    solved via Brent root-finding so that the sum of stripped caplet PVs
    matches the market flat-vol cap/floor PV while enforcing positive
    forward variance.

    Returns a :class:`CapFloorVolSurface` ready to attach to :class:`Market`.
    """
    from ..derivatives.calculator._rate_options import (
        _caplet_forward_and_expiry,
        get_caplet_mtm,
    )
    from .rate_vol_surface import CapFloorVolSurface

    if not quotes:
        raise ValueError("strip_caplet_vols requires at least one CapFloorVolQuote.")
    index = quotes[0].index
    vol_type = quotes[0].vol_type
    eff_shift = quotes[0].shift if shift is None else float(shift)
    for q in quotes:
        if q.index != index:
            raise ValueError("All CapFloorVolQuotes must share the same index.")
        if q.vol_type != vol_type:
            raise ValueError("All CapFloorVolQuotes must share the same vol_type.")

    # Group by strike convention (absolute strike vs relative spread).
    groups: dict[tuple[str, float], list[CapFloorVolQuote]] = defaultdict(list)
    for q in quotes:
        if q.strike is not None:
            groups[("abs", round(float(q.strike), 10))].append(q)
        else:
            sp = 0.0 if q.strike_spread is None else float(q.strike_spread)
            groups[("rel", round(sp, 10))].append(q)

    points_by_expiry: dict[float, list[StrippedCapletPoint]] = defaultdict(list)

    for (kind, _), grp in groups.items():
        grp_sorted = sorted(grp, key=lambda q: q.maturity_years)
        known_vols: dict[tuple, float] = {}  # (start_date, end_date) -> vol
        prev_var_end = 0.0
        prev_exp_end = 0.0

        for q in grp_sorted:
            inst = _build_cap_floor(q, market)
            strike = inst.caplets[0].strike
            target_pv = sum(
                get_caplet_mtm(
                    c,
                    market,
                    inst.currency,
                    vol=q.vol,
                    vol_type=vol_type,
                    shift=eff_shift,
                )
                for c in inst.caplets
            )

            known_pv = 0.0
            new_caplets: list[Caplet] = []
            for c in inst.caplets:
                key = (c.start_date, c.end_date)
                if key in known_vols:
                    known_pv += get_caplet_mtm(
                        c,
                        market,
                        inst.currency,
                        vol=known_vols[key],
                        vol_type=vol_type,
                        shift=eff_shift,
                    )
                else:
                    new_caplets.append(c)

            if not new_caplets:
                continue

            rem_pv = target_pv - known_pv

            def residual(sig: float) -> float:
                pv = sum(
                    get_caplet_mtm(
                        c,
                        market,
                        inst.currency,
                        vol=sig,
                        vol_type=vol_type,
                        shift=eff_shift,
                    )
                    for c in new_caplets
                )
                return pv - rem_pv

            hi = max(q.vol * 5.0, 0.25 if vol_type == RateVolType.NORMAL else 5.0)
            f_lo = residual(min_vol)
            f_hi = residual(hi)
            if f_lo >= 0.0:
                # Forward variance floor safeguard when quote term structure is too steep.
                solved_vol = min_vol
            elif f_hi <= 0.0:
                hi *= 4.0
                solved_vol = (
                    brentq(residual, min_vol, hi, xtol=1e-10, maxiter=100)
                    if residual(hi) > 0.0
                    else q.vol
                )
            else:
                solved_vol = float(
                    brentq(residual, min_vol, hi, xtol=1e-10, maxiter=100)
                )

            # Positive forward variance check on the bucket end expiry.
            last_fwd, last_exp = _caplet_forward_and_expiry(new_caplets[-1], market)
            if last_exp > prev_exp_end and solved_vol**2 * last_exp < prev_var_end:
                solved_vol = max(solved_vol, float(np.sqrt(prev_var_end / last_exp)))
            prev_exp_end = max(prev_exp_end, last_exp)
            prev_var_end = max(prev_var_end, solved_vol**2 * last_exp)

            for c in new_caplets:
                key = (c.start_date, c.end_date)
                known_vols[key] = solved_vol
                fwd, eff_exp = _caplet_forward_and_expiry(c, market)
                if eff_exp <= 0.0:
                    continue
                exp_key = round(eff_exp, 6)
                points_by_expiry[exp_key].append(
                    StrippedCapletPoint(
                        expiry=eff_exp,
                        strike=strike,
                        forward=fwd,
                        vol=solved_vol,
                        vol_type=vol_type,
                        shift=eff_shift,
                    )
                )

    return CapFloorVolSurface.from_stripped_points(
        as_of=market.t,
        index=index,
        points_by_expiry=points_by_expiry,
        vol_type=vol_type,
        shift=eff_shift,
        beta=beta,
        fit_sabr=fit_sabr,
        anchor_atm=anchor_atm,
    )
