"""Multi-curve Bachelier / Shifted-Black pricing and Greeks for rate options."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from ...market.index import TermRateIndex
from ...models.sabr import (
    RateVolType,
    bachelier_greeks,
    bachelier_implied_vol,
    shifted_black_greeks,
    shifted_black_implied_vol,
)
from ...rates import DAY_BASE
from ..options.cap_floor import CapFloorOption, Caplet, Collar
from ..options.swaption import Swaption, SwaptionSettlement

if TYPE_CHECKING:
    from ...market import Market
    from ...market.currencies import Currency


@dataclass(frozen=True)
class RateOptionGreeks:
    mtm: float
    delta: float
    dv01: float
    gamma: float
    vega: float
    theta: float
    forward: float | None = None
    implied_vol: float | None = None
    vol_type: RateVolType | None = None


def _caplet_forward_and_expiry(caplet: Caplet, market: Market) -> tuple[float, float]:
    """Return (projected_or_realised_rate, effective_vol_expiry_years)."""
    t = market.t
    index = caplet.index
    alpha = caplet.accrual
    if isinstance(index, TermRateIndex):
        if caplet.fixing_date <= t:
            rate = market.get_index(index.name).get_rate(caplet.fixing_date).rate
            return float(rate), 0.0
        proj = market.get_index_curve(index)
        start = index.calendar.add_business_days(caplet.fixing_date, index.spot_lag)
        end = index.get_maturity(start)
        fwd = proj.get_forward_rate(start, end, index.rate_convention).rate
        expiry = max((caplet.fixing_date - t).days / DAY_BASE, 0.0)
        return float(fwd), expiry

    # Overnight in-arrears (SOFR, ICP) or generic overnight index:
    if caplet.end_date <= t:
        acc = market.get_index(index.name).get_accrued_interest(
            1.0, caplet.start_date, caplet.end_date
        )
        return float(acc / alpha), 0.0

    if caplet.start_date < t:
        real_acc = market.get_index(index.name).get_accrued_interest(
            1.0, caplet.start_date, t
        )
        proj_acc = market.get_accrual(index, t, caplet.end_date)
        total_acc = (1.0 + real_acc) * (1.0 + proj_acc) - 1.0
        # Remaining variance during an in-arrears accrual period scales by 1/3.
        rem = (caplet.end_date - t).days / DAY_BASE
        return float(total_acc / alpha), max(rem / 3.0, 0.0)

    proj_acc = market.get_accrual(index, caplet.start_date, caplet.end_date)
    ts = (caplet.start_date - t).days / DAY_BASE
    te = (caplet.end_date - t).days / DAY_BASE
    # Backward-looking overnight caplet variance accrues through end_date: T_s + (T_e - T_s)/3.
    eff_expiry = max(ts + (te - ts) / 3.0, 0.0)
    return float(proj_acc / alpha), eff_expiry


def _resolve_caplet_vol(
    caplet: Caplet,
    market: Market,
    expiry: float,
    forward: float,
    vol: float | None,
    vol_type: RateVolType | str | None,
    shift: float | None,
) -> tuple[float, RateVolType, float]:
    if vol is not None:
        vt = RateVolType.NORMAL if vol_type is None else RateVolType(vol_type)
        return float(vol), vt, 0.0 if shift is None else float(shift)
    surface = market.get_cap_floor_vol_surface(caplet.index)
    vt = surface.vol_type if vol_type is None else RateVolType(vol_type)
    sh = surface.shift if shift is None else float(shift)
    v = float(
        surface.get_caplet_vol(expiry, caplet.strike, forward=forward, vol_type=vt)
    )
    return v, vt, sh


def get_caplet_greeks(
    caplet: Caplet,
    market: Market,
    currency: Currency | None = None,
    *,
    vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> RateOptionGreeks:
    """Multi-curve caplet/floorlet MTM and Greeks (Bachelier or Shifted Black)."""
    rep_ccy = caplet.currency if currency is None else currency
    if caplet.payment_date <= market.t:
        return RateOptionGreeks(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    df = market.get_df(
        caplet.currency, caplet.payment_date, collateral=caplet.collateral_index
    )
    alpha = caplet.accrual
    scale = caplet.sign * caplet.notional * alpha * df
    fwd, eff_expiry = _caplet_forward_and_expiry(caplet, market)

    if eff_expiry <= 0.0:
        intrinsic = max(caplet.option_sign * (fwd - caplet.strike), 0.0)
        mtm = scale * intrinsic
        delta = scale * (caplet.option_sign if intrinsic > 0 else 0.0)
        fx = (
            1.0
            if rep_ccy == caplet.currency
            else market.convert_value_currency(1.0, caplet.currency, rep_ccy)
        )
        return RateOptionGreeks(
            mtm=float(mtm * fx),
            delta=float(delta * fx),
            dv01=float(delta * 1e-4 * fx),
            gamma=0.0,
            vega=0.0,
            theta=0.0,
            forward=fwd,
            implied_vol=0.0,
            vol_type=RateVolType.NORMAL if vol_type is None else RateVolType(vol_type),
        )

    sigma, vt, sh = _resolve_caplet_vol(
        caplet, market, eff_expiry, fwd, vol, vol_type, shift
    )
    if vt == RateVolType.NORMAL:
        px, d, g, v, th = bachelier_greeks(
            fwd, caplet.strike, eff_expiry, sigma, caplet.is_cap
        )
        vega_unit = 1e-4  # per 1 bp normal vol
    else:
        px, d, g, v, th = shifted_black_greeks(
            fwd, caplet.strike, eff_expiry, sigma, caplet.is_cap, sh
        )
        vega_unit = 0.01  # per 1% Black vol

    fx = (
        1.0
        if rep_ccy == caplet.currency
        else market.convert_value_currency(1.0, caplet.currency, rep_ccy)
    )
    mtm = scale * px * fx
    delta = scale * d * fx
    gamma = abs(scale) * g * fx * (1 if caplet.is_buy else -1)
    vega = scale * v * vega_unit * fx
    theta = scale * th / DAY_BASE * fx
    return RateOptionGreeks(
        mtm=float(mtm),
        delta=float(delta),
        dv01=float(delta * 1e-4),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        forward=fwd,
        implied_vol=sigma,
        vol_type=vt,
    )


def get_caplet_mtm(
    caplet: Caplet,
    market: Market,
    currency: Currency | None = None,
    *,
    vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> float:
    return get_caplet_greeks(
        caplet, market, currency, vol=vol, vol_type=vol_type, shift=shift
    ).mtm


def get_cap_floor_greeks(
    instrument: CapFloorOption,
    market: Market,
    currency: Currency | None = None,
    *,
    vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> RateOptionGreeks:
    parts = [
        get_caplet_greeks(c, market, currency, vol=vol, vol_type=vol_type, shift=shift)
        for c in instrument.caplets
    ]
    return RateOptionGreeks(
        mtm=float(math.fsum(p.mtm for p in parts)),
        delta=float(math.fsum(p.delta for p in parts)),
        dv01=float(math.fsum(p.dv01 for p in parts)),
        gamma=float(math.fsum(p.gamma for p in parts)),
        vega=float(math.fsum(p.vega for p in parts)),
        theta=float(math.fsum(p.theta for p in parts)),
    )


def get_cap_floor_mtm(
    instrument: CapFloorOption,
    market: Market,
    currency: Currency | None = None,
    *,
    vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> float:
    return get_cap_floor_greeks(
        instrument, market, currency, vol=vol, vol_type=vol_type, shift=shift
    ).mtm


def get_collar_mtm(
    instrument: Collar,
    market: Market,
    currency: Currency | None = None,
    *,
    cap_vol: float | None = None,
    floor_vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> float:
    return get_cap_floor_mtm(
        instrument.cap, market, currency, vol=cap_vol, vol_type=vol_type, shift=shift
    ) + get_cap_floor_mtm(
        instrument.floor,
        market,
        currency,
        vol=floor_vol,
        vol_type=vol_type,
        shift=shift,
    )


def _swaption_annuity_and_par(
    swaption: Swaption, market: Market
) -> tuple[float, float]:
    """Multi-curve swap annuity (per unit notional) and forward par swap rate."""
    fix_leg = swaption.fixed_leg
    flt_leg = swaption.floating_leg
    ccy = swaption.currency
    coll = swaption.collateral_index
    notional = swaption.notional

    fix_dfs = market.get_dfs(ccy, fix_leg.payment_dates, collateral=coll)
    accruals = np.array(
        [
            c.rate.rate_convention.get_time_fraction(c.start_date, c.end_date)
            for c in fix_leg.coupons
        ],
        float,
    )
    annuity = float(np.dot(accruals * (fix_leg.residuals / notional), fix_dfs))

    flt_dfs = market.get_dfs(ccy, flt_leg.payment_dates, collateral=coll)
    proj = market.get_index_curve(swaption.index)
    # Project floating coupon interest (excluding final principal amortization).
    if isinstance(swaption.index, TermRateIndex):
        cal = swaption.index.calendar
        flt_interest = []
        for i, c in enumerate(flt_leg.coupons):
            s = cal.add_business_days(c.fixing_date, swaption.index.spot_lag)
            e = swaption.index.get_maturity(s)
            r = proj.get_forward_rate(s, e, swaption.index.rate_convention)
            flt_interest.append(
                r.get_accrued_interest(flt_leg.residuals[i], c.start_date, c.end_date)
            )
        flt_pv = float(np.dot(flt_interest, flt_dfs)) / notional
    else:
        accruals_flt = proj.get_dfs_fwds(flt_leg.start_dates, flt_leg.end_dates)
        flt_interest = flt_leg.residuals * (1.0 / accruals_flt - 1.0)
        flt_pv = float(np.dot(flt_interest, flt_dfs)) / notional

    par_rate = flt_pv / annuity
    if swaption.settlement_type == SwaptionSettlement.CASH_PAR_YIELD:
        n = len(accruals)
        avg_alpha = float(np.mean(accruals))
        df_start = market.get_df(ccy, swaption.swap_start_date, collateral=coll)
        if abs(par_rate) < 1e-10:
            cash_annuity = n * avg_alpha * df_start
        else:
            cash_annuity = (
                df_start * (1.0 - (1.0 + par_rate * avg_alpha) ** (-n)) / par_rate
            )
        return float(cash_annuity), float(par_rate)
    return annuity, float(par_rate)


def get_swaption_greeks(
    swaption: Swaption,
    market: Market,
    currency: Currency | None = None,
    *,
    vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> RateOptionGreeks:
    """Multi-curve European swaption MTM and Greeks (Bachelier or Shifted Black)."""
    rep_ccy = swaption.currency if currency is None else currency
    if swaption.expiry_date < market.t:
        return RateOptionGreeks(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    annuity, par_rate = _swaption_annuity_and_par(swaption, market)
    scale = swaption.sign * swaption.notional * annuity
    fx = (
        1.0
        if rep_ccy == swaption.currency
        else market.convert_value_currency(1.0, swaption.currency, rep_ccy)
    )

    expiry = (swaption.expiry_date - market.t).days / DAY_BASE
    if expiry <= 0.0:
        opt_sign = 1.0 if swaption.payer else -1.0
        intrinsic = max(opt_sign * (par_rate - swaption.strike), 0.0)
        mtm = scale * intrinsic * fx
        delta = scale * (opt_sign if intrinsic > 0 else 0.0) * fx
        return RateOptionGreeks(
            mtm=float(mtm),
            delta=float(delta),
            dv01=float(delta * 1e-4),
            gamma=0.0,
            vega=0.0,
            theta=0.0,
            forward=par_rate,
            implied_vol=0.0,
            vol_type=RateVolType.NORMAL if vol_type is None else RateVolType(vol_type),
        )

    if vol is None:
        cube = market.get_swaption_vol_cube(swaption.index)
        swap_tenor = (swaption.swap_maturity - swaption.swap_start_date).days / DAY_BASE
        vt = cube.vol_type if vol_type is None else RateVolType(vol_type)
        sh = cube.shift if shift is None else float(shift)
        sigma = float(
            cube.get_vol(expiry, swap_tenor, swaption.strike, par_rate, vol_type=vt)
        )
    else:
        vt = RateVolType.NORMAL if vol_type is None else RateVolType(vol_type)
        sh = 0.0 if shift is None else float(shift)
        sigma = float(vol)

    if vt == RateVolType.NORMAL:
        px, d, g, v, th = bachelier_greeks(
            par_rate, swaption.strike, expiry, sigma, swaption.payer
        )
        vega_unit = 1e-4
    else:
        px, d, g, v, th = shifted_black_greeks(
            par_rate, swaption.strike, expiry, sigma, swaption.payer, sh
        )
        vega_unit = 0.01

    mtm = scale * px * fx
    delta = scale * d * fx
    gamma = abs(scale) * g * fx * (1 if swaption.is_buy else -1)
    vega = scale * v * vega_unit * fx
    theta = scale * th / DAY_BASE * fx
    return RateOptionGreeks(
        mtm=float(mtm),
        delta=float(delta),
        dv01=float(delta * 1e-4),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        forward=par_rate,
        implied_vol=sigma,
        vol_type=vt,
    )


def get_swaption_mtm(
    swaption: Swaption,
    market: Market,
    currency: Currency | None = None,
    *,
    vol: float | None = None,
    vol_type: RateVolType | str | None = None,
    shift: float | None = None,
) -> float:
    return get_swaption_greeks(
        swaption, market, currency, vol=vol, vol_type=vol_type, shift=shift
    ).mtm


def implied_normal_vol(
    price_per_annuity: float,
    forward: float,
    strike: float,
    expiry: float,
    is_call: bool = True,
) -> float:
    """Implied Bachelier (Normal) volatility from undiscounted price."""
    return bachelier_implied_vol(price_per_annuity, forward, strike, expiry, is_call)


def implied_black_vol(
    price_per_annuity: float,
    forward: float,
    strike: float,
    expiry: float,
    is_call: bool = True,
    shift: float = 0.0,
) -> float:
    """Implied Shifted-Black volatility from undiscounted price."""
    return shifted_black_implied_vol(
        price_per_annuity, forward, strike, expiry, is_call, shift
    )
