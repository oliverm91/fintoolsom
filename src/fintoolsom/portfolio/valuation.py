"""Vectorized scenario valuation. All monetary arrays are in reporting units."""

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
import math
from dateutil.relativedelta import relativedelta
import numpy as np
from scipy.special import ndtr

from ..derivatives import (
    Calculator,
    Forward,
    NDF,
    Option,
    Caplet,
    CapFloorOption,
    Collar,
    Swaption,
    SwaptionSettlement,
)
from ..derivatives.swaps import Swap, FixedLeg, TermRateLeg
from ..market import Currency, CurrencyPair, TermRateIndex
from ..models import CIR, RateVolType
from ..rates import DAY_BASE
from ..simulation.model_set import UFCLP
from ..simulation.grid import contract_dates
from .positions import BondPosition

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _vec_bachelier(fwd, strike, expiry, vol, is_call):
    sign = 1.0 if is_call else -1.0
    fwd = np.asarray(fwd, float)
    vol = np.asarray(vol, float)
    std = vol * math.sqrt(expiry)
    intrinsic = np.maximum(sign * (fwd - strike), 0.0)
    pos = std > 0.0
    d = np.divide(sign * (fwd - strike), std, out=np.zeros_like(fwd), where=pos)
    px = std * (d * ndtr(d) + _INV_SQRT_2PI * np.exp(-0.5 * d * d))
    return np.where(pos, px, intrinsic)


def _vec_shifted_black(fwd, strike, expiry, vol, is_call, shift):
    sign = 1.0 if is_call else -1.0
    f_s = np.asarray(fwd, float) + shift
    k_s = float(strike) + shift
    vol = np.asarray(vol, float)
    std = vol * math.sqrt(expiry)
    intrinsic = np.maximum(sign * (f_s - k_s), 0.0)
    pos = (std > 0.0) & (f_s > 0.0)
    d1 = (
        np.divide(
            np.log(np.maximum(f_s, 1e-30) / k_s), std, out=np.zeros_like(f_s), where=pos
        )
        + 0.5 * std
    )
    d2 = d1 - std
    px = sign * (f_s * ndtr(sign * d1) - k_s * ndtr(sign * d2))
    return np.where(pos, px, intrinsic)


@dataclass
class ScenarioValuation:
    """MTM and settled flow axes are (date, path, trade or group).
    Cash and discounts have axes (date, path). Row zero is the opening close.
    """

    dates: tuple[date, ...]
    ids: tuple[str, ...]
    currency: Currency
    measure: str
    mtm: np.ndarray
    flows: np.ndarray
    cash: np.ndarray
    discounts: np.ndarray
    cash_discounts: np.ndarray | None = None
    # One clean discounting reference per ungrouped trade. None as a field
    # means unknown, while a None entry is the market funding basis.
    collateral_indices: tuple | None = None

    def __post_init__(self):
        if self.cash_discounts is None:
            self.cash_discounts = self.discounts
        if (
            self.mtm.ndim != 3
            or self.flows.shape != self.mtm.shape
            or self.cash.shape != self.mtm.shape[:2]
            or self.discounts.shape != self.cash.shape
            or self.cash_discounts.shape != self.cash.shape
            or len(self.dates) != len(self.mtm)
            or len(self.ids) != self.mtm.shape[2]
            or len(set(self.ids)) != len(self.ids)
            or (
                self.collateral_indices is not None
                and len(self.collateral_indices) != len(self.ids)
            )
            or self.measure not in ("P", "Q")
        ):
            raise ValueError("Inconsistent valuation axes or measure")

    @property
    def open_mtm(self):
        return self.mtm.sum(axis=2)

    @property
    def wealth(self):
        return self.open_mtm + self.cash

    @property
    def pnl(self):
        return self.wealth - self.wealth[0]

    def select(self, dates, ids=None):
        """Subset marks for reporting. Aggregate intervening payments at each cut."""
        dates = tuple(dates)
        ids = self.ids if ids is None else tuple(ids)
        if (
            not dates
            or dates[0] != self.dates[0]
            or any(a >= b for a, b in zip(dates, dates[1:]))
        ):
            raise ValueError("Select increasing dates from the opening close")
        rows = [self.dates.index(d) for d in dates]
        columns = [self.ids.index(k) for k in ids]
        n_rows, n_paths, n_cols = len(rows), self.mtm.shape[1], len(columns)
        df = self.cash_discounts[rows]
        mtm = np.empty((n_rows, n_paths, n_cols), dtype=self.mtm.dtype)
        flows = np.empty((n_rows, n_paths, n_cols), dtype=self.flows.dtype)
        wealth_sum = np.zeros((n_rows, n_paths), dtype=float)
        for out_c, col in enumerate(columns):
            mtm[:, :, out_c] = self.mtm[rows, :, col]
            w_col = np.cumsum(self.flows[:, :, col] * self.cash_discounts, axis=0)[rows]
            wealth_sum += w_col
            flows[:, :, out_c] = np.diff(w_col, axis=0, prepend=0.0) / df
        return ScenarioValuation(
            dates,
            ids,
            self.currency,
            self.measure,
            mtm,
            flows,
            wealth_sum / df,
            self.discounts[rows],
            df,
            None
            if self.collateral_indices is None
            else tuple(self.collateral_indices[c] for c in columns),
        )

    def values(self, ids):
        indices = [self.ids.index(k) for k in ids]
        return self.mtm[:, :, indices]


class _Slice:
    """A pricing date with shared conditional bond prices across all trades."""

    def __init__(self, sim, day, currency, fx_policy="forward_variance"):
        self.fx_policy = fx_policy
        self.sim, self.day, self.currency = sim, day, currency
        self.dyn = sim._dynamics
        self.market = sim.initial_market
        self.as_of = self.market.t
        self.cache = {}
        self._markets = None
        self._cap_surfaces = {}
        self._swaption_cubes = {}
        self._fx_surfaces = {}

    def _aged_cap_surface(self, index):
        surf = self._cap_surfaces.get(index)
        if surf is None:
            orig = self.market.get_cap_floor_vol_surface(index)
            elapsed = (self.day - self.as_of).days
            surf = orig.get_aged_surface(elapsed) if elapsed > 0 else orig
            self._cap_surfaces[index] = surf
        return surf

    def _aged_swaption_cube(self, index):
        cube = self._swaption_cubes.get(index)
        if cube is None:
            orig = self.market.get_swaption_vol_cube(index)
            elapsed = (self.day - self.as_of).days
            cube = orig.get_aged_cube(elapsed) if elapsed > 0 else orig
            self._swaption_cubes[index] = cube
        return cube

    def caplet(self, t):
        if t.payment_date < self.day:
            return 0.0, 0.0
        idx = t.index
        alpha = t.accrual
        if isinstance(idx, TermRateIndex):
            if t.fixing_date <= self.day:
                if t.fixing_date <= self.as_of:
                    fwd = np.full(
                        self.sim.n_paths,
                        float(
                            self.market.get_index(idx.name).get_rate(t.fixing_date).rate
                        ),
                    )
                else:
                    s = idx.calendar.add_business_days(t.fixing_date, idx.spot_lag)
                    e = idx.get_maturity(s)
                    df_fwd = self.df(idx, e, t.fixing_date) / self.df(
                        idx, s, t.fixing_date
                    )
                    fwd = np.asarray(
                        idx.rate_convention.get_rate_from_df(df_fwd, s, e), float
                    )
                eff_exp = 0.0
            else:
                s = idx.calendar.add_business_days(t.fixing_date, idx.spot_lag)
                e = idx.get_maturity(s)
                df_fwd = self.df(idx, e) / self.df(idx, s)
                fwd = np.asarray(
                    idx.rate_convention.get_rate_from_df(df_fwd, s, e), float
                )
                eff_exp = max((t.fixing_date - self.day).days / DAY_BASE, 0.0)
        else:
            s, e = t.start_date, t.end_date
            real = 1.0
            if s < self.as_of:
                real = real + self.market.get_index(idx.name).get_accrued_interest(
                    1.0, s, min(e, self.as_of)
                )
                s = self.as_of
            if s < self.day and s < e:
                start_df = 1.0 if s == self.as_of else self.sim.discounts[idx][s]
                real = real * start_df / self.sim.discounts[idx][min(self.day, e)]
            if e > self.day:
                real = real * self.df(idx, max(s, self.day)) / self.df(idx, e)
            fwd = np.broadcast_to((real - 1.0) / alpha, (self.sim.n_paths,)).astype(
                float, copy=False
            )
            if e <= self.day:
                eff_exp = 0.0
            elif t.start_date < self.day:
                eff_exp = max((e - self.day).days / (3.0 * DAY_BASE), 0.0)
            else:
                ts = (t.start_date - self.day).days / DAY_BASE
                te = (e - self.day).days / DAY_BASE
                eff_exp = max(ts + (te - ts) / 3.0, 0.0)

        conv = self.convert(t.currency)
        if t.payment_date == self.day:
            payoff = (
                conv
                * t.sign
                * t.notional
                * alpha
                * np.maximum(t.option_sign * (fwd - t.strike), 0.0)
            )
            return 0.0, payoff

        df_pay = self.discount(t.currency, t.payment_date, t.collateral_index)
        scale = conv * t.sign * t.notional * alpha * df_pay
        if eff_exp <= 0.0:
            return scale * np.maximum(t.option_sign * (fwd - t.strike), 0.0), 0.0
        surf = self._aged_cap_surface(idx)
        sigma = surf.get_caplet_vol(
            eff_exp, t.strike, forward=fwd, vol_type=surf.vol_type
        )
        if surf.vol_type == RateVolType.NORMAL:
            px = _vec_bachelier(fwd, t.strike, eff_exp, sigma, t.is_cap)
        else:
            px = _vec_shifted_black(fwd, t.strike, eff_exp, sigma, t.is_cap, surf.shift)
        return scale * px, 0.0

    def swaption(self, t):
        if t.expiry_date <= self.day:
            if t.settlement_type == SwaptionSettlement.PHYSICAL:
                decision = (
                    self
                    if self.day == t.expiry_date
                    else _Slice(self.sim, t.expiry_date, self.currency)
                )
                mask = decision.swap(t.swap)[0] > 0
                pv, flow = self.swap(t.swap)
                return t.sign * pv * mask, t.sign * flow * mask
            if t.expiry_date < self.day:
                return 0.0, 0.0

        fix_leg = t.fixed_leg
        flt_leg = t.floating_leg
        ccy = t.currency
        coll = t.collateral_index
        notional = t.notional
        accruals = np.array(
            [
                c.rate.rate_convention.get_time_fraction(c.start_date, c.end_date)
                for c in fix_leg.coupons
            ],
            float,
        )
        annuity = np.zeros(self.sim.n_paths, dtype=float)
        for alpha_i, res_i, pay_d in zip(
            accruals, fix_leg.residuals, fix_leg.payment_dates
        ):
            annuity = annuity + (alpha_i * res_i / notional) * self.discount(
                ccy, pay_d, coll
            )

        flt_pv = np.zeros(self.sim.n_paths, dtype=float)
        idx = t.index
        if isinstance(idx, TermRateIndex):
            for res_i, c, pay_d in zip(
                flt_leg.residuals, flt_leg.coupons, flt_leg.payment_dates
            ):
                s = idx.calendar.add_business_days(c.fixing_date, idx.spot_lag)
                e = idx.get_maturity(s)
                df_fwd = self.df(idx, e) / self.df(idx, s)
                rate = idx.rate_convention.get_rate_from_df(df_fwd, s, e)
                tf = idx.rate_convention.get_time_fraction(c.start_date, c.end_date)
                flt_pv = flt_pv + (res_i * rate * tf / notional) * self.discount(
                    ccy, pay_d, coll
                )
        else:
            for res_i, s_d, e_d, pay_d in zip(
                flt_leg.residuals,
                flt_leg.start_dates,
                flt_leg.end_dates,
                flt_leg.payment_dates,
            ):
                acc_i = self.df(idx, s_d) / self.df(idx, e_d) - 1.0
                flt_pv = flt_pv + (res_i * acc_i / notional) * self.discount(
                    ccy, pay_d, coll
                )

        par_rate = flt_pv / annuity
        if t.settlement_type == SwaptionSettlement.CASH_PAR_YIELD:
            n_c = len(accruals)
            avg_alpha = float(np.mean(accruals))
            df_start = self.discount(ccy, t.swap_start_date, coll)
            small = np.abs(par_rate) < 1e-10
            safe_r = np.where(small, 1.0, par_rate)
            annuity = np.where(
                small,
                n_c * avg_alpha * df_start,
                df_start * (1.0 - (1.0 + safe_r * avg_alpha) ** (-n_c)) / safe_r,
            )

        scale = t.sign * notional * annuity * self.convert(ccy)
        expiry = (t.expiry_date - self.day).days / DAY_BASE
        if expiry <= 0.0:
            opt_sign = 1.0 if t.payer else -1.0
            return 0.0, scale * np.maximum(opt_sign * (par_rate - t.strike), 0.0)

        cube = self._aged_swaption_cube(idx)
        swap_tenor = (t.swap_maturity - t.swap_start_date).days / DAY_BASE
        sigma = cube.get_vol(
            expiry, swap_tenor, t.strike, par_rate, vol_type=cube.vol_type
        )
        if cube.vol_type == RateVolType.NORMAL:
            px = _vec_bachelier(par_rate, t.strike, expiry, sigma, t.payer)
        else:
            px = _vec_shifted_black(
                par_rate, t.strike, expiry, sigma, t.payer, cube.shift
            )
        return scale * px, 0.0

    def fx_option(self, t):
        if t.maturity < self.day:
            return 0.0, 0.0
        cp = t.currency_pair
        base, quote = cp.base_currency, cp.quote_currency
        spot = self.spot(base) / self.spot(quote)
        conv = self.convert(quote)
        if t.maturity == self.day:
            payoff = t.notional * np.maximum(t._sign * (spot - t.strike), 0.0) * conv
            return 0.0, payoff

        if self.fx_policy not in ("forward_variance", "sticky_delta"):
            value = np.array(
                [Calculator.valuate(t, m, self.currency) for m in self.markets()]
            )
            return value, 0.0

        orig_surf = self.market.get_volatility_surface(cp)
        rem_days = (t.maturity - self.day).days
        yf = rem_days / DAY_BASE
        df_r = self.df(quote, t.maturity)
        df_q = self.df(base, t.maturity)
        fwd = spot * df_q / df_r
        log_m = np.log(t.strike / fwd)

        # When foreign curve is deterministic or smile is flat across deltas,
        # the rolled surface is identical across all paths.
        base_cd = self.dyn.curves.get(base)
        flat_smile = bool(np.allclose(orig_surf.vols, orig_surf.vols[:, :1]))
        if base_cd is None or not base_cd.indices or flat_smile:
            surf = self._fx_surfaces.get(cp)
            if surf is None:
                if self.fx_policy == "forward_variance":
                    elapsed = (self.day - self.as_of).days
                    f_curve = self.market.get_discount_curve(base).get_aged_curve(
                        self.day
                    )
                    surf = orig_surf.get_aged_surface(elapsed, f_curve)
                else:
                    surf = orig_surf
                self._fx_surfaces[cp] = surf
            vol = np.asarray(surf.get_volatility(log_m, rem_days), float)
        else:
            # Stochastic foreign curve with non-flat smile: build only the
            # lightweight aged surface per path without full Market deepcopy.
            elapsed = (self.day - self.as_of).days
            vols = np.empty(self.sim.n_paths, dtype=float)
            base_init = self.market.curves[base]
            for p_idx in range(self.sim.n_paths):
                f_curve = base_cd.curve_at(
                    base_init, self.day, self.sim.states[self.day][p_idx]
                )
                surf = (
                    orig_surf.get_aged_surface(elapsed, f_curve)
                    if self.fx_policy == "forward_variance"
                    else orig_surf
                )
                vols[p_idx] = float(surf.get_volatility(float(log_m[p_idx]), rem_days))
            vol = vols

        std = vol * math.sqrt(yf)
        d1 = (np.log(spot / t.strike) + np.log(df_q / df_r) + 0.5 * std * std) / std
        d2 = d1 - std
        s = float(t._sign)
        mtm = (
            s
            * t.notional
            * (spot * df_q * ndtr(s * d1) - t.strike * df_r * ndtr(s * d2))
        )
        return mtm * conv, 0.0

    def markets(self):
        if self._markets is None:
            self._markets = [
                self.sim.get_market(self.day, i, fx_policy=self.fx_policy)
                for i in range(self.sim.n_paths)
            ]
        return self._markets

    def prefetch(self, dates):
        """Build each conditional zero strip in one call for this path block."""
        targets = [d for d in dates if d > self.day]
        if not targets:
            return
        t = (self.day - self.as_of).days / 365
        times = np.array([(d - self.as_of).days / 365 for d in targets])
        for key, cd in self.dyn.curves.items():
            if not cd.indices or isinstance(cd.model, CIR):
                continue
            x = self.sim.states[self.day][:, cd.indices] * cd.signs
            if (
                np.max(times)
                > (self.market.curves[key].last_date - self.as_of).days / 365
            ):
                continue
            # Limit scratch space for many cash flow dates; store contiguous (N,) rows.
            for start in range(0, len(times), 128):
                strip = np.ascontiguousarray(
                    cd.model.bond_price(
                        t, times[None, start : start + 128], x[:, None, :]
                    ).T
                )
                for idx_t, d in enumerate(targets[start : start + 128]):
                    self.cache[key, self.day, d] = strip[idx_t]

    def df(self, key, end, day=None):
        day = day or self.day
        if day == end:
            return 1.0
        if day > end:
            raise ValueError("Discounting to a past date")
        if key == self.dyn.funding.currency:
            key = self.dyn.funding
        ref = (key, day, end)
        if ref in self.cache:
            return self.cache[ref]
        if day == self.as_of:
            val = self.market.curves[key].get_df(end)
        elif key == Currency.CLF and self.dyn.uf:
            val = self.uf_df(day, end)
        else:
            overlay = self.dyn.overlays.get(key)
            cd = overlay[1] if overlay else self.dyn.curves[key]
            x = self.sim.states[day][:, cd.indices] * cd.signs
            if isinstance(cd.model, CIR):
                x = x[:, 0]
            val = cd.model.bond_price(
                (day - self.as_of).days / 365, (end - self.as_of).days / 365, x
            )
            if overlay:
                node = overlay[0]
                val = self.df(node.base_curve, end, day) * val**node.transformation.sign
        self.cache[ref] = val
        return val

    def uf_level(self, d):
        uf = self.dyn.uf
        if d <= uf.anchor:
            return self.market.get_fx_rate(d, UFCLP).value
        left = uf.anchor
        base = self.market.get_fx_rate(left, UFCLP).value
        for pub, right in uf.releases.items():
            if d <= right:
                w = (d - left).days / (right - left).days
                return np.round(base * (uf.levels[pub] / base) ** w, 2)
            left, base = right, uf.levels[pub]
        raise ValueError("Missing CPI publication for UF level")

    def uf_df(self, day, end):
        uf = self.dyn.uf
        known = max([uf.anchor] + [r for pub, r in uf.releases.items() if pub <= day])

        def pillar(d):
            ref = (Currency.CLF, day, d)
            if ref in self.cache:
                return self.cache[ref]
            if d <= known:
                level = self.uf_level(d)
            else:
                x = self.sim.states[day][:, self.dyn.uf_index]
                level = uf._forward(day, [d], x[:, None], uf.offsets[day][:, None])[
                    :, 0
                ]
            self.cache[ref] = (
                self.df(self.dyn.funding, d, day) * level / self.uf_level(day)
            )
            return self.cache[ref]

        if end <= known:
            return pillar(end)
        left = end.replace(day=9)
        if left > end:
            left -= relativedelta(months=1)
        right = left + relativedelta(months=1)
        a = pillar(left)
        return (
            a
            if end == left
            else a * (pillar(right) / a) ** ((end - left).days / (right - left).days)
        )

    def discount(self, currency, day, collateral):
        if collateral is None:
            return self.df(currency, day)
        if currency == collateral.currency:
            return self.df(collateral, day)
        return (
            self.df(currency, day)
            * self.df(collateral, day)
            / self.df(collateral.currency, day)
        )

    def spot(self, ccy, day=None):
        day = day or self.day
        if ccy == self.dyn.funding.currency:
            return 1.0
        if ccy == Currency.CLF and self.dyn.uf:
            return self.uf_level(day)
        pair = CurrencyPair(ccy, self.dyn.funding.currency)
        if day == self.as_of:
            return self.market.get_cash_fx_rate(pair).value
        if pair in self.sim.cash_fx:
            return self.sim.cash_fx[pair][day]
        raise ValueError(f"Register FX dynamics for {pair}")

    def convert(self, ccy):
        return self.spot(ccy) / self.spot(self.currency)

    def fixing(self, pair, d):
        if d <= self.market.get_fx_known_until(pair):
            return self.market.get_fx_rate(d, pair).value
        if pair == UFCLP and self.dyn.uf and d <= self.day:
            return self.uf_level(d)
        observed = d <= self.day
        day = d if observed else self.day
        settle = pair.get_spot_date(d) if observed else d
        a, b = pair.base_currency, pair.quote_currency
        return (
            self.spot(a, day)
            / self.spot(b, day)
            * self.df(a, settle, day)
            / self.df(b, settle, day)
        )

    def amount(self, leg, j):
        if isinstance(leg, FixedLeg):
            return leg.flows[j]
        idx = leg.index
        s, e = leg.start_dates[j], leg.end_dates[j]
        if isinstance(leg, TermRateLeg):
            fix = leg.fixing_dates[j]
            if fix <= self.as_of:
                rate = self.market.get_index(idx.name).get_rate(fix)
                return (
                    rate.get_accrued_interest(leg.residuals[j], s, e)
                    + leg.fixed_flows[j]
                )
            obs = min(fix, self.day)
            a, b = (
                date.fromordinal(int(x[j]))
                for x in (leg._window_start_ordinals, leg._window_end_ordinals)
            )
            wf = self.df(idx, a, obs) / self.df(idx, b, obs)
            ratio = leg._window_ratios[j]
            interest = wf**ratio - 1 if leg._window_power[j] else (wf - 1) * ratio
        else:
            real = 1.0
            if s < self.as_of:
                real += self.market.get_index(idx.name).get_accrued_interest(
                    1.0, s, min(e, self.as_of)
                )
                s = self.as_of
            if s < self.day and s < e:
                start = 1.0 if s == self.as_of else self.sim.discounts[idx][s]
                real = real * start / self.sim.discounts[idx][min(self.day, e)]
            if e > self.day:
                real = real * self.df(idx, max(s, self.day)) / self.df(idx, e)
            interest = real - 1
        return leg.residuals[j] * interest + leg.fixed_flows[j]

    def _disc_fast(self, ccy, d, collateral, disc_key):
        if disc_key is not None:
            return self.df(disc_key, d)
        return self.discount(ccy, d, collateral)

    def compiled_swap(self, cswap):
        pv = 0.0
        paid = 0.0
        day = self.day
        n_paths = self.sim.n_paths
        coll = cswap.collateral
        for leg_c in cswap.legs:
            ccy = leg_c.settle_ccy
            fx = leg_c.sign * self.convert(ccy)
            leg_pv = 0.0
            leg_paid = 0.0
            if cswap.initial_exchange and leg_c.start_0 >= day:
                v0 = -leg_c.res_0
                if leg_c.start_0 == day:
                    leg_paid = leg_paid + v0
                else:
                    leg_pv = leg_pv + v0 * self._disc_fast(
                        ccy, leg_c.start_0, coll, leg_c.disc_key
                    )

            pay_dates = leg_c.pay_dates
            n_c = len(pay_dates)
            j0 = bisect_left(pay_dates, day) if leg_c.sorted_pays else 0
            if j0 >= n_c:
                if not (isinstance(leg_pv, float) and leg_pv == 0.0):
                    pv = pv + fx * leg_pv
                if not (isinstance(leg_paid, float) and leg_paid == 0.0):
                    paid = paid + fx * leg_paid
                continue

            if leg_c.is_deliverable and leg_c.sorted_pays:
                # Handle payments due today (settled cash).
                j = j0
                while j < n_c and pay_dates[j] == day:
                    amt = (
                        leg_c.flows[j] if leg_c.is_fixed else self.amount(leg_c.leg, j)
                    )
                    leg_paid = leg_paid + amt
                    j += 1

                if j < n_c:
                    if leg_c.is_fixed:
                        if j == n_c - 1:
                            leg_pv = leg_pv + leg_c.flows[j] * self._disc_fast(
                                ccy, pay_dates[j], coll, leg_c.disc_key
                            )
                        else:
                            d_mat = np.empty((n_c - j, n_paths), dtype=float)
                            for k, pd in enumerate(pay_dates[j:]):
                                d_mat[k] = self._disc_fast(
                                    ccy, pd, coll, leg_c.disc_key
                                )
                            leg_pv = leg_pv + (leg_c.flows[j:] @ d_mat)
                    elif not leg_c.is_term and leg_c.ois_telescoping:
                        # Running/started overnight coupons first (at most 1 coupon).
                        while j < n_c and leg_c.start_dates[j] < day:
                            leg_pv = leg_pv + self.amount(leg_c.leg, j) * self.df(
                                leg_c.index, pay_dates[j]
                            )
                            j += 1
                        # Remaining future OIS coupons telescope in O(1)!
                        if j < n_c:
                            res0 = leg_c.res_0
                            df_start = self.df(leg_c.index, leg_c.start_dates[j])
                            if leg_c.bullet_no_spread:
                                leg_pv = leg_pv + res0 * df_start
                            else:
                                df_end = self.df(leg_c.index, leg_c.end_dates[-1])
                                leg_pv = leg_pv + res0 * (df_start - df_end)
                                ff = leg_c.fixed_flows[j:]
                                nz = np.nonzero(ff)[0]
                                if nz.size == 1:
                                    idx_nz = int(nz[0])
                                    leg_pv = leg_pv + ff[idx_nz] * self.df(
                                        leg_c.index, pay_dates[j + idx_nz]
                                    )
                                elif nz.size > 1:
                                    d_mat = np.empty((nz.size, n_paths), dtype=float)
                                    for k, idx_nz in enumerate(nz):
                                        d_mat[k] = self.df(
                                            leg_c.index, pay_dates[j + int(idx_nz)]
                                        )
                                    leg_pv = leg_pv + (ff[nz] @ d_mat)
                    else:
                        for jj in range(j, n_c):
                            amt = self.amount(leg_c.leg, jj)
                            leg_pv = leg_pv + amt * self._disc_fast(
                                ccy, pay_dates[jj], coll, leg_c.disc_key
                            )
            else:
                for jj in range(j0, n_c):
                    pd = pay_dates[jj]
                    if pd < day:
                        continue
                    amt = (
                        leg_c.flows[jj]
                        if leg_c.is_fixed
                        else self.amount(leg_c.leg, jj)
                    )
                    if not leg_c.is_deliverable:
                        amt = amt * self.fixing(leg_c.pair, leg_c.fx_fix_dates[jj])
                    if pd == day:
                        leg_paid = leg_paid + amt
                    else:
                        leg_pv = leg_pv + amt * self._disc_fast(
                            ccy, pd, coll, leg_c.disc_key
                        )
            if not (isinstance(leg_pv, float) and leg_pv == 0.0):
                pv = pv + fx * leg_pv
            if not (isinstance(leg_paid, float) and leg_paid == 0.0):
                paid = paid + fx * leg_paid
        return pv, paid

    def swap(self, trade):
        pv, paid = 0.0, 0.0
        for leg, sign in ((trade.receive_leg, 1), (trade.pay_leg, -1)):
            ccy = trade.leg_settlement_currency(leg)
            fx = sign * self.convert(ccy)
            if trade.initial_exchange and leg.start_dates[0] >= self.day:
                start = leg.start_dates[0]
                v = -fx * leg.residuals[0]
                if start == self.day:
                    paid += v
                else:
                    pv += v * self.discount(ccy, start, trade.collateral_index)
            for j, d in enumerate(leg.payment_dates):
                if d < self.day:
                    continue
                amount = self.amount(leg, j) * fx
                if leg.currency != ccy:
                    amount = amount * self.fixing(
                        CurrencyPair(leg.currency, ccy), leg.fx_fixing_dates[j]
                    )
                if d == self.day:
                    paid += amount
                else:
                    pv += amount * self.discount(ccy, d, trade.collateral_index)
        return pv, paid

    def bond(self, p, default):
        if self.day > p.bond.end_dates[-1]:
            return 0.0, 0.0
        key = p.discount_curve_key or p.currency
        table = p.bond.coupons
        if hasattr(table, "legs"):
            flows = [
                self.amount(leg, j) if d >= self.day else 0.0
                for leg in table.legs
                for j, d in enumerate(leg.payment_dates)
            ]
        else:
            flows = table.flows
        pv, paid = 0.0, 0.0
        for j, d, w, mid, r in p.weights(self.day):
            pv += flows[j] * w * self.df(key, d)
            if r:
                pv += r * self.df(key, mid)
        if self.day in p.bond.end_dates:
            paid = flows[p.bond.end_dates.index(self.day)]
        if default is not None:
            alive, trigger = default
            residual = table[
                next(i for i, d in enumerate(p.bond.end_dates) if d >= self.day)
            ].residual
            paid = paid * alive + trigger * residual * p.survival.recovery_rate
            pv = pv * alive
        fx = self.convert(p.currency) * p.scale
        return pv * fx, paid * fx

    def trade(self, t):
        if isinstance(t, Forward):
            if t.payment_date < self.day:
                return 0.0, 0.0
            cp = t.currency_pair
            a, b = cp.base_currency, cp.quote_currency
            scale = t.sign * t.notional * self.convert(b)
            if isinstance(t, NDF):
                value = (
                    scale
                    * (self.fixing(cp, t.fixing_date) - t.strike)
                    * self.discount(b, t.payment_date, t.collateral_index)
                )
            else:
                value = scale * (
                    self.spot(a)
                    / self.spot(b)
                    * self.discount(a, t.payment_date, t.collateral_index)
                    - t.strike * self.discount(b, t.payment_date, t.collateral_index)
                )
            return (0.0, value) if t.payment_date == self.day else (value, 0.0)
        if isinstance(t, Swap):
            return self.swap(t)
        if isinstance(t, (Collar, CapFloorOption)):
            legs = (t.cap, t.floor) if isinstance(t, Collar) else t.caplets
            values = [self.trade(c) for c in legs]
            return sum(v for v, _ in values), sum(p for _, p in values)
        if isinstance(t, Caplet):
            return self.caplet(t)
        if isinstance(t, Option):
            return self.fx_option(t)
        if isinstance(t, Swaption):
            return self.swaption(t)
        from ..fixedIncome.Repo import _SecuredFinancing

        if isinstance(t, _SecuredFinancing):
            return self.secured_financing(t)
        value = np.array(
            [Calculator.valuate(t, m, self.currency) for m in self.markets()]
        )
        return value, 0.0

    def secured_financing(self, t):
        """Pathwise mark and settlement flow for a Repo or Pacto cash leg."""
        conv = self.convert(t.currency)
        if not t.is_open and t.end_date is not None:
            if self.day > t.end_date:
                return 0.0, 0.0
            if self.day == t.end_date:
                payoff = t.sign * t.computed_repurchase_price * conv
                return 0.0, payoff
        if self.day == t.start_date:
            # Opening cash outflow (ASSET) or inflow (LIABILITY) plus opening MTM.
            cash_flow = -t.sign * t.purchase_price * conv
            mtm = t.sign * t.purchase_price * conv
            return mtm, cash_flow
        if self.day < t.start_date:
            if not t.include_forward_start:
                return 0.0, 0.0
            return t.sign * t.purchase_price * conv, 0.0
        mtm = t.cash_value(self.day) * conv
        return mtm, 0.0


@dataclass(frozen=True)
class _CompiledLeg:
    leg: object
    sign: int
    settle_ccy: Currency
    is_deliverable: bool
    is_fixed: bool
    is_term: bool
    disc_key: object
    index: object
    pay_dates: tuple[date, ...]
    start_dates: tuple[date, ...]
    end_dates: tuple[date, ...]
    fx_fix_dates: tuple[date, ...] | None
    sorted_pays: bool
    flows: np.ndarray | None
    fixed_flows: np.ndarray | None
    start_0: date
    res_0: float
    ois_telescoping: bool
    bullet_no_spread: bool
    pair: CurrencyPair | None


@dataclass(frozen=True)
class _CompiledSwap:
    collateral: object
    initial_exchange: bool
    legs: tuple[_CompiledLeg, ...]


def _compile_swap(trade: Swap) -> _CompiledSwap:
    coll = trade.collateral_index
    compiled_legs = []
    for leg, sign in ((trade.receive_leg, 1), (trade.pay_leg, -1)):
        ccy = trade.leg_settlement_currency(leg)
        is_deliv = leg.currency == ccy
        is_fixed = isinstance(leg, FixedLeg)
        is_term = isinstance(leg, TermRateLeg)
        if coll is None:
            disc_key = ccy
        elif ccy == coll.currency:
            disc_key = coll
        else:
            disc_key = None
        pay_dates = tuple(leg.payment_dates)
        start_dates = tuple(leg.start_dates)
        end_dates = tuple(leg.end_dates)
        sorted_pays = all(a <= b for a, b in zip(pay_dates, pay_dates[1:]))
        idx = None if is_fixed else leg.index
        res = np.asarray(leg.residuals, float)
        res_0 = float(res[0])
        ff = None if is_fixed else np.asarray(leg.fixed_flows, float)
        ois_tele = (
            not is_fixed
            and not is_term
            and is_deliv
            and sorted_pays
            and disc_key == idx
            and len(pay_dates) > 0
            and pay_dates == end_dates
            and all(s == e for s, e in zip(start_dates[1:], end_dates[:-1]))
            and bool(np.all(res == res_0))
        )
        bullet_no_spread = (
            ois_tele
            and ff is not None
            and abs(float(ff[-1]) - res_0) < 1e-12 * max(1.0, abs(res_0))
            and (len(ff) == 1 or bool(np.all(ff[:-1] == 0.0)))
        )
        compiled_legs.append(
            _CompiledLeg(
                leg=leg,
                sign=sign,
                settle_ccy=ccy,
                is_deliverable=is_deliv,
                is_fixed=is_fixed,
                is_term=is_term,
                disc_key=disc_key,
                index=idx,
                pay_dates=pay_dates,
                start_dates=start_dates,
                end_dates=end_dates,
                fx_fix_dates=None if is_deliv else tuple(leg.fx_fixing_dates),
                sorted_pays=sorted_pays,
                flows=np.asarray(leg.flows, float) if is_fixed else None,
                fixed_flows=ff,
                start_0=start_dates[0],
                res_0=res_0,
                ois_telescoping=ois_tele,
                bullet_no_spread=bullet_no_spread,
                pair=None if is_deliv else CurrencyPair(leg.currency, ccy),
            )
        )
    return _CompiledSwap(coll, trade.initial_exchange, tuple(compiled_legs))


def valuate_scenarios(
    portfolio,
    simulation,
    currency=None,
    *,
    groups=None,
    defaults=None,
    fx_policy="forward_variance",
):
    """Mark after payments. Reinvest settled amounts in the reporting cash account.

    Optional groups maps every trade id to a bucket. Defaults maps a bond trade
    id to first-default row per path, with row zero the valuation date.
    """
    sim = simulation
    funding = sim.initial_market.risk_free_index
    if funding is None:
        raise ValueError("Specify funding index for cash accounting")
    currency = currency or funding.currency
    key = funding if currency == funding.currency else currency
    dates = (sim.initial_market.t, *sim.dates)
    contract_days = {
        d for p in portfolio.positions for d in contract_dates(p) if d and dates[0] < d
    }
    missing = {d for d in contract_days if d <= dates[-1]} - set(dates)
    if sim._dynamics.uf:
        for day in tuple(contract_days):
            left = day.replace(day=9)
            if left > day:
                left -= relativedelta(months=1)
            contract_days.update([left, left + relativedelta(months=1)])
    targets = sorted(contract_days)
    if missing:
        raise ValueError(
            f"Missing events from SimulationGrid starting at {min(missing)}"
        )
    labels = [groups[k] if groups is not None else k for k in portfolio.ids]
    ids = tuple(dict.fromkeys(labels))
    cols = [ids.index(k) for k in labels]
    shape = (len(dates), sim.n_paths, len(ids))
    mtm = np.zeros(shape)
    flows = np.zeros(shape)
    for col, pv in zip(cols, portfolio.values(sim.initial_market, currency)):
        mtm[0, :, col] += pv
    defaults = defaults or {}
    for code, rows in defaults.items():
        p = portfolio.positions[portfolio.ids.index(code)]
        if not isinstance(p, BondPosition) or p.survival is None:
            raise ValueError("Default events require recovery-priced bonds")
        if (
            np.shape(rows) != (sim.n_paths,)
            or np.any(np.asarray(rows) < 1)
            or np.asarray(rows).dtype.kind not in "iu"
        ):
            raise ValueError("Expected a positive default index per path")
    df = np.ones(shape[:2])
    total_flows = np.zeros(shape[:2])
    # Pre-compile swap schedules and maximum contractual event dates once.
    compiled_entries = []
    for code, p, col in zip(portfolio.ids, portfolio.positions, cols):
        c_dates = [d for d in contract_dates(p) if d]
        is_bond = isinstance(p, BondPosition)
        is_open_repo = (
            not is_bond
            and getattr(p.instrument, "is_open", False)
            and getattr(p.instrument, "end_date", None) is None
        )
        max_d = dates[-1] if is_open_repo else (max(c_dates) if c_dates else dates[0])
        cswap = (
            _compile_swap(p.instrument)
            if (not is_bond and isinstance(p.instrument, Swap))
            else None
        )
        rows_def = (
            np.asarray(defaults[code]) if (is_bond and code in defaults) else None
        )
        compiled_entries.append((p, col, max_d, is_bond, cswap, rows_def))

    for i, d in enumerate(sim.dates, 1):
        df[i] = sim.discounts[key][d]
        sl = _Slice(sim, d, currency, fx_policy)
        sl.prefetch(targets)
        for p, col, max_d, is_bond, cswap, rows_def in compiled_entries:
            if d > max_d:
                continue
            if is_bond:
                pv, cash_p = sl.bond(
                    p, None if rows_def is None else (rows_def > i, rows_def == i)
                )
            elif cswap is not None:
                pv, cash_p = sl.compiled_swap(cswap)
                if p.quantity != 1.0:
                    pv, cash_p = p.quantity * pv, p.quantity * cash_p
            else:
                pv, cash_p = sl.trade(p.instrument)
                if p.quantity != 1.0:
                    pv, cash_p = p.quantity * pv, p.quantity * cash_p
            if not (isinstance(pv, float) and pv == 0.0):
                mtm[i, :, col] += pv
            if not (isinstance(cash_p, float) and cash_p == 0.0):
                flows[i, :, col] += cash_p
                total_flows[i] += cash_p
    cash = np.cumsum(total_flows * df, axis=0) / df
    # Under domestic Q a foreign reported PV is discounted through domestic
    # cash then converted back at initial FX. Cash balances still earn the
    # foreign funding account on each path.
    pricing_df = df
    if currency != funding.currency:
        pair = CurrencyPair(currency, funding.currency)
        spot0 = sim.initial_market.get_cash_fx_rate(pair).value
        pricing_df = np.ones_like(df)
        for i, d in enumerate(sim.dates, 1):
            pricing_df[i] = sim.discounts[funding][d] * sim.cash_fx[pair][d] / spot0
    return ScenarioValuation(
        dates,
        ids,
        currency,
        sim.measure,
        mtm,
        flows,
        cash,
        pricing_df,
        df,
        None
        if groups is not None
        else tuple(
            getattr(getattr(p, "instrument", None), "collateral_index", None)
            for p in portfolio.positions
        ),
    )
