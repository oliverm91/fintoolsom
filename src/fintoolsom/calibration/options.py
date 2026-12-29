"""Calibration instruments use prices per unit notional and Act/365 times."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm

from ..dates import ModifiedFollowingConvention, Term, TermUnit
from ..derivatives.calculator._rate_options import (
    _caplet_forward_and_expiry,
    _swaption_annuity_and_par,
    get_cap_floor_greeks,
    get_caplet_greeks,
    get_swaption_greeks,
)
from ..derivatives.options.cap_floor import Caplet, cap, floor
from ..derivatives.options.swaption import Swaption as TradeSwaption
from ..market.conventions import PaymentFrequency
from ..market.rate_vol_quotes import term_to_years
from ..models.processes import B
from ..models.sabr import (
    RateVolType,
    bachelier_implied_vol,
    shifted_black_implied_vol,
)
from ..models.short_rate import CIR, black_price
from ..rates import DAY_BASE

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_GH40_NODES, _GH40_WEIGHTS = roots_hermitenorm(40)
_GH40_WEIGHTS = _GH40_WEIGHTS / math.sqrt(2.0 * math.pi)
_DF_CACHE: dict[tuple[int, tuple[float, ...]], np.ndarray] = {}


def _as_term(tenor: Term | float, index) -> Term:
    if isinstance(tenor, Term):
        return tenor
    adj = ModifiedFollowingConvention(index.calendar)
    val = float(tenor)
    if abs(val - round(val)) < 1e-6:
        return Term(int(round(val)), TermUnit.Y, adj)
    months = val * 12.0
    if abs(months - round(months)) < 1e-6:
        return Term(int(round(months)), TermUnit.M, adj)
    return Term(max(int(round(val * DAY_BASE)), 1), TermUnit.D, adj)


@dataclass(frozen=True)
class BondOption:
    expiry: float
    maturity: float
    strike: float
    price: float
    is_call: bool = True
    weight: float = 1.0

    def value(self, model):
        return model.bond_option(self.expiry, self.maturity, self.strike, self.is_call)


@dataclass(frozen=True)
class FXOption:
    """European option with funding and cash spot already encoded in forward and df."""

    expiry: float
    strike: float
    forward: float
    df: float
    price: float
    is_call: bool = True
    weight: float = 1.0
    vega: float | None = None
    implied_vol: float | None = None
    rate_dynamics: tuple | None = None

    def with_rates(self, domestic, foreign, correlation):
        """Rate drivers first, FX spot last, plus variance last for Heston."""
        from ..models.processes import covariance_root

        matrix = np.array(correlation, float, copy=True)
        if (
            matrix.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
            or not np.allclose(np.diag(matrix), 1.0)
        ):
            raise ValueError("Invalid correlation")
        covariance_root(matrix)
        return replace(self, rate_dynamics=(domestic, foreign, matrix))

    @classmethod
    def from_market(
        cls,
        market,
        pair,
        expiry,
        strike=None,
        *,
        is_call=True,
        weight=None,
        vega_weighted: bool = False,
    ):
        """Same-day expiry and delivery, using the market smile and funding curves."""
        days = (expiry - market.t).days
        if days <= 0:
            raise ValueError("Option must expire after the market date")
        forward = market.get_future_fx_rate(expiry, pair).value
        strike = forward if strike is None else strike
        if strike <= 0:
            raise ValueError("Positive FX strike required")
        df = market.get_df(pair.quote_currency, expiry)
        vol = float(
            market.get_volatility_surface(pair).get_volatility(
                np.log(strike / forward), days
            )
        )
        time = days / DAY_BASE
        total_std = vol * math.sqrt(time)
        price = float(df * black_price(forward, strike, total_std, is_call))
        d1 = (
            (math.log(forward / strike) / total_std + 0.5 * total_std)
            if total_std > 0
            else 0.0
        )
        raw_vega = float(
            df * forward * math.sqrt(time) * _INV_SQRT_2PI * math.exp(-0.5 * d1 * d1)
        )
        if weight is None:
            w = 1.0 / max(raw_vega, 1e-12) if vega_weighted else 1.0
        else:
            w = float(weight)
        return cls(
            time,
            float(strike),
            float(forward),
            float(df),
            price,
            is_call,
            w,
            vega=raw_vega,
            implied_vol=vol,
        )

    @classmethod
    def smile_from_market(
        cls, market, pair, expiries, *, deltas=None, vega_weighted=True
    ):
        """Use quoted spot put deltas. Interpolate log strikes at off-grid tenors."""
        surface = market.get_volatility_surface(pair)
        cols = list(surface.deltas)
        targets = []
        for expiry in expiries:
            days = (expiry - market.t).days
            fwd = market.get_future_fx_rate(expiry, pair).value
            for delta in cols if deltas is None else deltas:
                j = cols.index(delta)
                k = np.interp(days, surface.days, surface.log_moneyness[:, j])
                targets.append(
                    cls.from_market(
                        market,
                        pair,
                        expiry,
                        fwd * np.exp(k),
                        is_call=k >= 0,
                        vega_weighted=vega_weighted,
                    )
                )
        return tuple(targets)

    def value(self, model):
        if self.rate_dynamics is not None:
            from ..models import HestonFX, MertonJumpDiffusion, GBM
            from .market import fx_total_log_variance

            dom, foreign, corr = self.rate_dynamics
            args = (self.expiry, self.forward, self.strike, self.df, self.is_call)
            if isinstance(model, HestonFX):
                n = len(dom.speeds) + len(foreign.speeds)
                if corr.shape != (n + 2, n + 2) or np.any(corr[:n, n:]):
                    raise ValueError(
                        "Heston Fourier pricing requires FX drivers independent of rates"
                    )
                var = fx_total_log_variance(
                    GBM(sigma=0.0), dom, foreign, corr[:-1, :-1], self.expiry
                )
                return model.option_price(*args, rate_variance=var)
            var = fx_total_log_variance(model, dom, foreign, corr, self.expiry)
            if isinstance(model, MertonJumpDiffusion):
                return model.option_price(*args, diffusion_variance=var)
            return float(
                self.df
                * black_price(self.forward, self.strike, np.sqrt(var), self.is_call)
            )
        if hasattr(model, "option_price"):
            return model.option_price(
                self.expiry, self.forward, self.strike, self.df, self.is_call
            )
        if self.df <= 0 or self.expiry < 0:
            raise ValueError("Invalid FX discount factor or expiry")
        total_std = math.sqrt(max(model.integrated_variance(0.0, self.expiry), 0.0))
        return float(
            self.df * black_price(self.forward, self.strike, total_std, self.is_call)
        )

    def implied_vol_from_price(self, pv: float) -> float:
        return shifted_black_implied_vol(
            pv / self.df,
            self.forward,
            self.strike,
            self.expiry,
            self.is_call,
            shift=0.0,
        )


def _schedule(times, accruals):
    times = np.asarray(times, float)
    gaps = np.diff(times)
    accruals = gaps if accruals is None else np.asarray(accruals, float)
    if (
        not len(gaps)
        or times[0] < 0
        or np.any(gaps <= 0)
        or accruals.shape != gaps.shape
        or np.any(accruals <= 0)
    ):
        raise ValueError(
            "Expected increasing reset/payment times and positive accruals"
        )
    return times, accruals


@dataclass(frozen=True)
class CapFloor:
    """Cap/floor calibration target (single- or multi-curve).

    ``times`` start at the first reset. Two times specify a single caplet/floorlet.
    ``discount_ratios`` optionally carries the deterministic multi-curve basis
    ``DF_disc(0, T_i) / DF_proj(0, T_i)`` for each payment time ``times[1:]``.
    """

    times: tuple[float, ...]
    strike: float
    price: float
    is_cap: bool = True
    accruals: tuple[float, ...] | None = None
    weight: float = 1.0
    discount_ratios: tuple[float, ...] | None = None
    vega: float | None = None
    market_vol: float | None = None
    vol_type: RateVolType = RateVolType.NORMAL
    shift: float = 0.0
    annuity: float | None = None
    forward: float | None = None

    @property
    def expiry(self) -> float:
        return float(self.times[-2])

    def value(self, model):
        ts, accruals = _schedule(self.times, self.accruals)
        ratios = (
            np.ones(len(accruals), dtype=float)
            if self.discount_ratios is None
            else np.asarray(self.discount_ratios, float)
        )
        if ratios.shape != accruals.shape:
            raise ValueError("discount_ratios length must match number of caplets")
        return float(
            sum(
                r * model.caplet(t, u, self.strike, alpha, self.is_cap)
                for t, u, alpha, r in zip(ts, ts[1:], accruals, ratios)
            )
        )

    def implied_vol_from_price(
        self, pv: float, vol_type: RateVolType | None = None
    ) -> float | None:
        """Invert implied vol for a single-caplet target with known annuity/forward."""
        if self.annuity is None or self.forward is None or len(self.times) != 2:
            return None
        vt = self.vol_type if vol_type is None else RateVolType(vol_type)
        t_exp = float(self.times[0])
        if t_exp <= 0.0 or self.annuity <= 0.0:
            return None
        undisc = pv / self.annuity
        if vt == RateVolType.NORMAL:
            return bachelier_implied_vol(
                undisc, self.forward, self.strike, t_exp, self.is_cap
            )
        return shifted_black_implied_vol(
            undisc, self.forward, self.strike, t_exp, self.is_cap, self.shift
        )

    @classmethod
    def from_market(
        cls,
        market,
        index,
        maturity: Term | float,
        strike: float | None = None,
        *,
        strike_spread: float | None = None,
        is_cap: bool = True,
        frequency: PaymentFrequency = PaymentFrequency.QUARTERLY,
        collateral_index=None,
        skip_first_period: bool = True,
        vol: float | None = None,
        vol_type: RateVolType | str | None = None,
        shift: float | None = None,
        vega_weighted: bool = True,
        weight: float | None = None,
    ) -> CapFloor:
        """Build a multi-curve Cap/Floor calibration target from ``market``."""
        adj = ModifiedFollowingConvention(index.calendar)
        term = _as_term(maturity, index)
        builder = cap if is_cap else floor
        coll = collateral_index
        dummy = builder(
            notional=1.0,
            strike=0.0 if strike is None else float(strike),
            start_date=market.t,
            term=term,
            frequency=frequency,
            adj_convention=adj,
            index=index,
            collateral_index=coll,
            skip_first_period=skip_first_period,
        )
        if strike is None:
            num, den = 0.0, 0.0
            for c in dummy.caplets:
                df = market.get_df(c.currency, c.payment_date, collateral=coll)
                fwd, _ = _caplet_forward_and_expiry(c, market)
                num += c.accrual * df * fwd
                den += c.accrual * df
            atm = num / den
            k = atm + (0.0 if strike_spread is None else float(strike_spread))
            inst = builder(
                notional=1.0,
                strike=k,
                start_date=market.t,
                term=term,
                frequency=frequency,
                adj_convention=adj,
                index=index,
                collateral_index=coll,
                skip_first_period=skip_first_period,
            )
        else:
            k = float(strike)
            inst = dummy

        greeks = get_cap_floor_greeks(
            inst, market, inst.currency, vol=vol, vol_type=vol_type, shift=shift
        )
        vt = (
            RateVolType(vol_type)
            if vol_type is not None
            else (
                market.get_cap_floor_vol_surface(index).vol_type
                if vol is None
                else RateVolType.NORMAL
            )
        )
        sh = (
            float(shift)
            if shift is not None
            else (market.get_cap_floor_vol_surface(index).shift if vol is None else 0.0)
        )
        vega_unit = 1e-4 if vt == RateVolType.NORMAL else 0.01
        raw_vega = abs(greeks.vega) / vega_unit

        dates = [inst.caplets[0].start_date] + [c.end_date for c in inst.caplets]
        times = tuple((d - market.t).days / DAY_BASE for d in dates)
        accruals = tuple(c.accrual for c in inst.caplets)
        proj = market.get_index_curve(index)
        pay_dates = [c.payment_date for c in inst.caplets]
        disc_dfs = market.get_dfs(inst.currency, pay_dates, collateral=coll)
        proj_dfs = proj.get_dfs(pay_dates)
        ratios = tuple(float(d / p) for d, p in zip(disc_dfs, proj_dfs))
        if all(abs(r - 1.0) < 1e-12 for r in ratios):
            ratios_out = None
        else:
            ratios_out = ratios

        if weight is None:
            w = 1.0 / max(raw_vega, 1e-12) if vega_weighted else 1.0
        else:
            w = float(weight)

        return cls(
            times=times,
            strike=k,
            price=float(greeks.mtm),
            is_cap=is_cap,
            accruals=accruals,
            weight=w,
            discount_ratios=ratios_out,
            vega=float(raw_vega),
            market_vol=None if vol is None else float(vol),
            vol_type=vt,
            shift=sh,
        )

    @classmethod
    def caplet_from_market(
        cls,
        market,
        index,
        start_date: date,
        end_date: date,
        strike: float | None = None,
        *,
        strike_spread: float | None = None,
        is_cap: bool = True,
        collateral_index=None,
        vol: float | None = None,
        vol_type: RateVolType | str | None = None,
        shift: float | None = None,
        vega_weighted: bool = True,
        weight: float | None = None,
    ) -> CapFloor:
        """Build a single-caplet/floorlet calibration target from ``market``."""
        coll = collateral_index
        dummy = Caplet(
            notional=1.0,
            strike=0.0 if strike is None else float(strike),
            fixing_date=start_date,
            start_date=start_date,
            end_date=end_date,
            payment_date=end_date,
            index=index,
            collateral_index=coll,
            is_cap=is_cap,
        )
        fwd, _ = _caplet_forward_and_expiry(dummy, market)
        k = (
            float(strike)
            if strike is not None
            else fwd + (0.0 if strike_spread is None else float(strike_spread))
        )
        c = Caplet(
            notional=1.0,
            strike=k,
            fixing_date=start_date,
            start_date=start_date,
            end_date=end_date,
            payment_date=end_date,
            index=index,
            collateral_index=coll,
            is_cap=is_cap,
        )
        g = get_caplet_greeks(
            c, market, c.currency, vol=vol, vol_type=vol_type, shift=shift
        )
        vt = g.vol_type or RateVolType.NORMAL
        sh = (
            float(shift)
            if shift is not None
            else (market.get_cap_floor_vol_surface(index).shift if vol is None else 0.0)
        )
        vega_unit = 1e-4 if vt == RateVolType.NORMAL else 0.01
        raw_vega = abs(g.vega) / vega_unit

        t0 = (start_date - market.t).days / DAY_BASE
        t1 = (end_date - market.t).days / DAY_BASE
        df_disc = market.get_df(c.currency, end_date, collateral=coll)
        df_proj = market.get_index_curve(index).get_df(end_date)
        ratio = df_disc / df_proj
        ratios_out = None if abs(ratio - 1.0) < 1e-12 else (float(ratio),)
        w = (
            (1.0 / max(raw_vega, 1e-12) if vega_weighted else 1.0)
            if weight is None
            else float(weight)
        )
        return cls(
            times=(t0, t1),
            strike=k,
            price=float(g.mtm),
            is_cap=is_cap,
            accruals=(c.accrual,),
            weight=w,
            discount_ratios=ratios_out,
            vega=float(raw_vega),
            market_vol=g.implied_vol,
            vol_type=vt,
            shift=sh,
            annuity=float(c.accrual * df_disc),
            forward=float(fwd),
        )


@dataclass(frozen=True)
class Swaption:
    """European single- or multi-curve swaption. Exercise at ``times[0]``.

    ``discount_ratios`` optionally carries the frozen multi-curve basis
    ``DF_disc(0, T_i) / DF_proj(0, T_i)`` for each payment time ``times[1:]``.
    """

    times: tuple[float, ...]
    strike: float
    price: float
    payer: bool = True
    accruals: tuple[float, ...] | None = None
    weight: float = 1.0
    discount_ratios: tuple[float, ...] | None = None
    vega: float | None = None
    market_vol: float | None = None
    vol_type: RateVolType = RateVolType.NORMAL
    shift: float = 0.0
    annuity: float | None = None
    forward: float | None = None

    @property
    def expiry(self) -> float:
        return float(self.times[0])

    @property
    def swap_tenor(self) -> float:
        return float(self.times[-1] - self.times[0])

    def _effective_cash_flows(self, accruals: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(scale, normalized_cash)`` for single- or multi-curve Jamshidian."""
        if self.discount_ratios is None:
            cash = self.strike * accruals
            cash[-1] += 1.0
            return 1.0, cash
        b = np.asarray(self.discount_ratios, float)
        if b.shape != accruals.shape:
            raise ValueError("discount_ratios length must match number of swap coupons")
        scale = float(b[0])
        cash = self.strike * accruals * b
        if len(b) > 1:
            cash[:-1] -= b[1:] - b[:-1]
        cash[-1] += b[-1]
        return scale, cash / scale

    @staticmethod
    def _cached_dfs(model, times_tuple: tuple[float, ...], times_arr: np.ndarray):
        curve = getattr(model, "curve", None)
        if getattr(model, "shifted", False) and curve is not None:
            key = (id(curve), times_tuple)
            dfs = _DF_CACHE.get(key)
            if dfs is None:
                if len(_DF_CACHE) > 2048:
                    _DF_CACHE.clear()
                dfs = np.asarray(model.get_df(times_arr), dtype=float)
                _DF_CACHE[key] = dfs
            return float(dfs[0]), dfs[1:]
        return float(model.get_df(times_arr[0])), np.asarray(
            model.get_df(times_arr[1:]), dtype=float
        )

    def value(self, model):
        ts, accruals = _schedule(self.times, self.accruals)
        if self.strike < 0:
            raise ValueError("Coupon decomposition requires non-negative strike")
        t, ends = ts[0], ts[1:]
        scale, cash = self._effective_cash_flows(accruals)
        df, df_ends = self._cached_dfs(model, self.times, ts)
        parity = scale * (df - float(cash @ df_ends))
        if isinstance(model, CIR):
            # Jamshidian decomposition at the unique par state.
            def excess(x):
                return cash @ model.bond_price(t, ends, x) - 1

            if excess(0) <= 0:
                put = parity
            else:
                limit = 1.0
                while excess(limit) > 0:
                    limit *= 2
                x = brentq(excess, 0, limit)
                strikes = model.bond_price(t, ends, x)
                put = scale * sum(
                    c * model.bond_option(t, u, k, False)
                    for c, u, k in zip(cash, ends, strikes)
                )
        else:
            put = scale * df * self._gaussian_put(model, t, ends, cash, df, df_ends)
        return float(put if self.payer else put - parity)

    def implied_vol_from_price(
        self, pv: float, vol_type: RateVolType | None = None
    ) -> float | None:
        """Invert normal or shifted-Black implied vol from ``pv``."""
        if self.annuity is None or self.forward is None or self.annuity <= 0.0:
            return None
        vt = self.vol_type if vol_type is None else RateVolType(vol_type)
        undisc = pv / self.annuity
        if vt == RateVolType.NORMAL:
            return bachelier_implied_vol(
                undisc, self.forward, self.strike, self.expiry, self.payer
            )
        return shifted_black_implied_vol(
            undisc, self.forward, self.strike, self.expiry, self.payer, self.shift
        )

    @classmethod
    def from_market(
        cls,
        market,
        index,
        expiry: date | Term | float,
        swap_tenor: Term | float,
        strike: float | None = None,
        *,
        strike_spread: float | None = None,
        payer: bool = True,
        frequency: PaymentFrequency = PaymentFrequency.SEMIANNUAL,
        collateral_index=None,
        vol: float | None = None,
        vol_type: RateVolType | str | None = None,
        shift: float | None = None,
        vega_weighted: bool = True,
        weight: float | None = None,
    ) -> Swaption:
        """Build a multi-curve European swaption calibration target from ``market``."""
        adj = ModifiedFollowingConvention(index.calendar)
        if isinstance(expiry, date):
            exp_date = expiry
        else:
            exp_yr = term_to_years(expiry)
            exp_date = market.t + timedelta(days=max(int(round(exp_yr * DAY_BASE)), 1))
        tenor_term = _as_term(swap_tenor, index)
        coll = collateral_index

        dummy = TradeSwaption.from_terms(
            notional=1.0,
            strike=0.0 if strike is None else float(strike),
            expiry_date=exp_date,
            swap_term=tenor_term,
            index=index,
            frequency=frequency,
            adj_convention=adj,
            payer=payer,
            swap_start_date=exp_date,
            collateral_index=coll,
        )
        annuity, par_rate = _swaption_annuity_and_par(dummy, market)
        k = (
            float(strike)
            if strike is not None
            else par_rate + (0.0 if strike_spread is None else float(strike_spread))
        )
        trade = (
            dummy
            if strike is not None
            else TradeSwaption.from_terms(
                notional=1.0,
                strike=k,
                expiry_date=exp_date,
                swap_term=tenor_term,
                index=index,
                frequency=frequency,
                adj_convention=adj,
                payer=payer,
                swap_start_date=exp_date,
                collateral_index=coll,
            )
        )
        g = get_swaption_greeks(
            trade, market, trade.currency, vol=vol, vol_type=vol_type, shift=shift
        )
        vt = g.vol_type or RateVolType.NORMAL
        sh = (
            float(shift)
            if shift is not None
            else (market.get_swaption_vol_cube(index).shift if vol is None else 0.0)
        )
        vega_unit = 1e-4 if vt == RateVolType.NORMAL else 0.01
        raw_vega = abs(g.vega) / vega_unit

        fix = trade.fixed_leg
        dates = [exp_date] + list(fix.payment_dates)
        times = tuple((d - market.t).days / DAY_BASE for d in dates)
        accruals = tuple(
            c.rate.rate_convention.get_time_fraction(c.start_date, c.end_date)
            for c in fix.coupons
        )
        proj = market.get_index_curve(index)
        disc_dfs = market.get_dfs(trade.currency, fix.payment_dates, collateral=coll)
        proj_dfs = proj.get_dfs(fix.payment_dates)
        ratios = tuple(float(d / p) for d, p in zip(disc_dfs, proj_dfs))
        ratios_out = None if all(abs(r - 1.0) < 1e-12 for r in ratios) else ratios

        if weight is None:
            w = 1.0 / max(raw_vega, 1e-12) if vega_weighted else 1.0
        else:
            w = float(weight)

        return cls(
            times=times,
            strike=k,
            price=float(g.mtm),
            payer=payer,
            accruals=accruals,
            weight=w,
            discount_ratios=ratios_out,
            vega=float(raw_vega),
            market_vol=g.implied_vol,
            vol_type=vt,
            shift=sh,
            annuity=float(annuity),
            forward=float(par_rate),
        )

    @staticmethod
    def _gaussian_put(model, t, ends, cash, df=None, df_ends=None):
        # Under the expiry-forward measure each bond has known lognormal mean.
        cov = model.factor_cov(0.0, t)
        loads = B(model.speeds, (ends - t)[:, None])
        if df is None or df_ends is None:
            df = float(model.get_df(t))
            df_ends = np.asarray(model.get_df(ends), dtype=float)
        means = cash * (df_ends / df)
        if not np.any(cov):
            return max(1.0 - float(means.sum()), 0.0)
        # Condition on the second factor, integrate the first analytically.
        if len(cov) == 2 and cov[0, 0] == 0:
            loads = loads[:, 1:]
            cov = cov[1:, 1:]
        if len(cov) == 2 and cov[1, 1] > 0:
            conditional = max(0.0, cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1])
            beta = loads @ cov[:, 1] / math.sqrt(cov[1, 1])
            nodes, weights = _GH40_NODES, _GH40_WEIGHTS
        else:
            conditional = cov[0, 0]
            beta = np.zeros(len(ends), dtype=float)
            nodes = np.array([0.0], dtype=float)
            weights = np.array([1.0], dtype=float)
        alpha = loads[:, 0] * math.sqrt(conditional)
        half_a2 = 0.5 * (alpha * alpha)

        # Vectorized across all Gauss-Hermite nodes simultaneously: shape (K, M).
        prices = means[None, :] * np.exp(
            -nodes[:, None] * beta[None, :] - 0.5 * (beta[None, :] ** 2)
        )
        g_lo = (prices * np.exp(12.0 * alpha[None, :] - half_a2[None, :])).sum(
            axis=1
        ) - 1.0
        g_hi = (prices * np.exp(-12.0 * alpha[None, :] - half_a2[None, :])).sum(
            axis=1
        ) - 1.0

        values = np.zeros(len(nodes), dtype=float)
        always_in = g_lo <= 0.0
        if np.any(always_in):
            values[always_in] = 1.0 - prices[always_in].sum(axis=1)
        active = (~always_in) & (g_hi < 0.0)
        if np.any(active):
            p_act = prices[active]
            lo = np.full(p_act.shape[0], -12.0, dtype=float)
            hi = np.full(p_act.shape[0], 12.0, dtype=float)
            x = np.zeros(p_act.shape[0], dtype=float)
            a_row = alpha[None, :]
            h_row = half_a2[None, :]
            # Safeguarded log-space Newton-Raphson on log(sum_j p_j exp(-a_j x - a_j^2/2)) = 0.
            for _ in range(15):
                terms = p_act * np.exp(-x[:, None] * a_row - h_row)
                s_val = terms.sum(axis=1)
                err = s_val - 1.0
                if np.max(np.abs(err)) < 1e-12:
                    break
                lo = np.where(err > 0.0, x, lo)
                hi = np.where(err < 0.0, x, hi)
                d_val = (terms * a_row).sum(axis=1)
                pos_s = (s_val > 0.0) & (d_val > 1e-30)
                step = np.where(
                    pos_s,
                    s_val
                    * np.log(np.maximum(s_val, 1e-300))
                    / np.where(pos_s, d_val, 1.0),
                    0.0,
                )
                x_new = x + step
                out_of_bracket = (~pos_s) | (x_new <= lo) | (x_new >= hi)
                x = np.where(out_of_bracket, 0.5 * (lo + hi), x_new)
            # Scalar brentq fallback only for any non-converged edge case
            rem_err = np.abs(
                (p_act * np.exp(-x[:, None] * a_row - h_row)).sum(axis=1) - 1.0
            )
            if np.any(rem_err > 1e-10):
                for idx_bad in np.where(rem_err > 1e-10)[0]:
                    row_p = p_act[idx_bad]
                    x[idx_bad] = brentq(
                        lambda xv, rp=row_p: float(
                            rp @ np.exp(-alpha * xv - half_a2) - 1.0
                        ),
                        -12.0,
                        12.0,
                    )
            values[active] = ndtr(-x) - (p_act * ndtr(-x[:, None] - a_row)).sum(axis=1)
        return float(weights @ values)
