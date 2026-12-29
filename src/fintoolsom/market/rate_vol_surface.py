"""SABR-backed Cap/Floor volatility surface and Swaption volatility cube."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..dates import ModifiedFollowingConvention, Term, TermUnit
from ..models.sabr import RateVolType, SABRModel
from ..rates import DAY_BASE
from .caplet_stripper import StrippedCapletPoint, strip_caplet_vols
from .conventions import PaymentFrequency
from .index import Index
from .rate_vol_quotes import CapFloorVolQuote, SwaptionVolQuote

if TYPE_CHECKING:
    from .market import Market


def _interp_total_variance(
    expiries: Sequence[float],
    vols: Sequence[float | np.ndarray],
    target_expiry: float,
) -> float | np.ndarray:
    """Linearly interpolate total variance ``vol^2 * T`` in ``T`` (flat outside)."""
    t = float(target_expiry)
    if t <= 0.0:
        return vols[0]
    exps = np.asarray(expiries, float)
    if t <= exps[0]:
        return vols[0]
    if t >= exps[-1]:
        return vols[-1]
    i = int(np.searchsorted(exps, t, side="right")) - 1
    t0, t1 = exps[i], exps[i + 1]
    v0, v1 = vols[i], vols[i + 1]
    w0 = v0 * v0 * t0
    w1 = v1 * v1 * t1
    w = w0 + (t - t0) / (t1 - t0) * (w1 - w0)
    res = np.sqrt(np.maximum(w, 1e-16) / t)
    return float(res) if np.ndim(res) == 0 else res


def _fit_slice(
    forward: float,
    expiry: float,
    strikes: np.ndarray,
    vols: np.ndarray,
    vol_type: RateVolType,
    beta: float,
    shift: float,
    anchor_atm: bool,
) -> tuple[SABRModel | None, float]:
    """Fit a SABR slice (or exact flat SABR when < 3 strikes) and return (model, atm_vol)."""
    order = np.argsort(strikes)
    strikes = np.asarray(strikes[order], float)
    vols = np.asarray(vols[order], float)

    # Deduplicate close strikes by averaging their vols.
    uniq_k: list[float] = []
    uniq_v: list[float] = []
    for k, v in zip(strikes, vols):
        if uniq_k and abs(k - uniq_k[-1]) < 1e-8:
            uniq_v[-1] = 0.5 * (uniq_v[-1] + v)
        else:
            uniq_k.append(float(k))
            uniq_v.append(float(v))
    ks = np.asarray(uniq_k, float)
    vs = np.asarray(uniq_v, float)

    if len(ks) == 1:
        atm_v = float(vs[0])
        alpha = SABRModel.alpha_from_atm(
            forward,
            expiry,
            atm_v,
            beta=beta,
            rho=0.0,
            nu=0.0,
            shift=shift,
            vol_type=vol_type,
        )
        return SABRModel(alpha=alpha, beta=beta, rho=0.0, nu=0.0, shift=shift), atm_v

    atm_v = float(np.interp(forward, ks, vs))
    model = SABRModel.calibrate(
        forward=forward,
        expiry=expiry,
        strikes=ks,
        vols=vs,
        beta=beta,
        shift=shift,
        vol_type=vol_type,
        anchor_atm=anchor_atm,
        atm_vol=atm_v if anchor_atm else None,
    )
    return model, atm_v


@dataclass(frozen=True)
class _CapletSlice:
    expiry: float
    forward: float
    atm_vol: float
    sabr: SABRModel | None
    strikes: tuple[float, ...]
    vols: tuple[float, ...]

    def vol_at(
        self,
        strike: float | np.ndarray | None,
        forward: float | np.ndarray | None,
        vol_type: RateVolType,
        native_type: RateVolType,
        shift: float,
    ) -> float | np.ndarray:
        f = self.forward if forward is None else forward
        k = f if strike is None else strike
        if self.sabr is not None:
            return self.sabr.implied_vol(
                self.forward, self.forward + (k - f), self.expiry, vol_type
            )
        if len(self.strikes) == 1 or vol_type != native_type:
            if np.ndim(f) > 0 or np.ndim(k) > 0:
                return np.full(
                    np.broadcast_shapes(np.shape(f), np.shape(k)), self.atm_vol
                )
            return self.atm_vol
        interp = PchipInterpolator(self.strikes, self.vols, extrapolate=True)
        out = np.maximum(interp(self.forward + (k - f)), 1e-8)
        return float(out) if np.ndim(out) == 0 else out


class CapFloorVolSurface:
    """Stripped caplet volatility surface keyed by ``Index`` on :class:`Market`.

    Each expiry pillar holds a SABR smile (or monotone PCHIP fallback). Queries
    between expiry pillars interpolate total variance linearly in time at
    constant strike spread ``K - F``.
    """

    def __init__(
        self,
        as_of: date,
        index: Index,
        slices: Sequence[_CapletSlice],
        *,
        vol_type: RateVolType = RateVolType.NORMAL,
        shift: float = 0.0,
    ) -> None:
        if not slices:
            raise ValueError("CapFloorVolSurface requires at least one expiry slice.")
        ordered = sorted(slices, key=lambda s: s.expiry)
        self.as_of = as_of
        self.index = index
        self.vol_type = RateVolType(vol_type)
        self.shift = float(shift)
        self._slices: tuple[_CapletSlice, ...] = tuple(ordered)
        self.expiries: tuple[float, ...] = tuple(s.expiry for s in ordered)

    @classmethod
    def from_stripped_points(
        cls,
        as_of: date,
        index: Index,
        points_by_expiry: Mapping[float, Sequence[StrippedCapletPoint]],
        *,
        vol_type: RateVolType = RateVolType.NORMAL,
        shift: float = 0.0,
        beta: float = 0.0,
        fit_sabr: bool = True,
        anchor_atm: bool = True,
    ) -> CapFloorVolSurface:
        slices: list[_CapletSlice] = []
        for _, pts in sorted(points_by_expiry.items()):
            if not pts:
                continue
            exp = float(np.mean([p.expiry for p in pts]))
            fwd = float(np.mean([p.forward for p in pts]))
            ks = np.array([p.strike for p in pts], float)
            vs = np.array([p.vol for p in pts], float)
            if fit_sabr:
                model, atm_v = _fit_slice(
                    fwd, exp, ks, vs, vol_type, beta, shift, anchor_atm
                )
            else:
                order = np.argsort(ks)
                ks, vs = ks[order], vs[order]
                atm_v = float(np.interp(fwd, ks, vs))
                model = None
            slices.append(
                _CapletSlice(
                    expiry=exp,
                    forward=fwd,
                    atm_vol=atm_v,
                    sabr=model,
                    strikes=tuple(float(x) for x in ks),
                    vols=tuple(float(x) for x in vs),
                )
            )
        return cls(as_of, index, slices, vol_type=vol_type, shift=shift)

    @classmethod
    def from_sabr_slices(
        cls,
        as_of: date,
        index: Index,
        slices_by_expiry: Mapping[float, tuple[float, SABRModel]],
        *,
        vol_type: RateVolType = RateVolType.NORMAL,
        shift: float = 0.0,
    ) -> CapFloorVolSurface:
        """Build directly from ``{expiry_years: (forward, SABRModel)}``."""
        vt = RateVolType(vol_type)
        items: list[_CapletSlice] = []
        for exp, (fwd, model) in sorted(slices_by_expiry.items()):
            atm_v = model.implied_vol(fwd, fwd, float(exp), vt)
            items.append(
                _CapletSlice(
                    expiry=float(exp),
                    forward=float(fwd),
                    atm_vol=atm_v,
                    sabr=model,
                    strikes=(float(fwd),),
                    vols=(atm_v,),
                )
            )
        return cls(as_of, index, items, vol_type=vt, shift=shift)

    @classmethod
    def from_quotes(
        cls,
        quotes: Sequence[CapFloorVolQuote],
        market: Market,
        *,
        beta: float = 0.0,
        shift: float | None = None,
        fit_sabr: bool = True,
        anchor_atm: bool = True,
    ) -> CapFloorVolSurface:
        """Strip forward caplet vols from flat cap/floor quotes and fit the surface."""
        return strip_caplet_vols(
            quotes,
            market,
            beta=beta,
            shift=shift,
            fit_sabr=fit_sabr,
            anchor_atm=anchor_atm,
        )

    def get_caplet_vol(
        self,
        expiry: float,
        strike: float | None = None,
        *,
        forward: float | None = None,
        vol_type: RateVolType | str | None = None,
    ) -> float:
        """Interpolated caplet volatility at ``(expiry, strike)``."""
        vt = self.vol_type if vol_type is None else RateVolType(vol_type)
        t = float(expiry)
        if t <= self.expiries[0]:
            return self._slices[0].vol_at(
                strike, forward, vt, self.vol_type, self.shift
            )
        if t >= self.expiries[-1]:
            return self._slices[-1].vol_at(
                strike, forward, vt, self.vol_type, self.shift
            )
        i = int(np.searchsorted(self.expiries, t, side="right")) - 1
        s0, s1 = self._slices[i], self._slices[i + 1]
        v0 = s0.vol_at(strike, forward, vt, self.vol_type, self.shift)
        v1 = s1.vol_at(strike, forward, vt, self.vol_type, self.shift)
        return _interp_total_variance((s0.expiry, s1.expiry), (v0, v1), t)

    def get_aged_surface(self, elapsed_days: int) -> CapFloorVolSurface:
        """Roll the surface forward by ``elapsed_days`` using forward total variance."""
        if elapsed_days <= 0:
            raise ValueError(f"elapsed_days must be positive, got {elapsed_days}.")
        dt = elapsed_days / DAY_BASE
        new_as_of = self.as_of + timedelta(days=elapsed_days)
        new_slices: list[_CapletSlice] = []
        for s in self._slices:
            if s.expiry <= dt + 1e-6:
                continue
            rem = s.expiry - dt
            v_dt_atm = self.get_caplet_vol(
                dt, s.forward, forward=s.forward, vol_type=self.vol_type
            )
            fwd_var = max(s.atm_vol**2 * s.expiry - v_dt_atm**2 * dt, (1e-6) ** 2 * rem)
            new_atm = float(np.sqrt(fwd_var / rem))
            scale = new_atm / max(s.atm_vol, 1e-12)
            new_sabr = None
            if s.sabr is not None:
                alpha = SABRModel.alpha_from_atm(
                    s.forward,
                    rem,
                    new_atm,
                    beta=s.sabr.beta,
                    rho=s.sabr.rho,
                    nu=s.sabr.nu,
                    shift=s.sabr.shift,
                    vol_type=self.vol_type,
                )
                new_sabr = SABRModel(
                    alpha=alpha,
                    beta=s.sabr.beta,
                    rho=s.sabr.rho,
                    nu=s.sabr.nu,
                    shift=s.sabr.shift,
                )
            new_slices.append(
                _CapletSlice(
                    expiry=rem,
                    forward=s.forward,
                    atm_vol=new_atm,
                    sabr=new_sabr,
                    strikes=s.strikes,
                    vols=tuple(float(v * scale) for v in s.vols),
                )
            )
        if not new_slices:
            # Keep the last slice flat if aged beyond the longest quoted caplet.
            last = self._slices[-1]
            new_slices.append(
                _CapletSlice(
                    expiry=1.0 / DAY_BASE,
                    forward=last.forward,
                    atm_vol=last.atm_vol,
                    sabr=last.sabr,
                    strikes=last.strikes,
                    vols=last.vols,
                )
            )
        return CapFloorVolSurface(
            new_as_of, self.index, new_slices, vol_type=self.vol_type, shift=self.shift
        )

    def _bump_slices(self, shifts: Mapping[int, float]) -> CapFloorVolSurface:
        new_slices: list[_CapletSlice] = []
        for idx, s in enumerate(self._slices):
            dv = shifts.get(idx, 0.0)
            if dv == 0.0:
                new_slices.append(s)
                continue
            new_atm = s.atm_vol + dv
            if new_atm <= 0.0:
                raise ValueError("Bumped caplet volatility must remain positive.")
            new_sabr = None
            if s.sabr is not None:
                alpha = SABRModel.alpha_from_atm(
                    s.forward,
                    s.expiry,
                    new_atm,
                    beta=s.sabr.beta,
                    rho=s.sabr.rho,
                    nu=s.sabr.nu,
                    shift=s.sabr.shift,
                    vol_type=self.vol_type,
                )
                new_sabr = SABRModel(
                    alpha=alpha,
                    beta=s.sabr.beta,
                    rho=s.sabr.rho,
                    nu=s.sabr.nu,
                    shift=s.sabr.shift,
                )
            new_vols = tuple(float(v + dv) for v in s.vols)
            if any(v <= 0.0 for v in new_vols):
                raise ValueError("Bumped caplet volatilities must remain positive.")
            new_slices.append(
                _CapletSlice(
                    expiry=s.expiry,
                    forward=s.forward,
                    atm_vol=float(new_atm),
                    sabr=new_sabr,
                    strikes=s.strikes,
                    vols=new_vols,
                )
            )
        return CapFloorVolSurface(
            self.as_of, self.index, new_slices, vol_type=self.vol_type, shift=self.shift
        )

    def parallel_bump(self, dv: float) -> CapFloorVolSurface:
        """Return an independent surface with every expiry slice shifted by `dv`."""
        if not np.isfinite(dv):
            raise ValueError("Volatility bump dv must be finite.")
        return self._bump_slices({i: float(dv) for i in range(len(self._slices))})

    def bump_expiry(self, expiry: float, dv: float) -> CapFloorVolSurface:
        """Return an independent surface with one expiry slice shifted by `dv`."""
        if not np.isfinite(dv):
            raise ValueError("Volatility bump dv must be finite.")
        target = float(expiry)
        for i, s in enumerate(self._slices):
            if abs(s.expiry - target) < 1e-6:
                return self._bump_slices({i: float(dv)})
        raise KeyError(f"Expiry {expiry} not found in CapFloorVolSurface.")


def _par_swap_rate_from_market(
    market: Market,
    index: Index,
    expiry_years: float,
    tenor_years: float,
    collateral_index: Index | None = None,
) -> float:
    """Compute forward par swap rate for a standard (expiry x tenor) swaption."""
    from ..derivatives.calculator._rate_options import _swaption_annuity_and_par
    from ..derivatives.options.swaption import Swaption

    adj = ModifiedFollowingConvention(index.calendar)
    exp_date = market.t + timedelta(days=max(int(round(expiry_years * DAY_BASE)), 1))
    tenor_days = max(int(round(tenor_years * DAY_BASE)), 30)
    tenor_term = (
        Term(int(round(tenor_years)), TermUnit.Y, adj)
        if abs(tenor_years - round(tenor_years)) < 1e-4
        else Term(tenor_days, TermUnit.D, adj)
    )
    sw = Swaption.from_terms(
        notional=1.0,
        strike=0.0,
        expiry_date=exp_date,
        swap_term=tenor_term,
        index=index,
        frequency=PaymentFrequency.SEMIANNUAL,
        adj_convention=adj,
        collateral_index=collateral_index,
    )
    _, par = _swaption_annuity_and_par(sw, market)
    return par


class SwaptionVolCube:
    """European swaption volatility cube backed by per-``(expiry, tenor)`` SABR slices."""

    def __init__(
        self,
        as_of: date,
        index: Index,
        slices: Mapping[tuple[float, float], SABRModel],
        forwards: Mapping[tuple[float, float], float],
        *,
        vol_type: RateVolType = RateVolType.NORMAL,
        shift: float = 0.0,
    ) -> None:
        if not slices:
            raise ValueError(
                "SwaptionVolCube requires at least one (expiry, tenor) slice."
            )
        self.as_of = as_of
        self.index = index
        self.vol_type = RateVolType(vol_type)
        self.shift = float(shift)
        self._slices: dict[tuple[float, float], SABRModel] = {
            (round(float(e), 6), round(float(t), 6)): m for (e, t), m in slices.items()
        }
        self._forwards: dict[tuple[float, float], float] = {
            (round(float(e), 6), round(float(t), 6)): float(f)
            for (e, t), f in forwards.items()
        }
        self.expiries: tuple[float, ...] = tuple(sorted({e for e, _ in self._slices}))
        self.tenors: tuple[float, ...] = tuple(sorted({t for _, t in self._slices}))

    @classmethod
    def from_quotes(
        cls,
        quotes: Sequence[SwaptionVolQuote],
        market: Market | None = None,
        *,
        forwards: Mapping[tuple[float, float], float] | None = None,
        beta: float = 0.0,
        shift: float | None = None,
        anchor_atm: bool = True,
    ) -> SwaptionVolCube:
        """Calibrate SABR slices per ``(expiry, swap_tenor)`` from market quotes."""
        if not quotes:
            raise ValueError("SwaptionVolCube.from_quotes requires at least one quote.")
        index = quotes[0].index
        as_of = quotes[0].quote_date if market is None else market.t
        vol_type = quotes[0].vol_type
        eff_shift = quotes[0].shift if shift is None else float(shift)

        grouped: dict[tuple[float, float], list[SwaptionVolQuote]] = defaultdict(list)
        for q in quotes:
            if q.index != index:
                raise ValueError("All SwaptionVolQuotes must share the same index.")
            if q.vol_type != vol_type:
                raise ValueError("All SwaptionVolQuotes must share the same vol_type.")
            key = (round(q.expiry_years, 6), round(q.swap_tenor_years, 6))
            grouped[key].append(q)

        fwd_map_in = (
            {
                (round(float(e), 6), round(float(t), 6)): float(f)
                for (e, t), f in forwards.items()
            }
            if forwards is not None
            else {}
        )
        slices: dict[tuple[float, float], SABRModel] = {}
        fwd_map: dict[tuple[float, float], float] = {}

        for (exp, ten), grp in sorted(grouped.items()):
            if (exp, ten) in fwd_map_in:
                fwd = fwd_map_in[(exp, ten)]
            elif market is not None:
                fwd = _par_swap_rate_from_market(
                    market, index, exp, ten, grp[0].collateral_index
                )
            else:
                abs_strikes = [q.strike for q in grp if q.strike is not None]
                if not abs_strikes:
                    raise ValueError(
                        f"Need market or forwards to resolve ATM forward for ({exp}, {ten})."
                    )
                fwd = float(np.median(abs_strikes))

            ks = []
            vs = []
            for q in grp:
                if q.strike is not None:
                    ks.append(float(q.strike))
                else:
                    ks.append(
                        fwd
                        + (0.0 if q.strike_spread is None else float(q.strike_spread))
                    )
                vs.append(float(q.vol))

            model, _ = _fit_slice(
                fwd,
                exp,
                np.asarray(ks, float),
                np.asarray(vs, float),
                vol_type,
                beta,
                eff_shift,
                anchor_atm,
            )
            assert model is not None
            slices[(exp, ten)] = model
            fwd_map[(exp, ten)] = fwd

        return cls(as_of, index, slices, fwd_map, vol_type=vol_type, shift=eff_shift)

    def get_slice(self, expiry: float, swap_tenor: float) -> SABRModel:
        key = (round(float(expiry), 6), round(float(swap_tenor), 6))
        if key not in self._slices:
            raise KeyError(
                f"No SABR slice for (expiry={expiry}, swap_tenor={swap_tenor})."
            )
        return self._slices[key]

    def _vol_at_tenor(
        self,
        expiry: float,
        tenor: float,
        spread: float,
        vol_type: RateVolType,
    ) -> float:
        avail = sorted(e for e, t in self._slices if abs(t - tenor) < 1e-6)
        if not avail:
            raise KeyError(f"No slices available for swap tenor {tenor}.")

        def eval_e(e: float) -> float:
            f0 = self._forwards[(e, tenor)]
            return self._slices[(e, tenor)].implied_vol(f0, f0 + spread, e, vol_type)

        t = float(expiry)
        if t <= avail[0]:
            return eval_e(avail[0])
        if t >= avail[-1]:
            return eval_e(avail[-1])
        i = int(np.searchsorted(avail, t, side="right")) - 1
        e0, e1 = avail[i], avail[i + 1]
        return _interp_total_variance((e0, e1), (eval_e(e0), eval_e(e1)), t)

    def get_vol(
        self,
        expiry: float,
        swap_tenor: float,
        strike: float | np.ndarray | None = None,
        forward: float | np.ndarray | None = None,
        *,
        vol_type: RateVolType | str | None = None,
    ) -> float | np.ndarray:
        """Interpolated swaption volatility at ``(expiry, swap_tenor, strike)``."""
        vt = self.vol_type if vol_type is None else RateVolType(vol_type)
        if strike is None or forward is None:
            spread = 0.0
        else:
            spread = strike - forward

        ten = float(swap_tenor)
        if ten <= self.tenors[0]:
            return self._vol_at_tenor(expiry, self.tenors[0], spread, vt)
        if ten >= self.tenors[-1]:
            return self._vol_at_tenor(expiry, self.tenors[-1], spread, vt)
        j = int(np.searchsorted(self.tenors, ten, side="right")) - 1
        t0, t1 = self.tenors[j], self.tenors[j + 1]
        v0 = self._vol_at_tenor(expiry, t0, spread, vt)
        v1 = self._vol_at_tenor(expiry, t1, spread, vt)
        w = (ten - t0) / (t1 - t0)
        res = (1.0 - w) * v0 + w * v1
        return float(res) if np.ndim(res) == 0 else res

    def get_aged_cube(self, elapsed_days: int) -> SwaptionVolCube:
        """Roll the cube forward by ``elapsed_days`` via forward total variance."""
        if elapsed_days <= 0:
            raise ValueError(f"elapsed_days must be positive, got {elapsed_days}.")
        dt = elapsed_days / DAY_BASE
        new_as_of = self.as_of + timedelta(days=elapsed_days)
        new_slices: dict[tuple[float, float], SABRModel] = {}
        new_fwds: dict[tuple[float, float], float] = {}
        for (e, ten), model in self._slices.items():
            if e <= dt + 1e-6:
                continue
            rem = e - dt
            f0 = self._forwards[(e, ten)]
            v_e = model.implied_vol(f0, f0, e, self.vol_type)
            v_dt = self._vol_at_tenor(dt, ten, 0.0, self.vol_type)
            fwd_var = max(v_e**2 * e - v_dt**2 * dt, (1e-6) ** 2 * rem)
            new_atm = float(np.sqrt(fwd_var / rem))
            alpha = SABRModel.alpha_from_atm(
                f0,
                rem,
                new_atm,
                beta=model.beta,
                rho=model.rho,
                nu=model.nu,
                shift=model.shift,
                vol_type=self.vol_type,
            )
            key = (round(rem, 6), ten)
            new_slices[key] = SABRModel(
                alpha=alpha,
                beta=model.beta,
                rho=model.rho,
                nu=model.nu,
                shift=model.shift,
            )
            new_fwds[key] = f0
        if not new_slices:
            # Keep the longest-expiry slices flat if aged past the cube's horizon.
            max_e = self.expiries[-1]
            for (e, ten), model in self._slices.items():
                if abs(e - max_e) < 1e-6:
                    key = (round(1.0 / DAY_BASE, 6), ten)
                    new_slices[key] = model
                    new_fwds[key] = self._forwards[(e, ten)]
        return SwaptionVolCube(
            new_as_of,
            self.index,
            new_slices,
            new_fwds,
            vol_type=self.vol_type,
            shift=self.shift,
        )

    def _bump_keys(
        self, shifts: Mapping[tuple[float, float], float]
    ) -> SwaptionVolCube:
        new_slices: dict[tuple[float, float], SABRModel] = {}
        for key, model in self._slices.items():
            dv = shifts.get(key, 0.0)
            if dv == 0.0:
                new_slices[key] = model
                continue
            exp, _ = key
            f0 = self._forwards[key]
            atm = model.implied_vol(f0, f0, exp, self.vol_type)
            new_atm = atm + dv
            if new_atm <= 0.0:
                raise ValueError("Bumped swaption volatility must remain positive.")
            alpha = SABRModel.alpha_from_atm(
                f0,
                exp,
                new_atm,
                beta=model.beta,
                rho=model.rho,
                nu=model.nu,
                shift=model.shift,
                vol_type=self.vol_type,
            )
            new_slices[key] = SABRModel(
                alpha=alpha,
                beta=model.beta,
                rho=model.rho,
                nu=model.nu,
                shift=model.shift,
            )
        return SwaptionVolCube(
            self.as_of,
            self.index,
            new_slices,
            dict(self._forwards),
            vol_type=self.vol_type,
            shift=self.shift,
        )

    def parallel_bump(self, dv: float) -> SwaptionVolCube:
        """Return an independent cube with every ``(expiry, tenor)`` slice shifted by `dv`."""
        if not np.isfinite(dv):
            raise ValueError("Volatility bump dv must be finite.")
        return self._bump_keys({k: float(dv) for k in self._slices})

    def bump_slice(
        self, expiry: float, swap_tenor: float, dv: float
    ) -> SwaptionVolCube:
        """Return an independent cube with one ``(expiry, swap_tenor)`` slice shifted by `dv`."""
        if not np.isfinite(dv):
            raise ValueError("Volatility bump dv must be finite.")
        key = (round(float(expiry), 6), round(float(swap_tenor), 6))
        if key not in self._slices:
            raise KeyError(
                f"No SABR slice for (expiry={expiry}, swap_tenor={swap_tenor})."
            )
        return self._bump_keys({key: float(dv)})
