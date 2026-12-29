"""Portfolio market sensitivities, par-quote DV01, xVA Greeks, and risk reporting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Literal

from dateutil.relativedelta import relativedelta
import numpy as np

from ..credit import CDS, SurvivalCurve
from ..curve_builder import build_curves
from ..derivatives import (
    Calculator,
    CapFloorOption,
    Caplet,
    Collar,
    Forward,
    NDF,
    Option,
    Swaption,
)
from ..derivatives.calculator import ValuationBatch
from ..derivatives.swaps import Swap
from ..fixedIncome.Repo import _SecuredFinancing
from ..market import Currency, CurrencyPair, CurveKey, FX_Rate, Index
from ..models.sabr import RateVolType
from ..portfolio import BondPosition, Portfolio, Position
from ..rates import DAY_BASE, Curve, InterpolationMethod, PillarCurve
from .ccp import CCP
from .exposure import Counterparty, ExposureCalculator, ExposureProfile
from .market import (
    RiskAttribution,
    TailRisk,
    _shallow_clone_market,
    portfolio_risk,
    portfolio_risk_attribution,
)
from .xva import XVACalculator, XVACosts, XVAResult

__all__ = [
    "CurveDV01Result",
    "FXDeltaResult",
    "KeyRateDV01Result",
    "CS01Result",
    "JTDResult",
    "VegaResult",
    "QuoteDV01Result",
    "XVASensitivityResult",
    "PortfolioRiskReport",
    "portfolio_dv01",
    "portfolio_fx_delta",
    "portfolio_key_rate_dv01",
    "portfolio_cs01",
    "portfolio_jtd",
    "portfolio_vega",
    "portfolio_quote_dv01",
    "xva_cs01",
    "xva_sensitivities",
    "build_portfolio_risk_report",
]

_UFCLP = CurrencyPair(Currency.CLF, Currency.CLP)


# ── Curve & market bump helpers ──────────────────────────────────────────────


@dataclass
class _ZeroTentCurve(Curve):
    """Base curve multiplied by a piecewise-linear triangular zero-rate tent shift.

    Summing the tent weights across all ordered tenors equals 1.0 identically at
    every maturity, so summing key-rate DV01s reproduces parallel DV01 exactly for
    linear instruments.
    """

    base: Curve
    tenor_taus: np.ndarray
    index: int
    shift: float  # decimal continuous rate shift (bps / 10_000)

    def __post_init__(self):
        self.curve_date = self.base.curve_date

    @property
    def last_date(self) -> date:
        return self.base.last_date

    def _weights(self, taus: np.ndarray) -> np.ndarray:
        nodes = self.tenor_taus
        n = len(nodes)
        if n == 1:
            return np.ones_like(taus, dtype=float)
        i = self.index
        w = np.zeros_like(taus, dtype=float)
        if i == 0:
            t0, t1 = nodes[0], nodes[1]
            w = np.where(
                taus <= t0, 1.0, np.where(taus < t1, (t1 - taus) / (t1 - t0), 0.0)
            )
        elif i == n - 1:
            tm, tn = nodes[-2], nodes[-1]
            w = np.where(
                taus >= tn, 1.0, np.where(taus > tm, (taus - tm) / (tn - tm), 0.0)
            )
        else:
            tl, tc, tr = nodes[i - 1], nodes[i], nodes[i + 1]
            left = (taus > tl) & (taus <= tc)
            right = (taus > tc) & (taus < tr)
            w = np.where(
                left,
                (taus - tl) / (tc - tl),
                np.where(right, (tr - taus) / (tr - tc), 0.0),
            )
        return w

    def get_dfs(self, dates: Sequence[date]) -> np.ndarray:
        base_dfs = self.base.get_dfs(dates)
        taus = (
            np.array([(d - self.curve_date).days for d in dates], dtype=float)
            / DAY_BASE
        )
        w = self._weights(taus)
        return base_dfs * np.exp(-self.shift * w * taus)

    def _dfs_at_ordinals(self, ordinals: np.ndarray) -> np.ndarray:
        base_dfs = self.base._dfs_at_ordinals(ordinals)
        taus = (ordinals - self.curve_date.toordinal()).astype(float) / DAY_BASE
        w = self._weights(taus)
        return base_dfs * np.exp(-self.shift * w * taus)

    def parallel_bump_bps(self, bps: float):
        return _ZeroTentCurve(
            self.base.parallel_bump_bps(bps), self.tenor_taus, self.index, self.shift
        )

    def get_aged_curve(self, d: date):
        return self.base.get_aged_curve(d)

    def copy(self):
        return _ZeroTentCurve(
            self.base.copy(), self.tenor_taus.copy(), self.index, self.shift
        )


class _ConstantFXVolSurface:
    """Sticky-vol wrapper freezing one FX option's implied vol at base market."""

    def __init__(self, vol: float):
        self._vol = float(vol)

    def get_volatility(self, log_moneyness, days):
        if np.ndim(log_moneyness) == 0:
            return self._vol
        return np.full_like(np.asarray(log_moneyness, float), self._vol)


class _ConstantRateVolSurface:
    """Sticky-vol wrapper freezing cap/floor or swaption implied vol."""

    def __init__(self, vol: float, vol_type: RateVolType, shift: float):
        self._vol = float(vol)
        self.vol_type = vol_type
        self.shift = float(shift)

    def get_caplet_vol(self, expiry, strike=None, *, forward=None, vol_type=None):
        return self._vol

    def get_vol(self, expiry, swap_tenor, strike=None, forward=None, *, vol_type=None):
        return self._vol


def _eval_portfolio_values(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    batch: ValuationBatch | None = None,
    vol_policy: Literal["backbone", "sticky_vol"] = "backbone",
    sticky_vols: dict[int, float] | None = None,
) -> np.ndarray:
    """Evaluate portfolio MTMs, optionally reusing a compiled ValuationBatch or sticky vols."""
    if vol_policy == "backbone":
        if batch is not None:
            batch.market = market
            return batch.values()
        return portfolio.values(market, currency)

    # Sticky-vol mode: freeze option implied vols at base market values.
    out = np.empty(len(portfolio.positions), dtype=float)
    assert sticky_vols is not None
    for idx, pos in enumerate(portfolio.positions):
        if idx not in sticky_vols:
            out[idx] = Calculator.valuate(pos, market, currency)
            continue
        inst = pos.instrument
        vol = sticky_vols[idx]
        m = copy(market)
        m.history = None
        if isinstance(inst, Option):
            m.volatility_surfaces = market.volatility_surfaces.copy()
            m.volatility_surfaces[inst.currency_pair] = _ConstantFXVolSurface(vol)
        elif isinstance(inst, (Caplet, CapFloorOption, Collar)):
            target_idx = inst.cap.index if isinstance(inst, Collar) else inst.index
            orig = market.get_cap_floor_vol_surface(target_idx)
            m.cap_floor_vol_surfaces = market.cap_floor_vol_surfaces.copy()
            m.cap_floor_vol_surfaces[target_idx] = _ConstantRateVolSurface(
                vol, orig.vol_type, orig.shift
            )
        elif isinstance(inst, Swaption):
            orig = market.get_swaption_vol_cube(inst.index)
            m.swaption_vol_cubes = market.swaption_vol_cubes.copy()
            m.swaption_vol_cubes[inst.index] = _ConstantRateVolSurface(
                vol, orig.vol_type, orig.shift
            )
        out[idx] = Calculator.valuate(pos, m, currency)
    return out


def _capture_sticky_vols(portfolio: Portfolio, market) -> dict[int, float]:
    """Read current implied volatility for every option position in `portfolio`."""
    vols: dict[int, float] = {}
    for idx, pos in enumerate(portfolio.positions):
        if isinstance(pos, BondPosition):
            continue
        inst = pos.instrument
        if isinstance(inst, Option) and inst.maturity > market.t:
            pair = inst.currency_pair
            dom = market.get_discount_curve(pair.quote_currency)
            fgn = market.get_discount_curve(pair.base_currency)
            spot = market.get_cash_fx_rate(pair).value
            lm = Calculator.get_option_log_moneyness(inst, spot, dom, fgn)
            days = (inst.maturity - market.t).days
            vols[idx] = float(
                market.get_volatility_surface(pair).get_volatility(lm, days)
            )
        elif isinstance(inst, Caplet) and inst.payment_date > market.t:
            g = Calculator.get_caplet_greeks(inst, market)
            if g.implied_vol is not None and g.implied_vol > 0:
                vols[idx] = float(g.implied_vol)
        elif isinstance(inst, CapFloorOption):
            surf = market.get_cap_floor_vol_surface(inst.index)
            # Use average ATM/caplet implied vol across live caplets
            live = [
                Calculator.get_caplet_greeks(c, market).implied_vol
                for c in inst.caplets
                if c.payment_date > market.t
            ]
            live_pos = [v for v in live if v is not None and v > 0]
            if live_pos:
                vols[idx] = float(np.mean(live_pos))
            else:
                vols[idx] = float(surf._slices[0].atm_vol)
        elif isinstance(inst, Swaption) and inst.expiry_date > market.t:
            g = Calculator.get_swaption_greeks(inst, market)
            if g.implied_vol is not None and g.implied_vol > 0:
                vols[idx] = float(g.implied_vol)
    return vols


def _bump_market_curves(
    market,
    curve_replacements: Mapping,
    *,
    models=None,
    rebuild_fx_surface: bool = False,
):
    """Apply curve replacements (or parallel bumps via ModelSet) on a shallow clone."""
    result = _shallow_clone_market(market)
    if models is not None:
        factors = models.extract(result)
        for key, shift_or_curve in curve_replacements.items():
            if callable(shift_or_curve):
                if key in factors:
                    factors[key] = shift_or_curve(factors[key])
                else:
                    result.set_curve(key, shift_or_curve(result.curves[key]))
            else:
                if key in factors:
                    factors[key] = shift_or_curve
                else:
                    result.set_curve(key, shift_or_curve)
        for k, c in models.reconstruct(factors).items():
            result.set_curve(k, c)
    else:
        for key, shift_or_curve in curve_replacements.items():
            new_curve = (
                shift_or_curve(result.curves[key])
                if callable(shift_or_curve)
                else shift_or_curve
            )
            result.set_curve(key, new_curve)

    if rebuild_fx_surface and result.volatility_surfaces:
        rebuilt = result.volatility_surfaces.copy()
        for pair, surf in result.volatility_surfaces.items():
            try:
                f_curve = result.get_discount_curve(pair.base_currency)
            except (KeyError, ValueError):
                continue
            rebuilt[pair] = surf.with_foreign_curve(f_curve)
        result.volatility_surfaces = rebuilt
    return result


def _bump_market_fx(
    market,
    pair: CurrencyPair,
    rel_shock: float,
    *,
    allow_published: bool = False,
):
    """Return a shallow market clone with spot (and optionally published path) shifted."""
    if rel_shock <= -1.0:
        raise ValueError("Relative FX shock must be > -1.")
    known_until = market.get_fx_known_until(pair)
    if known_until > market.t and not allow_published:
        raise ValueError(
            f"Pair {pair} has published rates after market.t ({known_until}); "
            "pass include_uf=True to shock published levels."
        )
    result = _shallow_clone_market(market, clone_fx_pairs=(pair,))
    scale = 1.0 + rel_shock
    if known_until > market.t:
        # Scale today and all published future levels proportionally.
        data = result.fx_history[pair]
        dates_to_scale = [d for d in data.historic_data if d >= market.t]
        for d in dates_to_scale:
            orig = market.get_fx_rate(d, pair).value
            result.add_fx_rate(d, FX_Rate(pair, orig * scale))
    else:
        orig = market.get_fx_rate(market.t, pair).value
        result.add_fx_rate(market.t, FX_Rate(pair, orig * scale))
    return result


def _discover_fx_pairs(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    include_uf: bool = False,
) -> list[CurrencyPair]:
    """Identify active non-reporting currencies in `portfolio` as pairs vs. `currency`."""
    currencies: set[Currency] = set()
    for pos in portfolio.positions:
        if isinstance(pos, BondPosition):
            currencies.add(pos.currency)
            continue
        inst = pos.instrument
        if isinstance(inst, Swap):
            currencies.add(inst.receive_leg.currency)
            currencies.add(inst.pay_leg.currency)
            currencies.add(inst.leg_settlement_currency(inst.receive_leg))
            currencies.add(inst.leg_settlement_currency(inst.pay_leg))
        elif isinstance(inst, (Forward, NDF, Option)):
            currencies.add(inst.currency_pair.base_currency)
            currencies.add(inst.currency_pair.quote_currency)
        elif isinstance(inst, (Caplet, CapFloorOption, Swaption)):
            currencies.add(inst.currency)
        elif isinstance(inst, Collar):
            currencies.add(inst.cap.currency)
        elif isinstance(inst, _SecuredFinancing):
            currencies.add(inst.currency)

    pairs: list[CurrencyPair] = []
    for ccy in sorted(currencies, key=lambda c: c.value):
        if ccy == currency:
            continue
        pair = CurrencyPair(ccy, currency)
        if pair not in market.fx_history:
            continue
        if market.get_fx_known_until(pair) > market.t and not include_uf:
            continue
        pairs.append(pair)
    return pairs


def _parse_tenor_date(as_of: date, spec: date | str) -> date:
    if isinstance(spec, date):
        return spec
    s = str(spec).strip().upper()
    if s.endswith("D"):
        return as_of + relativedelta(days=int(s[:-1]))
    if s.endswith("W"):
        return as_of + relativedelta(weeks=int(s[:-1]))
    if s.endswith("M"):
        return as_of + relativedelta(months=int(s[:-1]))
    if s.endswith("Y"):
        return as_of + relativedelta(years=int(s[:-1]))
    raise ValueError(f"Unsupported tenor specification {spec!r}.")


def _format_key(key) -> str:
    if isinstance(key, CurveKey):
        return f"{key.name}({key.currency.value})"
    if isinstance(key, Index):
        return key.name
    if isinstance(key, Currency):
        return key.value
    if isinstance(key, CurrencyPair):
        return str(key)
    return str(key)


# ── Phase 1: Parallel DV01 & FX Delta ────────────────────────────────────────


@dataclass(frozen=True)
class CurveDV01Result:
    """Parallel DV01 (and optional convexity) per market curve."""

    currency: Currency
    trade_ids: tuple[str, ...]
    totals: dict[object, float]
    by_position: dict[object, np.ndarray]
    total_parallel: float
    total_parallel_by_position: np.ndarray
    convexity: dict[object, float] = field(default_factory=dict)
    convexity_by_position: dict[object, np.ndarray] = field(default_factory=dict)

    def to_records(self) -> list[dict]:
        rows = []
        for idx, tid in enumerate(self.trade_ids):
            row = {
                "trade_id": tid,
                "total_parallel_dv01": float(self.total_parallel_by_position[idx]),
            }
            for k, arr in self.by_position.items():
                row[_format_key(k)] = float(arr[idx])
            rows.append(row)
        return rows

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "total_parallel": self.total_parallel,
            "totals": {_format_key(k): v for k, v in self.totals.items()},
            "convexity": {_format_key(k): v for k, v in self.convexity.items()},
            "positions": self.to_records(),
        }


def portfolio_dv01(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    curve_keys: Sequence | None = None,
    bump_bps: float = 1.0,
    method: Literal["central", "forward", "backward"] = "central",
    models=None,
    include_convexity: bool = False,
    vol_policy: Literal["backbone", "sticky_vol"] = "backbone",
    rebuild_fx_surface: bool = False,
) -> CurveDV01Result:
    """Parallel DV01 per curve (change in reporting `currency` for +1 bp).

    * ``models=None`` shifts each curve in ``market.curves`` independently.
    * ``models=ModelSet`` shifts base factors and propagates to derived curves.
    * ``vol_policy="backbone"`` re-reads option vol surfaces at bumped forwards;
      ``vol_policy="sticky_vol"`` freezes option implied vols at base levels.
    * When ``include_convexity=True`` (requires ``method="central"``), returns
      second-order convexity ``(V_up - 2*V_0 + V_dn) / bump_bps**2`` per bp^2.
    """
    if bump_bps <= 0 or not np.isfinite(bump_bps):
        raise ValueError("bump_bps must be finite and positive.")
    if method not in ("central", "forward", "backward"):
        raise ValueError("method must be 'central', 'forward', or 'backward'.")
    if include_convexity and method != "central":
        raise ValueError("include_convexity requires method='central'.")
    if vol_policy not in ("backbone", "sticky_vol"):
        raise ValueError("vol_policy must be 'backbone' or 'sticky_vol'.")

    keys = list(market.curves.keys()) if curve_keys is None else list(curve_keys)
    sticky_vols = (
        _capture_sticky_vols(portfolio, market) if vol_policy == "sticky_vol" else None
    )

    # Reuse ValuationBatch when curves only change and FX surface is not rebuilt.
    use_batch = vol_policy == "backbone" and not rebuild_fx_surface
    batch = (
        ValuationBatch(portfolio.positions, _shallow_clone_market(market), currency)
        if use_batch
        else None
    )
    base = _eval_portfolio_values(
        portfolio,
        market,
        currency,
        batch=batch,
        vol_policy=vol_policy,
        sticky_vols=sticky_vols,
    )

    def eval_bump(replacements):
        bumped = _bump_market_curves(
            market, replacements, models=models, rebuild_fx_surface=rebuild_fx_surface
        )
        return _eval_portfolio_values(
            portfolio,
            bumped,
            currency,
            batch=batch,
            vol_policy=vol_policy,
            sticky_vols=sticky_vols,
        )

    def compute_one(repl_up, repl_dn):
        if method == "central":
            v_up = eval_bump(repl_up)
            v_dn = eval_bump(repl_dn)
            dv01 = (v_up - v_dn) / (2.0 * bump_bps)
            conv = (
                (v_up - 2.0 * base + v_dn) / (bump_bps * bump_bps)
                if include_convexity
                else None
            )
            return dv01, conv
        if method == "forward":
            v_up = eval_bump(repl_up)
            return (v_up - base) / bump_bps, None
        v_dn = eval_bump(repl_dn)
        return (base - v_dn) / bump_bps, None

    by_pos: dict[object, np.ndarray] = {}
    totals: dict[object, float] = {}
    conv_by_pos: dict[object, np.ndarray] = {}
    conv_totals: dict[object, float] = {}

    for k in keys:
        dv, cv = compute_one(
            {k: lambda c, b=bump_bps: c.parallel_bump_bps(b)},
            {k: lambda c, b=bump_bps: c.parallel_bump_bps(-b)},
        )
        by_pos[k] = dv
        totals[k] = float(np.sum(dv))
        if cv is not None:
            conv_by_pos[k] = cv
            conv_totals[k] = float(np.sum(cv))

    if keys:
        # For total parallel DV01 across all curves, shift all curves directly on
        # market (with models=None so derived curves aren't double-bumped).
        m_up = _bump_market_curves(
            market,
            {k: lambda c, b=bump_bps: c.parallel_bump_bps(b) for k in keys},
            models=None,
            rebuild_fx_surface=rebuild_fx_surface,
        )
        m_dn = _bump_market_curves(
            market,
            {k: lambda c, b=bump_bps: c.parallel_bump_bps(-b) for k in keys},
            models=None,
            rebuild_fx_surface=rebuild_fx_surface,
        )
        if method == "central":
            v_up = _eval_portfolio_values(
                portfolio,
                m_up,
                currency,
                batch=batch,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            v_dn = _eval_portfolio_values(
                portfolio,
                m_dn,
                currency,
                batch=batch,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            total_vec = (v_up - v_dn) / (2.0 * bump_bps)
        elif method == "forward":
            v_up = _eval_portfolio_values(
                portfolio,
                m_up,
                currency,
                batch=batch,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            total_vec = (v_up - base) / bump_bps
        else:
            v_dn = _eval_portfolio_values(
                portfolio,
                m_dn,
                currency,
                batch=batch,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            total_vec = (base - v_dn) / bump_bps
    else:
        total_vec = np.zeros(len(portfolio.positions), dtype=float)

    return CurveDV01Result(
        currency=currency,
        trade_ids=portfolio.ids,
        totals=totals,
        by_position=by_pos,
        total_parallel=float(np.sum(total_vec)),
        total_parallel_by_position=total_vec,
        convexity=conv_totals,
        convexity_by_position=conv_by_pos,
    )


@dataclass(frozen=True)
class FXDeltaResult:
    """Portfolio FX sensitivities per CurrencyPair.

    * ``totals`` / ``by_position``: reporting-currency P&L for a +1% relative FX move.
    * ``spot_equivalent`` / ``spot_equivalent_by_position``: ``dV / dS`` (for a pair
      quoted in the reporting currency, equals the base-currency hedge notional).
    * ``gamma`` / ``gamma_by_position``: second-order reporting-currency P&L per
      (1% move)^2, i.e., ``(V(+h) - 2*V(0) + V(-h)) / (h / 0.01)**2``.
    """

    currency: Currency
    trade_ids: tuple[str, ...]
    totals: dict[CurrencyPair, float]
    by_position: dict[CurrencyPair, np.ndarray]
    spot_equivalent: dict[CurrencyPair, float]
    spot_equivalent_by_position: dict[CurrencyPair, np.ndarray]
    gamma: dict[CurrencyPair, float] = field(default_factory=dict)
    gamma_by_position: dict[CurrencyPair, np.ndarray] = field(default_factory=dict)

    def to_records(self) -> list[dict]:
        rows = []
        for idx, tid in enumerate(self.trade_ids):
            row = {"trade_id": tid}
            for pair, arr in self.by_position.items():
                row[f"{pair}_delta_1pct"] = float(arr[idx])
                row[f"{pair}_spot_equiv"] = float(
                    self.spot_equivalent_by_position[pair][idx]
                )
            rows.append(row)
        return rows

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "totals_1pct": {str(k): v for k, v in self.totals.items()},
            "spot_equivalent": {str(k): v for k, v in self.spot_equivalent.items()},
            "gamma_1pct": {str(k): v for k, v in self.gamma.items()},
            "positions": self.to_records(),
        }


def portfolio_fx_delta(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    pairs: Sequence[CurrencyPair] | None = None,
    bump_rel: float = 1e-4,
    method: Literal["central", "forward", "backward"] = "central",
    include_gamma: bool = False,
    include_uf: bool = False,
    vol_policy: Literal["backbone", "sticky_vol"] = "backbone",
) -> FXDeltaResult:
    """Compute portfolio FX delta (1% move and spot equivalent) and optional gamma."""
    if bump_rel <= 0 or bump_rel >= 1.0 or not np.isfinite(bump_rel):
        raise ValueError("bump_rel must be in (0, 1).")
    if method not in ("central", "forward", "backward"):
        raise ValueError("method must be 'central', 'forward', or 'backward'.")
    if include_gamma and method != "central":
        raise ValueError("include_gamma requires method='central'.")

    active_pairs = (
        _discover_fx_pairs(portfolio, market, currency, include_uf=include_uf)
        if pairs is None
        else list(pairs)
    )
    # Deduplicate inverse pairs if user passed them.
    seen: set[CurrencyPair] = set()
    clean_pairs: list[CurrencyPair] = []
    for p in active_pairs:
        if p in seen or p.invert() in seen:
            raise ValueError(f"Duplicate or inverse FX pair {p} in pairs.")
        seen.add(p)
        clean_pairs.append(p)

    sticky_vols = (
        _capture_sticky_vols(portfolio, market) if vol_policy == "sticky_vol" else None
    )
    base = _eval_portfolio_values(
        portfolio, market, currency, vol_policy=vol_policy, sticky_vols=sticky_vols
    )

    totals: dict[CurrencyPair, float] = {}
    by_pos: dict[CurrencyPair, np.ndarray] = {}
    spot_eq: dict[CurrencyPair, float] = {}
    spot_eq_pos: dict[CurrencyPair, np.ndarray] = {}
    gamma_tot: dict[CurrencyPair, float] = {}
    gamma_pos: dict[CurrencyPair, np.ndarray] = {}

    for pair in clean_pairs:
        allow_pub = include_uf or pair == _UFCLP or pair.invert() == _UFCLP
        s0 = market.get_fx_rate(market.t, pair).value
        if method == "central":
            m_up = _bump_market_fx(market, pair, +bump_rel, allow_published=allow_pub)
            m_dn = _bump_market_fx(market, pair, -bump_rel, allow_published=allow_pub)
            v_up = _eval_portfolio_values(
                portfolio,
                m_up,
                currency,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            v_dn = _eval_portfolio_values(
                portfolio,
                m_dn,
                currency,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            d_rel = (v_up - v_dn) / (2.0 * bump_rel)  # dV / d(ln S)
            if include_gamma:
                g_1pct = (v_up - 2.0 * base + v_dn) / ((bump_rel / 0.01) ** 2)
                gamma_pos[pair] = g_1pct
                gamma_tot[pair] = float(np.sum(g_1pct))
        elif method == "forward":
            m_up = _bump_market_fx(market, pair, +bump_rel, allow_published=allow_pub)
            v_up = _eval_portfolio_values(
                portfolio,
                m_up,
                currency,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            d_rel = (v_up - base) / bump_rel
        else:
            m_dn = _bump_market_fx(market, pair, -bump_rel, allow_published=allow_pub)
            v_dn = _eval_portfolio_values(
                portfolio,
                m_dn,
                currency,
                vol_policy=vol_policy,
                sticky_vols=sticky_vols,
            )
            d_rel = (base - v_dn) / bump_rel

        delta_1pct = d_rel * 0.01
        d_spot = d_rel / s0
        by_pos[pair] = delta_1pct
        totals[pair] = float(np.sum(delta_1pct))
        spot_eq_pos[pair] = d_spot
        spot_eq[pair] = float(np.sum(d_spot))

    return FXDeltaResult(
        currency=currency,
        trade_ids=portfolio.ids,
        totals=totals,
        by_position=by_pos,
        spot_equivalent=spot_eq,
        spot_equivalent_by_position=spot_eq_pos,
        gamma=gamma_tot,
        gamma_by_position=gamma_pos,
    )


# ── Phase 2: Key-Rate DV01, CS01 & Jump-to-Default ──────────────────────────


@dataclass(frozen=True)
class KeyRateDV01Result:
    """Bucketed DV01 by (curve_key, tenor) with parallel sum reconciliation."""

    currency: Currency
    trade_ids: tuple[str, ...]
    tenors: dict[object, tuple[date, ...]]
    totals: dict[object, np.ndarray]
    by_position: dict[object, np.ndarray]  # shape (n_tenors, n_positions)
    parallel_sum: dict[object, float]

    def to_records(self) -> list[dict]:
        rows = []
        for k, dates in self.tenors.items():
            for i, d in enumerate(dates):
                row = {
                    "curve": _format_key(k),
                    "tenor_date": d.isoformat(),
                    "total_dv01": float(self.totals[k][i]),
                }
                for j, tid in enumerate(self.trade_ids):
                    row[tid] = float(self.by_position[k][i, j])
                rows.append(row)
        return rows

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "parallel_sum": {_format_key(k): v for k, v in self.parallel_sum.items()},
            "buckets": self.to_records(),
        }


DEFAULT_KEY_RATE_TENORS = ("3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y")


def portfolio_key_rate_dv01(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    tenors: Sequence[date | str] | None = None,
    curve_keys: Sequence | None = None,
    bump_bps: float = 1.0,
    basis: Literal["zero_tent", "forward_bucket"] = "zero_tent",
    method: Literal["central", "forward", "backward"] = "central",
    models=None,
) -> KeyRateDV01Result:
    """Compute tenor-bucketed DV01 per curve.

    * ``basis="zero_tent"``: triangular continuous-zero tent bumps across `tenors`
      whose sum reproduces an exact parallel zero shift.
    * ``basis="forward_bucket"``: segment-by-segment forward bumps on each
      :class:`PillarCurve` (shifting the spot rate with segment 0 when present).
    """
    if bump_bps <= 0 or not np.isfinite(bump_bps):
        raise ValueError("bump_bps must be finite and positive.")
    if basis not in ("zero_tent", "forward_bucket"):
        raise ValueError("basis must be 'zero_tent' or 'forward_bucket'.")
    if method not in ("central", "forward", "backward"):
        raise ValueError("method must be 'central', 'forward', or 'backward'.")

    keys = list(market.curves.keys()) if curve_keys is None else list(curve_keys)
    batch = ValuationBatch(portfolio.positions, _shallow_clone_market(market), currency)
    base = _eval_portfolio_values(portfolio, market, currency, batch=batch)

    tenors_out: dict[object, tuple[date, ...]] = {}
    totals_out: dict[object, np.ndarray] = {}
    by_pos_out: dict[object, np.ndarray] = {}
    par_sum: dict[object, float] = {}

    if basis == "zero_tent":
        raw_tenors = DEFAULT_KEY_RATE_TENORS if tenors is None else tenors
        tenor_dates = tuple(
            sorted({_parse_tenor_date(market.t, t) for t in raw_tenors})
        )
        if not tenor_dates or tenor_dates[0] <= market.t:
            raise ValueError("Key-rate tenors must be strictly after market.t.")
        tenor_taus = (
            np.array([(d - market.t).days for d in tenor_dates], dtype=float) / DAY_BASE
        )

    shift = bump_bps / 10_000.0
    for k in keys:
        if basis == "zero_tent":
            n_buckets = len(tenor_dates)
            bucket_dates = tenor_dates

            def make_bump(idx: int, sign: float):
                return lambda c, i=idx, s=sign: _ZeroTentCurve(
                    c, tenor_taus, i, s * shift
                )
        else:
            curve = market.curves[k]
            if not isinstance(curve, PillarCurve):
                raise TypeError(
                    f"basis='forward_bucket' requires PillarCurve, got {type(curve).__name__} for {k}."
                )
            n_buckets = len(curve.forward_rates)
            bucket_dates = tuple(curve.knot_dates[1:])

            def make_bump(idx: int, sign: float):
                return lambda c, i=idx, s=sign: c.bump_segment_bps(
                    i, s * bump_bps, include_spot=(i == 0)
                )

        mat = np.empty((n_buckets, len(portfolio.positions)), dtype=float)
        for idx in range(n_buckets):
            if method == "central":
                m_up = _bump_market_curves(
                    market, {k: make_bump(idx, +1.0)}, models=models
                )
                m_dn = _bump_market_curves(
                    market, {k: make_bump(idx, -1.0)}, models=models
                )
                v_up = _eval_portfolio_values(portfolio, m_up, currency, batch=batch)
                v_dn = _eval_portfolio_values(portfolio, m_dn, currency, batch=batch)
                mat[idx] = (v_up - v_dn) / (2.0 * bump_bps)
            elif method == "forward":
                m_up = _bump_market_curves(
                    market, {k: make_bump(idx, +1.0)}, models=models
                )
                v_up = _eval_portfolio_values(portfolio, m_up, currency, batch=batch)
                mat[idx] = (v_up - base) / bump_bps
            else:
                m_dn = _bump_market_curves(
                    market, {k: make_bump(idx, -1.0)}, models=models
                )
                v_dn = _eval_portfolio_values(portfolio, m_dn, currency, batch=batch)
                mat[idx] = (base - v_dn) / bump_bps

        tenors_out[k] = bucket_dates
        by_pos_out[k] = mat
        totals_out[k] = mat.sum(axis=1)
        par_sum[k] = float(totals_out[k].sum())

    return KeyRateDV01Result(
        currency=currency,
        trade_ids=portfolio.ids,
        tenors=tenors_out,
        totals=totals_out,
        by_position=by_pos_out,
        parallel_sum=par_sum,
    )


@dataclass(frozen=True)
class CS01Result:
    """Credit spread DV01 (+1 bp credit spread) per position and total."""

    currency: Currency
    trade_ids: tuple[str, ...]
    by_position: np.ndarray
    total: float
    by_source: dict[str, float]

    def to_records(self) -> list[dict]:
        return [
            {"trade_id": tid, "cs01": float(val)}
            for tid, val in zip(self.trade_ids, self.by_position)
        ]

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "total": self.total,
            "by_source": dict(self.by_source),
            "positions": self.to_records(),
        }


def _bump_survival_spread_bps(curve: SurvivalCurve, spread_bps: float) -> SurvivalCurve:
    """Bump a SurvivalCurve by `spread_bps` of par credit spread (hazard = spread / LGD)."""
    lgd = 1.0 - curve.recovery_rate
    hazard_bps = spread_bps / lgd
    bumped_hazards = np.maximum(
        np.asarray(curve.hazards, float) + hazard_bps * 1e-4, 0.0
    )
    return SurvivalCurve(
        curve.curve_date,
        curve.dates,
        tuple(bumped_hazards),
        curve.measure,
        curve.recovery_rate,
        curve.source,
    )


def portfolio_cs01(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    bump_bps: float = 1.0,
    method: Literal["central", "forward", "backward"] = "central",
    cds_curves: Mapping[str, SurvivalCurve] | None = None,
    cds_discount_currency: Currency | None = None,
) -> CS01Result:
    """Credit spread sensitivity (+1 bp) across defaultable/spread bonds and CDS."""
    if bump_bps <= 0 or not np.isfinite(bump_bps):
        raise ValueError("bump_bps must be finite and positive.")
    cds_curves = cds_curves or {}
    out = np.zeros(len(portfolio.positions), dtype=float)
    by_source: dict[str, float] = {}

    for idx, (tid, pos) in enumerate(zip(portfolio.ids, portfolio.positions)):
        if isinstance(pos, BondPosition):
            if pos.survival is not None:

                def val_at(b: float, p=pos):
                    c = _bump_survival_spread_bps(p.survival, b)
                    return replace(p, survival=c).valuate(market, currency)

                src = f"survival:{pos.counterparty or tid}"
            elif pos.z_spread_bps != 0.0 or isinstance(
                pos.discount_curve_key, CurveKey
            ):

                def val_at(b: float, p=pos):
                    return replace(p, z_spread_bps=p.z_spread_bps + b).valuate(
                        market, currency
                    )

                src = (
                    _format_key(pos.discount_curve_key)
                    if isinstance(pos.discount_curve_key, CurveKey)
                    else f"z_spread:{tid}"
                )
            else:
                continue

            if method == "central":
                cs = (val_at(+bump_bps) - val_at(-bump_bps)) / (2.0 * bump_bps)
            elif method == "forward":
                cs = (val_at(+bump_bps) - val_at(0.0)) / bump_bps
            else:
                cs = (val_at(0.0) - val_at(-bump_bps)) / bump_bps
            out[idx] = cs
            by_source[src] = by_source.get(src, 0.0) + cs

        elif isinstance(pos, Position) and isinstance(pos.instrument, CDS):
            if tid not in cds_curves:
                continue
            surv = cds_curves[tid]
            disc_ccy = cds_discount_currency or currency
            disc = market.get_discount_curve(disc_ccy)

            def val_cds(b: float, inst=pos.instrument, q=pos.quantity, s=surv):
                raw = q * inst.valuate(disc, _bump_survival_spread_bps(s, b)).mtm
                return market.convert_value_currency(raw, disc_ccy, currency)

            if method == "central":
                cs = (val_cds(+bump_bps) - val_cds(-bump_bps)) / (2.0 * bump_bps)
            elif method == "forward":
                cs = (val_cds(+bump_bps) - val_cds(0.0)) / bump_bps
            else:
                cs = (val_cds(0.0) - val_cds(-bump_bps)) / bump_bps
            out[idx] = cs
            src = f"cds:{pos.counterparty or tid}"
            by_source[src] = by_source.get(src, 0.0) + cs

    return CS01Result(
        currency=currency,
        trade_ids=portfolio.ids,
        by_position=out,
        total=float(np.sum(out)),
        by_source=by_source,
    )


@dataclass(frozen=True)
class JTDResult:
    """Instantaneous Jump-to-Default P&L (``recovery - current_mtm``) and loss."""

    currency: Currency
    trade_ids: tuple[str, ...]
    jtd_pnl: np.ndarray
    jtd_loss: np.ndarray
    total_pnl: float
    total_loss: float
    by_issuer: dict[str, float]

    def to_records(self) -> list[dict]:
        return [
            {
                "trade_id": tid,
                "jtd_pnl": float(pnl),
                "jtd_loss": float(loss),
            }
            for tid, pnl, loss in zip(self.trade_ids, self.jtd_pnl, self.jtd_loss)
        ]

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "total_pnl": self.total_pnl,
            "total_loss": self.total_loss,
            "by_issuer": dict(self.by_issuer),
            "positions": self.to_records(),
        }


def portfolio_jtd(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    default_recovery: float = 0.4,
    cds_curves: Mapping[str, SurvivalCurve] | None = None,
    cds_discount_currency: Currency | None = None,
) -> JTDResult:
    """Instantaneous Jump-to-Default P&L and loss for bonds and CDS positions."""
    if not 0.0 <= default_recovery < 1.0:
        raise ValueError("default_recovery must be in [0, 1).")
    cds_curves = cds_curves or {}
    pnl = np.zeros(len(portfolio.positions), dtype=float)
    by_issuer: dict[str, float] = {}

    for idx, (tid, pos) in enumerate(zip(portfolio.ids, portfolio.positions)):
        if isinstance(pos, BondPosition):
            if market.t >= pos.bond.end_dates[-1]:
                continue
            current = pos.valuate(market, currency)
            rec = (
                pos.survival.recovery_rate
                if pos.survival is not None
                else default_recovery
            )
            first_rem = next(
                (i for i, d in enumerate(pos.bond.end_dates) if d > market.t), None
            )
            if first_rem is None:
                continue
            residual_face = pos.bond.coupons[first_rem].residual * pos.scale
            recovery_val = market.convert_value_currency(
                float(residual_face * rec), pos.currency, currency
            )
            jtd = recovery_val - current
            pnl[idx] = jtd
            issuer = pos.counterparty or (
                pos.discount_curve_key.name
                if isinstance(pos.discount_curve_key, CurveKey)
                else tid
            )
            by_issuer[issuer] = by_issuer.get(issuer, 0.0) + (-jtd)

        elif isinstance(pos, Position) and isinstance(pos.instrument, CDS):
            if tid not in cds_curves:
                continue
            surv = cds_curves[tid]
            disc_ccy = cds_discount_currency or currency
            disc = market.get_discount_curve(disc_ccy)
            inst = pos.instrument
            current = market.convert_value_currency(
                pos.quantity * inst.valuate(disc, surv).mtm, disc_ccy, currency
            )
            sign = 1.0 if inst.buy_protection else -1.0
            payoff = market.convert_value_currency(
                pos.quantity * sign * inst.notional * (1.0 - surv.recovery_rate),
                disc_ccy,
                currency,
            )
            jtd = payoff - current
            pnl[idx] = jtd
            issuer = pos.counterparty or tid
            by_issuer[issuer] = by_issuer.get(issuer, 0.0) + (-jtd)

    loss = -pnl
    return JTDResult(
        currency=currency,
        trade_ids=portfolio.ids,
        jtd_pnl=pnl,
        jtd_loss=loss,
        total_pnl=float(np.sum(pnl)),
        total_loss=float(np.sum(loss)),
        by_issuer=by_issuer,
    )


# ── Phase 3: Portfolio Vega ──────────────────────────────────────────────────


@dataclass(frozen=True)
class VegaResult:
    """FX, Cap/Floor, and Swaption volatility sensitivities."""

    currency: Currency
    trade_ids: tuple[str, ...]
    fx_totals: dict[CurrencyPair, float]
    fx_by_position: dict[CurrencyPair, np.ndarray]
    cap_floor_totals: dict[Index, float]
    cap_floor_by_position: dict[Index, np.ndarray]
    swaption_totals: dict[Index, float]
    swaption_by_position: dict[Index, np.ndarray]
    fx_buckets: dict[CurrencyPair, dict[int, np.ndarray]] = field(default_factory=dict)
    cap_floor_buckets: dict[Index, dict[float, np.ndarray]] = field(
        default_factory=dict
    )
    swaption_buckets: dict[Index, dict[tuple[float, float], np.ndarray]] = field(
        default_factory=dict
    )

    @property
    def total(self) -> float:
        return float(
            sum(self.fx_totals.values())
            + sum(self.cap_floor_totals.values())
            + sum(self.swaption_totals.values())
        )

    def to_records(self) -> list[dict]:
        rows = []
        for i, tid in enumerate(self.trade_ids):
            row = {"trade_id": tid}
            for p, arr in self.fx_by_position.items():
                row[f"fx_vega:{p}"] = float(arr[i])
            for idx, arr in self.cap_floor_by_position.items():
                row[f"cap_floor_vega:{idx.name}"] = float(arr[i])
            for idx, arr in self.swaption_by_position.items():
                row[f"swaption_vega:{idx.name}"] = float(arr[i])
            rows.append(row)
        return rows

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "total": self.total,
            "fx_totals": {str(k): v for k, v in self.fx_totals.items()},
            "cap_floor_totals": {k.name: v for k, v in self.cap_floor_totals.items()},
            "swaption_totals": {k.name: v for k, v in self.swaption_totals.items()},
            "positions": self.to_records(),
        }


def portfolio_vega(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    fx_bump: float = 0.01,
    rate_normal_bump: float = 1e-4,
    rate_lognormal_bump: float = 0.01,
    method: Literal["central", "forward", "backward"] = "central",
    bucketed: bool = False,
) -> VegaResult:
    """Compute portfolio vega across FX surfaces, cap/floor surfaces, and swaption cubes.

    Conventions:
    * FX options: per +1 vol point (``0.01`` = 1%).
    * Normal rate vol surfaces/cubes: per +1 bp normal vol (``1e-4``).
    * Lognormal / Shifted Black rate vol surfaces/cubes: per +1% vol (``0.01``).
    """
    if method not in ("central", "forward", "backward"):
        raise ValueError("method must be 'central', 'forward', or 'backward'.")

    base = portfolio.values(market, currency)

    def diff_values(m_up, m_dn, unit_scale: float) -> np.ndarray:
        if method == "central":
            return (
                portfolio.values(m_up, currency) - portfolio.values(m_dn, currency)
            ) / (2.0 * unit_scale)
        if method == "forward":
            return (portfolio.values(m_up, currency) - base) / unit_scale
        return (base - portfolio.values(m_dn, currency)) / unit_scale

    fx_totals: dict[CurrencyPair, float] = {}
    fx_by_pos: dict[CurrencyPair, np.ndarray] = {}
    fx_buckets: dict[CurrencyPair, dict[int, np.ndarray]] = {}

    for pair, surf in market.volatility_surfaces.items():
        m_up = _shallow_clone_market(market)
        m_dn = _shallow_clone_market(market)
        m_up.volatility_surfaces = market.volatility_surfaces.copy()
        m_dn.volatility_surfaces = market.volatility_surfaces.copy()
        m_up.volatility_surfaces[pair] = surf.parallel_bump(+fx_bump)
        m_dn.volatility_surfaces[pair] = surf.parallel_bump(-fx_bump)
        # Scale to per 1 vol point (0.01)
        vec = diff_values(m_up, m_dn, fx_bump / 0.01)
        fx_by_pos[pair] = vec
        fx_totals[pair] = float(np.sum(vec))
        if bucketed:
            bmap: dict[int, np.ndarray] = {}
            for d in surf.days:
                mu = _shallow_clone_market(market)
                md = _shallow_clone_market(market)
                mu.volatility_surfaces = market.volatility_surfaces.copy()
                md.volatility_surfaces = market.volatility_surfaces.copy()
                mu.volatility_surfaces[pair] = surf.bump_tenor(int(d), +fx_bump)
                md.volatility_surfaces[pair] = surf.bump_tenor(int(d), -fx_bump)
                bmap[int(d)] = diff_values(mu, md, fx_bump / 0.01)
            fx_buckets[pair] = bmap

    cap_totals: dict[Index, float] = {}
    cap_by_pos: dict[Index, np.ndarray] = {}
    cap_buckets: dict[Index, dict[float, np.ndarray]] = {}

    for idx, surf in market.cap_floor_vol_surfaces.items():
        unit = 1e-4 if surf.vol_type == RateVolType.NORMAL else 0.01
        dv = (
            rate_normal_bump
            if surf.vol_type == RateVolType.NORMAL
            else rate_lognormal_bump
        )
        m_up = _shallow_clone_market(market)
        m_dn = _shallow_clone_market(market)
        m_up.cap_floor_vol_surfaces = market.cap_floor_vol_surfaces.copy()
        m_dn.cap_floor_vol_surfaces = market.cap_floor_vol_surfaces.copy()
        m_up.cap_floor_vol_surfaces[idx] = surf.parallel_bump(+dv)
        m_dn.cap_floor_vol_surfaces[idx] = surf.parallel_bump(-dv)
        vec = diff_values(m_up, m_dn, dv / unit)
        cap_by_pos[idx] = vec
        cap_totals[idx] = float(np.sum(vec))
        if bucketed:
            bmap_c: dict[float, np.ndarray] = {}
            for exp in surf.expiries:
                mu = _shallow_clone_market(market)
                md = _shallow_clone_market(market)
                mu.cap_floor_vol_surfaces = market.cap_floor_vol_surfaces.copy()
                md.cap_floor_vol_surfaces = market.cap_floor_vol_surfaces.copy()
                mu.cap_floor_vol_surfaces[idx] = surf.bump_expiry(exp, +dv)
                md.cap_floor_vol_surfaces[idx] = surf.bump_expiry(exp, -dv)
                bmap_c[exp] = diff_values(mu, md, dv / unit)
            cap_buckets[idx] = bmap_c

    sw_totals: dict[Index, float] = {}
    sw_by_pos: dict[Index, np.ndarray] = {}
    sw_buckets: dict[Index, dict[tuple[float, float], np.ndarray]] = {}

    for idx, cube in market.swaption_vol_cubes.items():
        unit = 1e-4 if cube.vol_type == RateVolType.NORMAL else 0.01
        dv = (
            rate_normal_bump
            if cube.vol_type == RateVolType.NORMAL
            else rate_lognormal_bump
        )
        m_up = _shallow_clone_market(market)
        m_dn = _shallow_clone_market(market)
        m_up.swaption_vol_cubes = market.swaption_vol_cubes.copy()
        m_dn.swaption_vol_cubes = market.swaption_vol_cubes.copy()
        m_up.swaption_vol_cubes[idx] = cube.parallel_bump(+dv)
        m_dn.swaption_vol_cubes[idx] = cube.parallel_bump(-dv)
        vec = diff_values(m_up, m_dn, dv / unit)
        sw_by_pos[idx] = vec
        sw_totals[idx] = float(np.sum(vec))
        if bucketed:
            bmap_s: dict[tuple[float, float], np.ndarray] = {}
            for key in cube._slices:
                mu = _shallow_clone_market(market)
                md = _shallow_clone_market(market)
                mu.swaption_vol_cubes = market.swaption_vol_cubes.copy()
                md.swaption_vol_cubes = market.swaption_vol_cubes.copy()
                mu.swaption_vol_cubes[idx] = cube.bump_slice(key[0], key[1], +dv)
                md.swaption_vol_cubes[idx] = cube.bump_slice(key[0], key[1], -dv)
                bmap_s[key] = diff_values(mu, md, dv / unit)
            sw_buckets[idx] = bmap_s

    return VegaResult(
        currency=currency,
        trade_ids=portfolio.ids,
        fx_totals=fx_totals,
        fx_by_position=fx_by_pos,
        cap_floor_totals=cap_totals,
        cap_floor_by_position=cap_by_pos,
        swaption_totals=sw_totals,
        swaption_by_position=sw_by_pos,
        fx_buckets=fx_buckets,
        cap_floor_buckets=cap_buckets,
        swaption_buckets=sw_buckets,
    )


# ── Phase 4: Par / Market-Quote DV01 (Hedge Ratios) ─────────────────────────


def _bump_quote(quote, bump_bps: float):
    """Return an independent copy of an InstrumentQuote bumped by `bump_bps`."""
    shift = bump_bps / 10_000.0
    q = copy(quote)
    if hasattr(q, "rate") and q.rate is not None:
        q.rate = q.rate.with_rate(q.rate.rate + shift)
        return q
    if hasattr(q, "fixed_rate") and q.fixed_rate is not None:
        q.fixed_rate = q.fixed_rate.with_rate(q.fixed_rate.rate + shift)
        return q
    if hasattr(q, "fixed_leg") and q.fixed_leg is not None:
        leg = copy(q.fixed_leg)
        leg.rate = leg.rate.with_rate(leg.rate.rate + shift)
        q.fixed_leg = leg
        return q
    if hasattr(q, "pay_leg") and getattr(q.pay_leg, "spread", None) is not None:
        leg = copy(q.pay_leg)
        leg.spread = leg.spread.with_rate(leg.spread.rate + shift)
        q.pay_leg = leg
        return q
    if hasattr(q, "receive_leg") and getattr(q.receive_leg, "spread", None) is not None:
        leg = copy(q.receive_leg)
        leg.spread = leg.spread.with_rate(leg.spread.rate + shift)
        q.receive_leg = leg
        return q
    if hasattr(q, "points") and q.points is not None:
        q.points = float(q.points) + shift
        return q
    if hasattr(q, "value") and q.value is not None:
        q.value = float(q.value) + shift
        return q
    raise TypeError(f"Unsupported quote type for bumping: {type(quote).__name__}")


def _quote_label(quote, idx: int) -> str:
    cls = type(quote).__name__
    term = getattr(quote, "term", None)
    if term is not None:
        return f"{idx}:{cls}({term})"
    return f"{idx}:{cls}"


@dataclass(frozen=True)
class QuoteDV01Result:
    """Portfolio sensitivity and benchmark hedge ratios per market InstrumentQuote."""

    currency: Currency
    trade_ids: tuple[str, ...]
    quote_labels: tuple[str, ...]
    totals: dict[str, float]
    by_position: dict[str, np.ndarray]
    hedge_ratios: dict[str, float]

    def to_records(self) -> list[dict]:
        rows = []
        for label in self.quote_labels:
            row = {
                "quote": label,
                "dv01": self.totals[label],
                "hedge_ratio": self.hedge_ratios[label],
            }
            for i, tid in enumerate(self.trade_ids):
                row[tid] = float(self.by_position[label][i])
            rows.append(row)
        return rows

    def to_dict(self) -> dict:
        return {
            "currency": self.currency.value,
            "totals": dict(self.totals),
            "hedge_ratios": dict(self.hedge_ratios),
            "quotes": self.to_records(),
        }


def portfolio_quote_dv01(
    portfolio: Portfolio,
    quotes: Sequence,
    market,
    currency: Currency,
    *,
    bump_bps: float = 1.0,
    method: Literal["rebootstrap", "jacobian"] = "rebootstrap",
    interp_method: InterpolationMethod = InterpolationMethod.PiecewiseConstant,
    rebuild_curves: Sequence | None = None,
) -> QuoteDV01Result:
    """Sensitivity of `portfolio` to +1 bp on each market `InstrumentQuote`.

    * ``method="rebootstrap"``: bumps each quote, rebuilds curves via
      :func:`build_curves`, and re-evaluates the portfolio (with ``ValuationBatch``).
    * ``method="jacobian"``: computes forward-bucket sensitivities once and projects
      them through the rebuilt quote-to-forward Jacobian ``d(forwards)/d(quotes)``.
    """
    if bump_bps <= 0 or not np.isfinite(bump_bps):
        raise ValueError("bump_bps must be finite and positive.")
    if method not in ("rebootstrap", "jacobian"):
        raise ValueError("method must be 'rebootstrap' or 'jacobian'.")

    from ..curve_builder._keys import (
        _curves_needed,
        _instrument_of,
        _primary_candidates,
    )

    quotes_list = list(quotes)
    labels = tuple(_quote_label(q, i) for i, q in enumerate(quotes_list))
    rfi = market.risk_free_index

    if rebuild_curves is not None:
        to_rebuild = set(rebuild_curves)
    else:
        to_rebuild = set()
        for q in quotes_list:
            inst = _instrument_of(q, market)
            needed = _curves_needed(q, rfi, inst)
            for cand in _primary_candidates(q, needed, inst):
                to_rebuild.add(cand)

    def _fresh_market():
        m = _shallow_clone_market(market)
        m.curves = {
            k: c.copy() for k, c in market.curves.items() if k not in to_rebuild
        }
        return m

    # Build a clean baseline market from the unbumped quotes so curve state matches.
    base_market = _fresh_market()
    build_curves(quotes_list, base_market, interp_method=interp_method)
    batch = ValuationBatch(portfolio.positions, base_market, currency)
    base_vals = batch.values()

    bench_instruments = [_instrument_of(q, base_market) for q in quotes_list]

    by_pos: dict[str, np.ndarray] = {}
    totals: dict[str, float] = {}
    hedge_ratios: dict[str, float] = {}

    if method == "jacobian":
        pillar_keys = [
            k
            for k in to_rebuild
            if k in base_market.curves
            and isinstance(base_market.curves[k], PillarCurve)
        ]
        krd = portfolio_key_rate_dv01(
            portfolio,
            base_market,
            currency,
            curve_keys=pillar_keys,
            bump_bps=bump_bps,
            basis="forward_bucket",
            method="central",
        )
        grad_f = np.vstack([krd.by_position[k] * 10_000.0 for k in pillar_keys])
        base_f = np.concatenate(
            [base_market.curves[k].forward_rates for k in pillar_keys]
        )

    for i, (q, label) in enumerate(zip(quotes_list, labels)):
        bumped_quotes = list(quotes_list)
        bumped_quotes[i] = _bump_quote(q, bump_bps)
        m_b = _fresh_market()
        build_curves(bumped_quotes, m_b, interp_method=interp_method)

        if method == "rebootstrap":
            batch.market = m_b
            dv = (batch.values() - base_vals) / bump_bps
        else:
            new_f = np.concatenate([m_b.curves[k].forward_rates for k in pillar_keys])
            df_dq = (new_f - base_f) / bump_bps
            dv = df_dq @ grad_f

        by_pos[label] = dv
        totals[label] = float(np.sum(dv))

        bench_base = Calculator.valuate(bench_instruments[i], base_market, currency)
        bench_bumped = Calculator.valuate(bench_instruments[i], m_b, currency)
        bench_dv01 = (bench_bumped - bench_base) / bump_bps
        hedge_ratios[label] = (
            float(-totals[label] / bench_dv01) if abs(bench_dv01) > 1e-12 else 0.0
        )

    return QuoteDV01Result(
        currency=currency,
        trade_ids=portfolio.ids,
        quote_labels=labels,
        totals=totals,
        by_position=by_pos,
        hedge_ratios=hedge_ratios,
    )


# ── Phase 5: xVA Sensitivities & Unified Portfolio Risk Report ───────────────


@dataclass(frozen=True)
class XVASensitivityResult:
    """Sensitivities of xVA metrics to credit spreads, rate curves, and FX rates."""

    cva_cs01: dict[str, float] = field(default_factory=dict)
    dva_cs01: float = 0.0
    total_cs01: dict[str, float] = field(default_factory=dict)
    rate_dv01: dict[object, XVAResult] = field(default_factory=dict)
    fx_delta: dict[CurrencyPair, XVAResult] = field(default_factory=dict)


def xva_cs01(
    valuation_or_book,
    counterparties: Sequence[Counterparty] = (),
    own=None,
    *,
    ccps: Sequence[CCP] = (),
    bump_bps: float = 1.0,
    simulation=None,
    currency: Currency | None = None,
    costs=None,
    ccp_costs=None,
    portfolio_costs: XVACosts | None = None,
    positions=None,
    allow_mixed: bool = False,
    include_ccp_dva: bool = False,
) -> XVASensitivityResult:
    """Fast counterparty, CCP, and own-credit CS01 on a single shared ScenarioValuation."""
    if bump_bps <= 0 or not np.isfinite(bump_bps):
        raise ValueError("bump_bps must be finite and positive.")

    counterparties = tuple(counterparties)
    ccps = tuple(ccps)

    # Pre-value once so credit bumps require zero market re-simulation.
    if isinstance(valuation_or_book, Portfolio):
        pos_arg = valuation_or_book if positions is None else positions
        valuation = valuation_or_book.valuate_scenarios(simulation, currency)
    else:
        valuation = valuation_or_book
        pos_arg = positions

    def run(cps, ccp_list, own_curve):
        return XVACalculator.portfolio(
            valuation,
            cps,
            own_curve,
            ccps=ccp_list,
            simulation=simulation,
            costs=costs,
            ccp_costs=ccp_costs,
            portfolio_costs=portfolio_costs,
            positions=pos_arg,
            allow_mixed=allow_mixed,
            include_ccp_dva=include_ccp_dva,
        )

    cva_cs01: dict[str, float] = {}
    total_cs01: dict[str, float] = {}

    for i, cp in enumerate(counterparties):
        if not isinstance(cp.survival_curve, SurvivalCurve):
            continue
        cps_up = list(counterparties)
        cps_dn = list(counterparties)
        cps_up[i] = replace(
            cp, survival_curve=_bump_survival_spread_bps(cp.survival_curve, +bump_bps)
        )
        cps_dn[i] = replace(
            cp, survival_curve=_bump_survival_spread_bps(cp.survival_curve, -bump_bps)
        )
        r_up = run(cps_up, ccps, own)
        r_dn = run(cps_dn, ccps, own)
        cva_cs01[cp.counterparty_id] = float((r_up.cva - r_dn.cva) / (2.0 * bump_bps))
        total_cs01[cp.counterparty_id] = float(
            (r_up.total - r_dn.total) / (2.0 * bump_bps)
        )

    for i, ccp in enumerate(ccps):
        if not isinstance(ccp.survival_curve, SurvivalCurve):
            continue
        ccps_up = list(ccps)
        ccps_dn = list(ccps)
        ccps_up[i] = replace(
            ccp, survival_curve=_bump_survival_spread_bps(ccp.survival_curve, +bump_bps)
        )
        ccps_dn[i] = replace(
            ccp, survival_curve=_bump_survival_spread_bps(ccp.survival_curve, -bump_bps)
        )
        r_up = run(counterparties, ccps_up, own)
        r_dn = run(counterparties, ccps_dn, own)
        key = f"CCP:{ccp.ccp_id}"
        cva_cs01[key] = float((r_up.cva - r_dn.cva) / (2.0 * bump_bps))
        total_cs01[key] = float((r_up.total - r_dn.total) / (2.0 * bump_bps))

    dva_cs = 0.0
    if isinstance(own, SurvivalCurve):
        r_up = run(counterparties, ccps, _bump_survival_spread_bps(own, +bump_bps))
        r_dn = run(counterparties, ccps, _bump_survival_spread_bps(own, -bump_bps))
        dva_cs = float((r_up.dva - r_dn.dva) / (2.0 * bump_bps))
        total_cs01["OWN"] = float((r_up.total - r_dn.total) / (2.0 * bump_bps))
    elif isinstance(own, Counterparty) and isinstance(
        own.survival_curve, SurvivalCurve
    ):
        r_up = run(
            counterparties,
            ccps,
            replace(
                own,
                survival_curve=_bump_survival_spread_bps(own.survival_curve, +bump_bps),
            ),
        )
        r_dn = run(
            counterparties,
            ccps,
            replace(
                own,
                survival_curve=_bump_survival_spread_bps(own.survival_curve, -bump_bps),
            ),
        )
        dva_cs = float((r_up.dva - r_dn.dva) / (2.0 * bump_bps))
        total_cs01["OWN"] = float((r_up.total - r_dn.total) / (2.0 * bump_bps))

    return XVASensitivityResult(
        cva_cs01=cva_cs01,
        dva_cs01=dva_cs,
        total_cs01=total_cs01,
    )


def _scale_xva(res: XVAResult, factor: float) -> XVAResult:
    return XVAResult(
        unilateral_cva=res.unilateral_cva * factor,
        unilateral_dva=res.unilateral_dva * factor,
        cva=res.cva * factor,
        dva=res.dva * factor,
        cva_steps=res.cva_steps * factor,
        dva_steps=res.dva_steps * factor,
        measures=res.measures,
        fca_steps=res.fca_steps * factor,
        fba_steps=res.fba_steps * factor,
        mva_steps=res.mva_steps * factor,
        kva_steps=res.kva_steps * factor,
        collva_steps=res.collva_steps * factor,
        dfva_steps=res.dfva_steps * factor,
    )


def xva_sensitivities(
    portfolio: Portfolio,
    market,
    simulator,
    grid,
    n_paths: int,
    counterparties: Sequence[Counterparty] = (),
    own=None,
    *,
    ccps: Sequence[CCP] = (),
    currency: Currency | None = None,
    curve_keys: Sequence | None = None,
    pairs: Sequence[CurrencyPair] | None = None,
    bump_bps: float = 1.0,
    bump_rel: float = 1e-2,
    seed: int = 42,
    costs=None,
    ccp_costs=None,
    portfolio_costs: XVACosts | None = None,
    models=None,
    allow_mixed: bool = False,
    include_ccp_dva: bool = False,
) -> XVASensitivityResult:
    """Compute xVA CS01, CRN rate DV01, and CRN 1% FX delta."""
    from .xva import _combine

    rep_ccy = currency or market.risk_free_index.currency
    base_sim = simulator.simulate(market, grid, n_paths, measure="Q", seed=seed)
    base_val = portfolio.valuate_scenarios(base_sim, rep_ccy)

    cs_res = xva_cs01(
        base_val,
        counterparties,
        own,
        ccps=ccps,
        bump_bps=bump_bps,
        simulation=base_sim,
        costs=costs,
        ccp_costs=ccp_costs,
        portfolio_costs=portfolio_costs,
        positions=portfolio,
        allow_mixed=allow_mixed,
        include_ccp_dva=include_ccp_dva,
    )

    def run_market(m) -> XVAResult:
        sim = simulator.simulate(m, grid, n_paths, measure="Q", seed=seed)
        return XVACalculator.portfolio(
            portfolio,
            counterparties,
            own,
            ccps=ccps,
            simulation=sim,
            currency=rep_ccy,
            costs=costs,
            ccp_costs=ccp_costs,
            portfolio_costs=portfolio_costs,
            allow_mixed=allow_mixed,
            include_ccp_dva=include_ccp_dva,
        )

    c_keys = list(market.curves.keys()) if curve_keys is None else list(curve_keys)
    rate_dv01: dict[object, XVAResult] = {}
    for k in c_keys:
        m_up = _bump_market_curves(
            market, {k: lambda c, b=bump_bps: c.parallel_bump_bps(b)}, models=models
        )
        m_dn = _bump_market_curves(
            market, {k: lambda c, b=bump_bps: c.parallel_bump_bps(-b)}, models=models
        )
        diff = _combine((run_market(m_up), run_market(m_dn)), subtract=True)
        rate_dv01[k] = _scale_xva(diff, 1.0 / (2.0 * bump_bps))

    fx_pairs = (
        _discover_fx_pairs(portfolio, market, rep_ccy) if pairs is None else list(pairs)
    )
    fx_delta: dict[CurrencyPair, XVAResult] = {}
    for pair in fx_pairs:
        m_up = _bump_market_fx(market, pair, +bump_rel)
        m_dn = _bump_market_fx(market, pair, -bump_rel)
        diff = _combine((run_market(m_up), run_market(m_dn)), subtract=True)
        fx_delta[pair] = _scale_xva(diff, 0.01 / (2.0 * bump_rel))

    return XVASensitivityResult(
        cva_cs01=cs_res.cva_cs01,
        dva_cs01=cs_res.dva_cs01,
        total_cs01=cs_res.total_cs01,
        rate_dv01=rate_dv01,
        fx_delta=fx_delta,
    )


@dataclass(frozen=True)
class PortfolioRiskReport:
    """Unified portfolio MTM, market sensitivities, VaR/ES attribution, exposure, and xVA."""

    currency: Currency
    trade_ids: tuple[str, ...]
    mtm: float
    mtm_by_position: dict[str, float]
    dv01: CurveDV01Result
    fx_delta: FXDeltaResult
    key_rate_dv01: KeyRateDV01Result | None = None
    cs01: CS01Result | None = None
    jtd: JTDResult | None = None
    vega: VegaResult | None = None
    tail_risk: TailRisk | None = None
    risk_attribution: RiskAttribution | None = None
    exposures_by_counterparty: dict[str, ExposureProfile] = field(default_factory=dict)
    exposures_by_ccp: dict[str, ExposureProfile] = field(default_factory=dict)
    xva: XVAResult | None = None

    def to_records(self) -> list[dict]:
        rows = []
        for idx, tid in enumerate(self.trade_ids):
            row: dict[str, object] = {
                "trade_id": tid,
                "mtm": self.mtm_by_position[tid],
                "total_dv01": float(self.dv01.total_parallel_by_position[idx]),
            }
            for k, arr in self.dv01.by_position.items():
                row[f"dv01:{_format_key(k)}"] = float(arr[idx])
            for p, arr in self.fx_delta.by_position.items():
                row[f"fx_delta_1pct:{p}"] = float(arr[idx])
            if self.cs01 is not None:
                row["cs01"] = float(self.cs01.by_position[idx])
            if self.jtd is not None:
                row["jtd_loss"] = float(self.jtd.jtd_loss[idx])
            rows.append(row)
        return rows

    def to_dict(self) -> dict:
        out: dict[str, object] = {
            "currency": self.currency.value,
            "mtm": self.mtm,
            "dv01": self.dv01.to_dict(),
            "fx_delta": self.fx_delta.to_dict(),
        }
        if self.key_rate_dv01 is not None:
            out["key_rate_dv01"] = self.key_rate_dv01.to_dict()
        if self.cs01 is not None:
            out["cs01"] = self.cs01.to_dict()
        if self.jtd is not None:
            out["jtd"] = self.jtd.to_dict()
        if self.vega is not None:
            out["vega"] = self.vega.to_dict()
        if self.tail_risk is not None:
            out["tail_risk"] = {
                "var": self.tail_risk.var,
                "expected_shortfall": self.tail_risk.expected_shortfall,
                "confidence": self.tail_risk.confidence,
                "observations": self.tail_risk.observations,
            }
        if self.risk_attribution is not None:
            out["risk_attribution"] = self.risk_attribution.to_dict()
        if self.xva is not None:
            out["xva"] = {
                "cva": self.xva.cva,
                "dva": self.xva.dva,
                "fva": self.xva.fva,
                "collva": self.xva.collva,
                "mva": self.xva.mva,
                "kva": self.xva.kva,
                "dfva": self.xva.dfva,
                "total": self.xva.total,
            }
        return out


def build_portfolio_risk_report(
    portfolio: Portfolio,
    market,
    currency: Currency,
    *,
    counterparties: Sequence[Counterparty] = (),
    ccps: Sequence[CCP] = (),
    own=None,
    models=None,
    valuation_p=None,
    valuation_q=None,
    simulation_q=None,
    confidence: float = 0.99,
    key_rate_tenors: Sequence[date | str] | None = None,
    include_vega: bool = True,
    include_cs01: bool = True,
    include_jtd: bool = True,
    include_uf: bool = False,
    costs=None,
    ccp_costs=None,
    portfolio_costs: XVACosts | None = None,
    allow_mixed: bool = False,
    include_ccp_dva: bool = False,
) -> PortfolioRiskReport:
    """Assemble a unified MTM, Greeks, VaR/ES, Exposure, and xVA report."""
    mtm_vec = portfolio.values(market, currency)
    mtm_by_pos = {tid: float(v) for tid, v in zip(portfolio.ids, mtm_vec)}

    dv01_res = portfolio_dv01(
        portfolio, market, currency, models=models, include_convexity=True
    )
    fx_res = portfolio_fx_delta(
        portfolio, market, currency, include_gamma=True, include_uf=include_uf
    )
    krd_res = (
        portfolio_key_rate_dv01(
            portfolio, market, currency, tenors=key_rate_tenors, models=models
        )
        if key_rate_tenors is not None
        else None
    )
    cs_res = portfolio_cs01(portfolio, market, currency) if include_cs01 else None
    jtd_res = portfolio_jtd(portfolio, market, currency) if include_jtd else None
    vega_res = portfolio_vega(portfolio, market, currency) if include_vega else None

    tail_res = None
    attr_res = None
    if valuation_p is not None:
        tail_res = portfolio_risk(valuation_p, confidence)
        attr_res = portfolio_risk_attribution(valuation_p, confidence)

    exp_cp: dict[str, ExposureProfile] = {}
    exp_ccp: dict[str, ExposureProfile] = {}
    xva_res = None
    if (valuation_q is not None or simulation_q is not None) and (
        counterparties or ccps
    ):
        val_q = (
            valuation_q
            if valuation_q is not None
            else portfolio.valuate_scenarios(simulation_q, currency)
        )
        from .ccp import resolve_clearing_topology

        topo = resolve_clearing_topology(
            val_q, counterparties, ccps, positions=portfolio
        )
        for cid, (_, sets) in topo.bilateral.items():
            exp_cp[cid] = ExposureCalculator.calculate(
                val_q, sets, simulation=simulation_q
            )
        for cid, (_, acct_pairs) in topo.cleared.items():
            exp_ccp[cid] = ExposureCalculator.calculate(
                val_q, tuple(ns for _, ns in acct_pairs), simulation=simulation_q
            )
        xva_res = XVACalculator.portfolio(
            val_q,
            counterparties,
            own,
            ccps=ccps,
            simulation=simulation_q,
            costs=costs,
            ccp_costs=ccp_costs,
            portfolio_costs=portfolio_costs,
            positions=portfolio,
            allow_mixed=allow_mixed,
            include_ccp_dva=include_ccp_dva,
        )

    return PortfolioRiskReport(
        currency=currency,
        trade_ids=portfolio.ids,
        mtm=float(np.sum(mtm_vec)),
        mtm_by_position=mtm_by_pos,
        dv01=dv01_res,
        fx_delta=fx_res,
        key_rate_dv01=krd_res,
        cs01=cs_res,
        jtd=jtd_res,
        vega=vega_res,
        tail_risk=tail_res,
        risk_attribution=attr_res,
        exposures_by_counterparty=exp_cp,
        exposures_by_ccp=exp_ccp,
        xva=xva_res,
    )
