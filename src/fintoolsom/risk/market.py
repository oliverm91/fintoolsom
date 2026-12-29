"""Economic loss quantiles, risk attribution, and deterministic stress tests."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field
import numpy as np
from ..market import FX_Rate


@dataclass(frozen=True)
class TailRisk:
    var: float
    expected_shortfall: float
    confidence: float
    observations: int


@dataclass(frozen=True)
class RiskAttribution:
    """Standalone, component (additive), and incremental VaR/ES by trade or group."""

    portfolio: TailRisk
    standalone: dict[str, TailRisk]
    component_var: dict[str, float]
    component_es: dict[str, float]
    incremental_var: dict[str, float]
    incremental_es: dict[str, float]

    def to_records(self) -> list[dict]:
        return [
            {
                "group": k,
                "standalone_var": self.standalone[k].var,
                "standalone_es": self.standalone[k].expected_shortfall,
                "component_var": self.component_var[k],
                "component_es": self.component_es[k],
                "incremental_var": self.incremental_var[k],
                "incremental_es": self.incremental_es[k],
            }
            for k in self.standalone
        ]

    def to_dict(self) -> dict:
        return {
            "portfolio": {
                "var": self.portfolio.var,
                "expected_shortfall": self.portfolio.expected_shortfall,
                "confidence": self.portfolio.confidence,
                "observations": self.portfolio.observations,
            },
            "groups": self.to_records(),
        }


def _tail_weights(loss: np.ndarray, confidence: float):
    """Order indices, VaR index, and exact ES tail weights for 1-D loss sample."""
    n = len(loss)
    order = np.argsort(-loss, kind="mergesort")
    size = n * (1.0 - confidence)
    whole = int(np.floor(size))
    var_pos = min(n - 1, n - int(np.ceil(confidence * n)))
    weights = np.zeros(n, dtype=float)
    if whole > 0:
        weights[order[:whole]] = 1.0 / size
    frac = size - whole
    if frac > 0.0:
        weights[order[min(whole, n - 1)]] += frac / size
    return order, var_pos, weights


def tail_risk(pnl, confidence=0.99):
    """Empirical quantile of loss. Fractional mass at VaR for an exact tail size."""
    loss = -np.asarray(pnl, float)
    if (
        loss.ndim != 1
        or not len(loss)
        or not np.isfinite(loss).all()
        or not 0 < confidence < 1
    ):
        raise ValueError("Expected a finite P&L sample and confidence between 0 and 1")
    order, var_pos, weights = _tail_weights(loss, confidence)
    var = float(loss[order[var_pos]])
    es = float(np.dot(weights, loss))
    return TailRisk(var, es, confidence, len(loss))


def portfolio_risk(valuation, confidence=0.99, *, horizon=None, allow_q=False):
    if valuation.measure != "P" and not allow_q:
        raise ValueError("Economic risk requires P paths or explicit allow_q=True")
    row = -1 if horizon is None else valuation.dates.index(horizon)
    return tail_risk(valuation.pnl[row], confidence)


def portfolio_risk_attribution(
    valuation,
    confidence: float = 0.99,
    *,
    groups: Mapping[str, str] | None = None,
    horizon=None,
    allow_q: bool = False,
) -> RiskAttribution:
    """Decompose portfolio VaR and Expected Shortfall across trades or groups.

    * ``component_es`` is the exact Euler/tail-expectation decomposition satisfying
      ``sum(component_es.values()) == portfolio.expected_shortfall``.
    * ``component_var`` is the conditional contribution at the VaR order statistic
      satisfying ``sum(component_var.values()) == portfolio.var``.
    * ``incremental_var`` and ``incremental_es`` measure ``risk(full) - risk(full - g)``.
    """
    if valuation.measure != "P" and not allow_q:
        raise ValueError("Economic risk requires P paths or explicit allow_q=True")
    row = (
        len(valuation.dates) - 1 if horizon is None else valuation.dates.index(horizon)
    )

    df = valuation.cash_discounts
    # Exact per-trade P&L including reinvested cash flows through `row`:
    # sum_c trade_pnl[c] == valuation.pnl[row].
    n_paths = valuation.mtm.shape[1]
    grouped_pnl: dict[str, np.ndarray] = {}
    for col, tid in enumerate(valuation.ids):
        label = tid if groups is None else groups[tid]
        reinvested_cash = (
            np.sum(valuation.flows[: row + 1, :, col] * df[: row + 1], axis=0) / df[row]
        )
        t_pnl = (
            valuation.mtm[row, :, col]
            - valuation.mtm[0, :, col]
            + reinvested_cash
            - (valuation.flows[0, :, col] if row >= 0 else 0.0)
        )
        # Note: row 0 flows are already inside valuation.cash[0] = flows[0];
        # valuation.pnl[row] = open_mtm[row] + cash[row] - open_mtm[0] - cash[0].
        if label in grouped_pnl:
            grouped_pnl[label] = grouped_pnl[label] + t_pnl
        else:
            grouped_pnl[label] = np.array(t_pnl, dtype=float, copy=True)

    total_pnl = np.zeros(n_paths, dtype=float)
    for arr in grouped_pnl.values():
        total_pnl += arr
    total_loss = -total_pnl

    port_risk = tail_risk(total_pnl, confidence)
    order, var_pos, weights = _tail_weights(total_loss, confidence)
    var_idx = order[var_pos]

    standalone: dict[str, TailRisk] = {}
    component_es: dict[str, float] = {}
    component_var: dict[str, float] = {}
    incremental_var: dict[str, float] = {}
    incremental_es: dict[str, float] = {}

    for label, g_pnl in grouped_pnl.items():
        g_loss = -g_pnl
        standalone[label] = tail_risk(g_pnl, confidence)
        component_es[label] = float(np.dot(weights, g_loss))
        component_var[label] = float(g_loss[var_idx])
        without = tail_risk(total_pnl - g_pnl, confidence)
        incremental_var[label] = float(port_risk.var - without.var)
        incremental_es[label] = float(
            port_risk.expected_shortfall - without.expected_shortfall
        )

    return RiskAttribution(
        portfolio=port_risk,
        standalone=standalone,
        component_var=component_var,
        component_es=component_es,
        incremental_var=incremental_var,
        incremental_es=incremental_es,
    )


def _shallow_clone_market(market, *, clone_fx_pairs=()):
    """Lightweight Market copy: shallow-copies curves and only touched FX histories."""
    result = copy(market)
    result.history = None
    result.curves = market.curves.copy()
    if clone_fx_pairs:
        fx_hist = market.fx_history.copy()
        for pair in clone_fx_pairs:
            for p in (pair, pair.invert()):
                if p in fx_hist:
                    fx_hist[p] = fx_hist[p].copy()
        result.fx_history = fx_hist
    return result


@dataclass(frozen=True)
class StressScenario:
    name: str
    curve_bps: dict = field(default_factory=dict)
    fx_returns: dict = field(default_factory=dict)

    def apply(self, market, models=None):
        """Parallel continuous-zero shifts. With a model graph, shock residuals."""
        if (
            not self.name
            or not np.isfinite(
                [*self.curve_bps.values(), *self.fx_returns.values()]
            ).all()
        ):
            raise ValueError("Invalid scenario")
        result = _shallow_clone_market(market, clone_fx_pairs=self.fx_returns.keys())
        factors = models.extract(result) if models else {}
        for key, bump in self.curve_bps.items():
            if key in factors:
                factors[key] = factors[key].parallel_bump_bps(bump)
            else:
                result.set_curve(key, result.curves[key].parallel_bump_bps(bump))
        if models:
            for k, c in models.reconstruct(factors).items():
                result.set_curve(k, c)
        for pair, shock in self.fx_returns.items():
            if (
                shock <= -1
                or pair.invert() in self.fx_returns
                or market.get_fx_known_until(pair) > market.t
            ):
                raise ValueError("Invalid shock, inverse pair or published path")
            result.add_fx_rate(
                market.t,
                FX_Rate(pair, market.get_fx_rate(market.t, pair).value * (1 + shock)),
            )
        return result


def stress_test(portfolio, market, currency, scenarios, *, models=None):
    """Return per-position P&L by scenario name in portfolio order."""
    base = portfolio.values(market, currency)
    out = {}
    for s in scenarios:
        if s.name in out:
            raise ValueError("Duplicate scenario name")
        out[s.name] = portfolio.values(s.apply(market, models), currency) - base
    return out
