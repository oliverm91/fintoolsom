"""Economic loss quantiles and deterministic, full-revaluation stress tests."""

from copy import deepcopy
from dataclasses import dataclass, field
import numpy as np
from ..market import FX_Rate


@dataclass(frozen=True)
class TailRisk:
    var: float
    expected_shortfall: float
    confidence: float
    observations: int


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
    worst = np.sort(loss)[::-1]
    size = len(loss) * (1 - confidence)
    whole = int(np.floor(size))
    var = worst[min(len(loss) - 1, len(loss) - int(np.ceil(confidence * len(loss))))]
    es = (
        worst[:whole].sum() + (size - whole) * worst[min(whole, len(loss) - 1)]
    ) / size
    return TailRisk(float(var), float(es), confidence, len(loss))


def portfolio_risk(valuation, confidence=0.99, *, horizon=None, allow_q=False):
    if valuation.measure != "P" and not allow_q:
        raise ValueError("Economic risk requires P paths or explicit allow_q=True")
    row = -1 if horizon is None else valuation.dates.index(horizon)
    return tail_risk(valuation.pnl[row], confidence)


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
        result = deepcopy(market)
        result.history = None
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
