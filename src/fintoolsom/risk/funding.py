"""Funding, posted initial margin and capital costs on clean exposure paths."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import exprel

from ..market import CurveKey
from ..rates import Curve, DAY_BASE
from .capital import CapitalModel, PortfolioCapitalModel, extract_capital_models
from .exposure import ExposureProfile


Balance = ArrayLike | Callable[[ExposureProfile], ArrayLike]
CapitalInput = Balance | CapitalModel | Sequence[CapitalModel]
Spread = ArrayLike | Curve | CurveKey


def _profile(value, name, shape, *, nonnegative=False):
    """Validate date/path axes and return the opening value of each interval."""
    rows, paths = shape
    values = np.asarray(value, float)
    if not np.isfinite(values).all() or (nonnegative and np.any(values < 0)):
        raise ValueError(f"Invalid {name} values")
    if values.ndim == 0:
        return values
    if values.ndim == 1:
        values = values[:, None]
    if (
        values.ndim != 2
        or len(values) not in (rows, rows - 1)
        or values.shape[1] not in (1, paths)
    ):
        raise ValueError(f"Expected {name} by date or interval, optionally by path")
    return values[: rows - 1]


def _time_weight(dt, discounts, hazard, survival):
    """Exact PV time weight for flat short rates and intensities per interval."""
    discount_change = np.diff(np.log(discounts), axis=0)
    return (
        dt
        * survival[:-1]
        * discounts[:-1]
        * exprel(discount_change - hazard)
    )


def _forward_spreads_grid(
    source, name, dates, discounts, measure, currency, simulation, dt
):
    """Annual continuous forward spread, or realized spread over the cash account."""
    if isinstance(source, Curve):
        if source.curve_date != dates[0]:
            raise ValueError(f"Unaligned {name} curve date")
        dfs = source.get_dfs(dates)[:, None]
    elif isinstance(source, CurveKey):
        if (
            simulation is None
            or (simulation.initial_market.t, *simulation.dates) != dates
            or simulation.n_paths != discounts.shape[1]
            or simulation.measure != measure
            or source.currency != currency
        ):
            raise ValueError(
                f"Supply a matching simulation and reporting currency for {name}"
            )
        index = simulation.initial_market.risk_free_index
        base = index if index.currency == source.currency else source.currency
        accounts = simulation.discounts
        if source not in accounts or base not in accounts:
            raise ValueError(f"Missing simulated account for {name}")
        dfs = np.ones_like(discounts)
        for i, day in enumerate(simulation.dates, 1):
            dfs[i] = accounts[source][day] / accounts[base][day]
    else:
        return _profile(source, name, discounts.shape)
    if not np.isfinite(dfs).all() or np.any(dfs <= 0):
        raise ValueError(f"Invalid discount factors for {name}")
    return -np.diff(np.log(dfs), axis=0) / dt


def _forward_spreads(source, name, exposure, simulation, dt):
    return _forward_spreads_grid(
        source,
        name,
        exposure.dates,
        exposure.discounts,
        exposure.measure,
        exposure.currency,
        simulation,
        dt,
    )


def integrate_capital(
    amount,
    cost_of_capital,
    *,
    dates,
    discounts,
    measure,
    currency,
    hazard,
    survival,
    simulation=None,
    name="capital",
):
    """Integrate an opening capital balance against discount, survival, and rate."""
    dt = np.diff([d.toordinal() for d in dates])[:, None] / DAY_BASE
    weight = _time_weight(dt, discounts, hazard, survival)
    rate = _forward_spreads_grid(
        cost_of_capital,
        "cost of capital",
        dates,
        discounts,
        measure,
        currency,
        simulation,
        dt,
    )
    balance = _profile(amount, name, discounts.shape, nonnegative=True)
    return (weight * balance * rate).mean(axis=1)


@dataclass(frozen=True, kw_only=True)
class XVACosts:
    """Annual decimal rates and outstanding balances in reporting currency.

    A rate can be a scalar, a time series, a date-by-path array, a spread
    curve, or a simulated all-in CurveKey over the reporting cash account.
    Balances also accept a function of the current ExposureProfile. Capital
    further accepts a CapitalModel or sequence of CapitalModel instances.
    Use posted, segregated IM and the net annual cost of holding capital.
    """

    borrowing_spread: Spread | None = None
    lending_spread: Spread | None = None
    initial_margin: Balance | None = None
    margin_spread: Spread | None = None
    capital: CapitalInput | None = None
    cost_of_capital: Spread | None = None

    def __post_init__(self):
        if (self.capital is None) != (self.cost_of_capital is None):
            raise ValueError("Supply capital and cost_of_capital together")
        if self.margin_spread is not None and self.initial_margin is None:
            raise ValueError("Supply posted initial_margin with margin_spread")
        if (
            self.initial_margin is not None
            and self.margin_spread is None
            and self.borrowing_spread is None
        ):
            raise ValueError("Initial margin requires a margin or borrowing spread")
        models = extract_capital_models(self.capital)
        if models is not None:
            object.__setattr__(self, "capital", models)

    @property
    def capital_models(self) -> tuple[CapitalModel, ...] | None:
        return extract_capital_models(self.capital)

    @property
    def has_portfolio_capital(self) -> bool:
        models = self.capital_models
        return bool(models and any(isinstance(m, PortfolioCapitalModel) for m in models))

    def split_portfolio_capital(self) -> tuple["XVACosts | None", "XVACosts | None"]:
        """Separate portfolio-level capital models from per-counterparty costs."""
        models = self.capital_models
        if not models or not any(isinstance(m, PortfolioCapitalModel) for m in models):
            return self, None
        cp_models = tuple(
            m for m in models if not isinstance(m, PortfolioCapitalModel)
        )
        pf_models = tuple(m for m in models if isinstance(m, PortfolioCapitalModel))
        has_other = any(
            getattr(self, field) is not None
            for field in (
                "borrowing_spread",
                "lending_spread",
                "initial_margin",
                "margin_spread",
            )
        )
        if has_other or cp_models:
            cp_costs = XVACosts(
                borrowing_spread=self.borrowing_spread,
                lending_spread=self.lending_spread,
                initial_margin=self.initial_margin,
                margin_spread=self.margin_spread,
                capital=cp_models or None,
                cost_of_capital=self.cost_of_capital if cp_models else None,
            )
        else:
            cp_costs = None
        pf_costs = XVACosts(capital=pf_models, cost_of_capital=self.cost_of_capital)
        return cp_costs, pf_costs

    def steps(self, exposure, hazard, survival, simulation, *, include_capital=True):
        """Integrate left balances against log-linear discount and joint survival."""
        dt = np.diff([d.toordinal() for d in exposure.dates])[:, None] / DAY_BASE
        weight = _time_weight(dt, exposure.discounts, hazard, survival)

        def rate(source, name):
            return _forward_spreads(source, name, exposure, simulation, dt)

        def charge(amount, spread, name):
            if amount is None:
                return np.zeros(len(dt))
            if callable(amount):
                amount = amount(exposure)
            balance = _profile(amount, name, exposure.positive.shape, nonnegative=True)
            return (weight * balance * spread).mean(axis=1)

        borrowing = 0.0
        if self.borrowing_spread is not None or self.lending_spread is not None:
            if exposure.funding_positive is None:
                raise ValueError("Collateralized FVA requires settled funding paths")
            if self.borrowing_spread is not None:
                borrowing = rate(self.borrowing_spread, "borrowing spread")
            lending = (
                borrowing
                if self.lending_spread is None
                else rate(self.lending_spread, "lending spread")
            )
            fca = (weight * exposure.funding_positive[:-1] * borrowing).mean(axis=1)
            fba = (weight * -exposure.funding_negative[:-1] * lending).mean(axis=1)
        else:
            fca, fba = np.zeros(len(dt)), np.zeros(len(dt))

        margin_rate = (
            borrowing
            if self.margin_spread is None
            else rate(self.margin_spread, "margin spread")
        )
        mva = charge(self.initial_margin, margin_rate, "initial margin")

        if not include_capital or self.capital is None:
            kva = np.zeros(len(dt))
        elif self.capital_models is not None:
            raise TypeError("Evaluate CapitalModel via XVACalculator")
        else:
            capital_rate = rate(self.cost_of_capital, "cost of capital")
            kva = charge(self.capital, capital_rate, "capital")
        return fca, fba, mva, kva
