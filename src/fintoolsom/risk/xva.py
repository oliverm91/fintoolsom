"""Bilateral default losses and running costs on the same clean valuation grid."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import exprel

from ..credit import DefaultScenarios, SurvivalCurve
from ..portfolio import BondPosition, Portfolio, Position, ScenarioValuation
from ..rates import DAY_BASE
from .capital import (
    CounterpartyCapitalContext,
    CounterpartyCapitalModel,
    InstrumentCapitalContext,
    InstrumentCapitalModel,
    PortfolioCapitalContext,
    PortfolioCapitalModel,
)
from .exposure import Counterparty, ExposureCalculator, ExposureProfile, NettingSet
from .funding import XVACosts, _time_weight, integrate_capital


@dataclass(frozen=True)
class XVAResult:
    unilateral_cva: float
    unilateral_dva: float
    cva: float
    dva: float
    cva_steps: np.ndarray
    dva_steps: np.ndarray
    measures: tuple
    fca_steps: np.ndarray | None = None
    fba_steps: np.ndarray | None = None
    mva_steps: np.ndarray | None = None
    kva_steps: np.ndarray | None = None
    by_counterparty: dict[str, "XVAResult"] | None = None
    kva_steps_by_model: dict[str, np.ndarray] | None = None
    collva_steps: np.ndarray | None = None

    def __post_init__(self):
        for name in (
            "fca_steps",
            "fba_steps",
            "mva_steps",
            "kva_steps",
            "collva_steps",
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.zeros_like(self.cva_steps))

    @property
    def bcva(self):
        return self.dva - self.cva

    @property
    def fca(self):
        return float(self.fca_steps.sum())

    @property
    def fba(self):
        return float(self.fba_steps.sum())

    @property
    def fva(self):
        """Signed funding adjustment added to clean value."""
        return self.fba - self.fca

    @property
    def fva_steps(self):
        return self.fba_steps - self.fca_steps

    @property
    def collva(self):
        """Signed collateral adjustment relative to clean discounting."""
        return float(self.collva_steps.sum())

    @property
    def mva(self):
        return float(self.mva_steps.sum())

    @property
    def kva(self):
        return float(self.kva_steps.sum())

    @property
    def kva_by_model(self) -> dict[str, float]:
        if not self.kva_steps_by_model:
            return {}
        return {
            name: float(steps.sum())
            for name, steps in self.kva_steps_by_model.items()
        }

    @property
    def total(self):
        """Signed adjustment to clean value, with MVA and KVA quoted as costs."""
        return self.bcva + self.fva + self.collva - self.mva - self.kva

    @property
    def total_steps(self):
        return (
            self.dva_steps
            - self.cva_steps
            + self.fva_steps
            + self.collva_steps
            - self.mva_steps
            - self.kva_steps
        )

    @property
    def market_consistent_measures(self):
        return set(self.measures) == {"Q"}


def _combine_model_steps(results, *, subtract=False):
    if not any(r.kva_steps_by_model for r in results):
        return None
    template = np.zeros_like(results[0].cva_steps)
    keys = []
    seen = set()
    for r in results:
        for k in r.kva_steps_by_model or ():
            if k not in seen:
                seen.add(k)
                keys.append(k)
        if not r.kva_steps_by_model and np.any(r.kva_steps != 0):
            if "capital" not in seen:
                seen.add("capital")
                keys.append("capital")
    combined = {}
    for k in keys:
        vals = []
        for r in results:
            if r.kva_steps_by_model and k in r.kva_steps_by_model:
                vals.append(r.kva_steps_by_model[k])
            elif (
                k == "capital"
                and not r.kva_steps_by_model
                and np.any(r.kva_steps != 0)
            ):
                vals.append(r.kva_steps)
            else:
                vals.append(template)
        combined[k] = vals[0] - vals[1] if subtract else sum(vals)
    return combined


def _combine(results, *, subtract=False, by_counterparty=None):
    """Aggregate aligned results, or take a full-minus-remaining difference."""

    def combine(name):
        values = [getattr(result, name) for result in results]
        return values[0] - values[1] if subtract else sum(values)

    measures = (
        results[0].measures
        if subtract
        else tuple(measure for result in results for measure in result.measures)
    )
    return XVAResult(
        combine("unilateral_cva"),
        combine("unilateral_dva"),
        combine("cva"),
        combine("dva"),
        combine("cva_steps"),
        combine("dva_steps"),
        measures,
        combine("fca_steps"),
        combine("fba_steps"),
        combine("mva_steps"),
        combine("kva_steps"),
        by_counterparty,
        _combine_model_steps(results, subtract=subtract),
        combine("collva_steps"),
    )


def _has_capital_models(costs, portfolio_costs=None) -> bool:
    if portfolio_costs is not None and portfolio_costs.capital_models is not None:
        return True
    if isinstance(costs, Mapping):
        return any(
            c is not None and c.capital_models is not None for c in costs.values()
        )
    return costs is not None and costs.capital_models is not None


def _positions_map(book) -> dict[str, Position | BondPosition]:
    if book is None or isinstance(book, (ScenarioValuation, ExposureProfile)):
        return {}
    if isinstance(book, Portfolio):
        return dict(zip(book.ids, book.positions))
    if isinstance(book, Mapping):
        return {
            k: (
                v
                if isinstance(v, (Position, BondPosition))
                else Position(v, trade_id=k)
            )
            for k, v in book.items()
        }
    pos = book if isinstance(book, (Position, BondPosition)) else Position(book)
    return {pos.trade_id or "0": pos}


def _portfolio_from_map(pos_map: Mapping[str, Position | BondPosition]):
    if not pos_map:
        return None
    return Portfolio(replace(pos, trade_id=k) for k, pos in pos_map.items())


def _resolve_positions(book, positions, trade_ids=None):
    if isinstance(book, Portfolio):
        if positions is not None and positions is not book:
            raise ValueError(
                "Pass positions either as the book or via positions, not both"
            )
        pos_map = dict(zip(book.ids, book.positions))
    elif isinstance(book, (ScenarioValuation, ExposureProfile)):
        if positions is None:
            return {}
        pos_map = _positions_map(positions)
    else:
        if positions is not None:
            raise ValueError(
                "Pass positions either as the book or via positions, not both"
            )
        pos_map = _positions_map(book)

    if trade_ids is not None and pos_map:
        missing = set(trade_ids) - set(pos_map)
        if missing:
            raise KeyError(next(iter(missing)))
        return {k: pos_map[k] for k in trade_ids}
    return pos_map


def _valuation(book, simulation, currency, sets, *, separate=None, collapse=True):
    """Collapse netted trades while marking, keeping an incremental trade apart."""
    if isinstance(book, ScenarioValuation):
        if currency is not None and currency != book.currency:
            raise ValueError("Valuation currency differs from requested currency")
        return book, sets
    if simulation is None:
        raise ValueError("Supply a simulation for a portfolio or instrument")
    if not sets:
        return book.valuate_scenarios(simulation, currency), sets

    # Clean collateral carry is trade-specific even inside a close-out set.
    if not collapse or any(g.csa and g.csa.eligible_collateral for g in sets):
        needed = set()
        for group in sets:
            for k in group.trade_ids:
                if k in needed:
                    raise ValueError("Overlapping netting sets")
                needed.add(k)
        missing = needed - set(book.ids)
        if missing:
            raise KeyError(next(iter(missing)))
        if len(needed) != len(book.ids):
            book = Portfolio(
                replace(position, trade_id=k)
                for k, position in zip(book.ids, book.positions)
                if k in needed
            )
        return book.valuate_scenarios(simulation, currency), tuple(sets)

    labels = {}
    collapsed = []
    for group in sets:
        bucket = next((k for k in group.trade_ids if k != separate), separate)
        for k in group.trade_ids:
            if k in labels:
                raise ValueError("Overlapping netting sets")
            labels[k] = bucket if group.close_out_netting and k != separate else k
        ids = tuple(dict.fromkeys(labels[k] for k in group.trade_ids))
        collapsed.append(replace(group, trade_ids=ids))
    missing = labels.keys() - set(book.ids)
    if missing:
        raise KeyError(next(iter(missing)))
    if len(labels) != len(book.ids):
        # Preserve generated IDs when selecting positions from an unnamed book.
        book = Portfolio(
            replace(position, trade_id=k)
            for k, position in zip(book.ids, book.positions)
            if k in labels
        )
    values = book.valuate_scenarios(simulation, currency, groups=labels)
    return values, tuple(collapsed)


def _select(book, sets, trade_id):
    """Select a single position before valuation and keep its own legal terms."""
    if isinstance(sets, NettingSet):
        sets = (sets,)
    elif sets is not None:
        sets = tuple(sets)

    if isinstance(book, (Portfolio, ScenarioValuation)):
        if trade_id is None:
            return book, sets
        if trade_id not in book.ids:
            raise KeyError(trade_id)
    else:
        position = (
            book if isinstance(book, (Position, BondPosition)) else Position(book)
        )
        if trade_id is not None and position.trade_id not in (None, trade_id):
            raise ValueError("Position and requested trade_id differ")
        trade_id = trade_id or position.trade_id
        if trade_id is None and sets is not None:
            if len(sets) != 1 or len(sets[0].trade_ids) != 1:
                raise ValueError("Supply trade_id to identify the individual trade")
            trade_id = sets[0].trade_ids[0]
        book = Portfolio([replace(position, trade_id=trade_id)])

    if sets is None:
        return book, (NettingSet((trade_id,)),) if trade_id is not None else None
    matches = [group for group in sets if trade_id in group.trade_ids]
    if not matches:
        raise KeyError(trade_id)
    if len(matches) > 1:
        raise ValueError("Overlapping netting sets")
    return book, (replace(matches[0], trade_ids=(trade_id,)),)


def _credit_inputs(item, exposure, measures):
    if isinstance(item, Counterparty):
        item = item.survival_curve
    if item is None:
        return (
            np.ones((len(exposure.dates), 1)),
            np.zeros((len(exposure.dates) - 1, 1)),
            0.0,
        )
    if isinstance(item, DefaultScenarios):
        if (
            item.dates != exposure.dates
            or item.survival.shape != exposure.positive.shape
        ):
            raise ValueError("Default paths and exposures must align")
        curve = item.curve
        survival = item.survival
        if np.any(survival <= 0):
            raise ValueError("Zero conditional survival on grid")
        hazard = -np.diff(np.log(survival), axis=0)
    elif isinstance(item, SurvivalCurve):
        curve = item
        cumulative = curve.cumulative_hazard(exposure.dates)[:, None]
        survival = np.exp(-cumulative)
        hazard = np.diff(cumulative, axis=0)
    else:
        raise ValueError("Supply an explicit default curve")
    if curve.curve_date != exposure.dates[0]:
        raise ValueError("Unaligned credit as-of date")
    measures.append(curve.measure)
    return survival, hazard, 1 - curve.recovery_rate


def _survival_inputs(mode, sc, hc, so, ho, n_dates):
    if mode == "joint":
        return sc * so, hc + ho
    if mode == "own":
        return so, ho
    if mode == "none":
        return np.ones((n_dates, 1)), np.zeros((n_dates - 1, 1))
    raise ValueError(f"Invalid capital survival mode {mode!r}")


def _add_model_steps(target: dict[str, np.ndarray], name: str, steps: np.ndarray):
    if name in target:
        target[name] = target[name] + steps
    else:
        target[name] = steps


def _validate_portfolio_costs(portfolio_costs):
    if portfolio_costs is None:
        return None
    if not isinstance(portfolio_costs, XVACosts):
        raise TypeError("Supply XVACosts for portfolio_costs")
    for field in (
        "borrowing_spread",
        "lending_spread",
        "initial_margin",
        "margin_spread",
    ):
        if getattr(portfolio_costs, field) is not None:
            raise ValueError(
                "portfolio_costs only supports portfolio capital and cost_of_capital"
            )
    if portfolio_costs.capital is None:
        return None
    models = portfolio_costs.capital_models
    if models is not None:
        if not all(isinstance(m, PortfolioCapitalModel) for m in models):
            raise TypeError(
                "portfolio_costs only accepts PortfolioCapitalModel instances"
            )
    elif callable(portfolio_costs.capital):
        raise TypeError(
            "portfolio_costs requires a PortfolioCapitalModel or array balance"
        )
    return portfolio_costs


def _evaluate_capital_models(
    models,
    cost_of_capital,
    *,
    exposure,
    valuation,
    positions,
    sets,
    counterparty,
    sc,
    hc,
    so,
    ho,
    simulation,
):
    n_steps = len(exposure.dates) - 1
    total_kva = np.zeros(n_steps, dtype=float)
    by_model: dict[str, np.ndarray] = {}
    cp_obj = counterparty if isinstance(counterparty, Counterparty) else None
    active_sets = (
        tuple(sets)
        if sets is not None
        else (cp_obj.netting_sets if cp_obj is not None else ())
    )
    cp_for_ctx = (
        replace(cp_obj, netting_sets=active_sets)
        if cp_obj is not None and active_sets
        else cp_obj
    )

    for model in models:
        mode = model.validate_survival()
        surv, haz = _survival_inputs(mode, sc, hc, so, ho, len(exposure.dates))
        if isinstance(model, InstrumentCapitalModel):
            if active_sets:
                trade_to_ns = {
                    tid: ns for ns in active_sets for tid in ns.trade_ids
                }
                trade_ids = tuple(trade_to_ns.keys())
            elif valuation is not None:
                trade_to_ns = {}
                trade_ids = valuation.ids
            elif positions:
                trade_to_ns = {}
                trade_ids = tuple(positions.keys())
            else:
                trade_to_ns = {}
                trade_ids = ("0",)
            if valuation is None and len(trade_ids) > 1:
                raise ValueError(
                    "InstrumentCapitalModel requires a Portfolio, Position, "
                    "or ScenarioValuation when pricing multiple trades"
                )
            model_steps = np.zeros(n_steps, dtype=float)
            id_to_col = (
                {k: i for i, k in enumerate(valuation.ids)}
                if valuation is not None
                else {}
            )
            for tid in trade_ids:
                pos = positions.get(tid)
                ns = trade_to_ns.get(tid)
                if valuation is not None:
                    mtm = valuation.mtm[:, :, id_to_col[tid]]
                    if len(trade_ids) == 1:
                        trade_exp = exposure
                    elif ns is not None and len(ns.trade_ids) == 1 and ns.csa is not None:
                        trade_exp = ExposureCalculator.calculate(
                            valuation, ns, simulation=simulation
                        )
                    else:
                        trade_exp = ExposureProfile(
                            valuation.dates,
                            np.maximum(mtm, 0.0),
                            np.minimum(mtm, 0.0),
                            valuation.discounts,
                            valuation.measure,
                            currency=valuation.currency,
                        )
                else:
                    trade_exp = exposure
                    mtm = exposure.positive + exposure.negative
                ctx = InstrumentCapitalContext(
                    trade_id=tid,
                    position=pos,
                    exposure=trade_exp,
                    mtm=mtm,
                    counterparty=cp_for_ctx,
                    netting_set=ns,
                    simulation=simulation,
                )
                amount = model.capital(ctx)
                model_steps += integrate_capital(
                    amount,
                    cost_of_capital,
                    dates=trade_exp.dates,
                    discounts=trade_exp.discounts,
                    measure=trade_exp.measure,
                    currency=trade_exp.currency,
                    hazard=haz,
                    survival=surv,
                    simulation=simulation,
                    name=model.name,
                )
        elif isinstance(model, CounterpartyCapitalModel):
            ctx = CounterpartyCapitalContext(
                counterparty=cp_for_ctx,
                exposure=exposure,
                positions=positions,
                netting_sets=active_sets,
                valuation=valuation,
                simulation=simulation,
            )
            amount = model.capital(ctx)
            model_steps = integrate_capital(
                amount,
                cost_of_capital,
                dates=exposure.dates,
                discounts=exposure.discounts,
                measure=exposure.measure,
                currency=exposure.currency,
                hazard=haz,
                survival=surv,
                simulation=simulation,
                name=model.name,
            )
        elif isinstance(model, PortfolioCapitalModel):
            cp_key = cp_for_ctx.counterparty_id if cp_for_ctx is not None else "portfolio"
            cps = (cp_for_ctx,) if cp_for_ctx is not None else ()
            ctx = PortfolioCapitalContext(
                positions=positions,
                counterparties=cps,
                exposures={cp_key: exposure},
                dates=exposure.dates,
                discounts=exposure.discounts,
                measure=exposure.measure,
                currency=exposure.currency,
                valuation=valuation,
                simulation=simulation,
            )
            amount = model.capital(ctx)
            model_steps = integrate_capital(
                amount,
                cost_of_capital,
                dates=exposure.dates,
                discounts=exposure.discounts,
                measure=exposure.measure,
                currency=exposure.currency,
                hazard=haz,
                survival=surv,
                simulation=simulation,
                name=model.name,
            )
        else:
            raise TypeError(f"Unsupported CapitalModel type {type(model).__name__}")
        _add_model_steps(by_model, model.name, model_steps)
        total_kva += model_steps
    return total_kva, by_model


def _calculate_from_exposure(
    exposure,
    counterparty,
    own,
    *,
    allow_mixed=False,
    costs: XVACosts | None = None,
    simulation=None,
    valuation=None,
    sets=None,
    positions=None,
    allow_empty=False,
):
    if costs is not None and not isinstance(costs, XVACosts):
        raise TypeError("Supply XVACosts for the selected trades")
    if isinstance(own, Counterparty) and own.survival_curve is None:
        raise ValueError("Supply an explicit own default curve")
    carry = [
        ledger.collva_rate
        for ledger in exposure.collateral
        if ledger.collva_rate is not None
    ]
    if (
        not allow_empty
        and costs is None
        and not carry
        and (
            counterparty is None
            or isinstance(counterparty, Counterparty)
            and counterparty.survival_curve is None
        )
    ):
        raise ValueError("Supply an explicit default curve or running costs")

    measures = [exposure.measure]
    sc, hc, lc = _credit_inputs(counterparty, exposure, measures)
    so, ho, lo = _credit_inputs(own, exposure, measures)
    if len(set(measures)) != 1 and not allow_mixed:
        raise ValueError("Mixed probability measures require allow_mixed=True")

    def loss(paths, lgd):
        v = paths * exposure.discounts
        return lgd * (v[1:] + v[:-1]) / 2

    pos = loss(exposure.positive, lc)
    neg = loss(-exposure.negative, lo)
    # Exact competing-clock weights under constant within-interval intensities.
    h = hc + ho
    joint = sc * so
    collva = None
    if carry:
        if set(measures) != {"Q"}:
            raise ValueError("CollVA requires Q paths and credit curves")
        dt = np.diff([d.toordinal() for d in exposure.dates])[:, None] / DAY_BASE
        weight = _time_weight(dt, exposure.discounts, h, joint)
        collva = sum((weight * rate).mean(axis=1) for rate in carry)
    common = joint[:-1] * exprel(-h)
    c = (pos * hc * common).mean(axis=1)
    d = (neg * ho * common).mean(axis=1)

    kva_by_model = None
    if costs is None:
        fca = fba = mva = kva = None
    elif costs.capital_models is not None:
        fca, fba, mva, _ = costs.steps(
            exposure, h, joint, simulation, include_capital=False
        )
        kva, kva_by_model = _evaluate_capital_models(
            costs.capital_models,
            costs.cost_of_capital,
            exposure=exposure,
            valuation=valuation,
            positions=positions or {},
            sets=sets,
            counterparty=counterparty,
            sc=sc,
            hc=hc,
            so=so,
            ho=ho,
            simulation=simulation,
        )
    else:
        fca, fba, mva, kva = costs.steps(exposure, h, joint, simulation)

    return XVAResult(
        float((-np.diff(sc, axis=0) * pos).mean(axis=1).sum()),
        float((-np.diff(so, axis=0) * neg).mean(axis=1).sum()),
        float(c.sum()),
        float(d.sum()),
        c,
        d,
        tuple(measures),
        fca,
        fba,
        mva,
        kva,
        kva_steps_by_model=kva_by_model,
        collva_steps=collva,
    )


def _drop_trade(values: ScenarioValuation, trade_id: str) -> ScenarioValuation:
    col = values.ids.index(trade_id)
    keep = [i for i in range(len(values.ids)) if i != col]
    dropped_cash = (
        np.cumsum(values.flows[:, :, col] * values.cash_discounts, axis=0)
        / values.cash_discounts
    )
    return ScenarioValuation(
        values.dates,
        tuple(values.ids[i] for i in keep),
        values.currency,
        values.measure,
        values.mtm[:, :, keep],
        values.flows[:, :, keep],
        values.cash - dropped_cash,
        values.discounts,
        values.cash_discounts,
        None
        if values.collateral_indices is None
        else tuple(values.collateral_indices[i] for i in keep),
    )


def _validate_partition(book, counterparties):
    counterparties = tuple(counterparties)
    if not all(isinstance(cp, Counterparty) for cp in counterparties):
        raise TypeError("Supply counterparties with explicit netting sets")
    ids = {cp.counterparty_id for cp in counterparties}
    if not ids or len(ids) != len(counterparties):
        raise ValueError("Expected distinct counterparty IDs")
    assigned = set()
    for cp in counterparties:
        trades = {k for group in cp.netting_sets for k in group.trade_ids}
        if not trades or assigned.intersection(trades):
            raise ValueError("Expected nonempty, disjoint counterparty assignments")
        assigned.update(trades)
    if assigned != set(book.ids):
        raise ValueError("Assign every portfolio trade to one counterparty")
    return counterparties, ids


class XVACalculator:
    @classmethod
    def incremental(
        cls,
        valuation,
        counterparty,
        trade_id,
        own=None,
        *,
        simulation=None,
        currency=None,
        allow_mixed=False,
        costs=None,
        before_costs=None,
        positions=None,
        portfolio_costs=None,
        before_portfolio_costs=None,
    ):
        """Change from adding one trade, rebuilding collateral and dynamic balances.

        Accepts either a single Counterparty or a full sequence of Counterparties
        (enabling portfolio-level CapitalModels with cross-counterparty netting).
        Fixed margin and capital profiles apply to both nonempty books unless
        before_costs / before_portfolio_costs supply separate terms.
        """
        if isinstance(counterparty, Counterparty):
            return cls._incremental_counterparty(
                valuation,
                counterparty,
                trade_id,
                own,
                simulation=simulation,
                currency=currency,
                allow_mixed=allow_mixed,
                costs=costs,
                before_costs=before_costs,
                positions=positions,
                portfolio_costs=portfolio_costs,
                before_portfolio_costs=before_portfolio_costs,
            )
        if isinstance(counterparty, Iterable) and not isinstance(
            counterparty, (str, bytes)
        ):
            counterparties = tuple(counterparty)
            if counterparties and all(
                isinstance(cp, Counterparty) for cp in counterparties
            ):
                return cls._incremental_portfolio(
                    valuation,
                    counterparties,
                    trade_id,
                    own,
                    simulation=simulation,
                    currency=currency,
                    allow_mixed=allow_mixed,
                    costs=costs,
                    before_costs=before_costs,
                    positions=positions,
                    portfolio_costs=portfolio_costs,
                    before_portfolio_costs=before_portfolio_costs,
                )
        raise TypeError(
            "Need a counterparty or sequence of counterparties with explicit netting sets"
        )

    @classmethod
    def _incremental_counterparty(
        cls,
        valuation,
        counterparty,
        trade_id,
        own,
        *,
        simulation,
        currency,
        allow_mixed,
        costs,
        before_costs,
        positions,
        portfolio_costs,
        before_portfolio_costs,
    ):
        groups = counterparty.netting_sets
        if not any(trade_id in s.trade_ids for s in groups):
            raise KeyError(trade_id)
        all_ids = tuple(k for g in groups for k in g.trade_ids)
        if portfolio_costs is not None or before_portfolio_costs is not None:
            sub_val = valuation
            if isinstance(valuation, ScenarioValuation) and set(valuation.ids) != set(
                all_ids
            ):
                sub_val = valuation.select(valuation.dates, all_ids)
            elif isinstance(valuation, Portfolio) and set(valuation.ids) != set(
                all_ids
            ):
                by_id = dict(zip(valuation.ids, valuation.positions))
                sub_val = Portfolio(replace(by_id[k], trade_id=k) for k in all_ids)
            return cls._incremental_portfolio(
                sub_val,
                (counterparty,),
                trade_id,
                own,
                simulation=simulation,
                currency=currency,
                allow_mixed=allow_mixed,
                costs=costs,
                before_costs=before_costs,
                positions=positions,
                portfolio_costs=portfolio_costs,
                before_portfolio_costs=before_portfolio_costs,
            )
        collapse = not _has_capital_models(costs) and not _has_capital_models(
            before_costs
        )
        pos_map = _resolve_positions(valuation, positions, trade_ids=all_ids)
        values, groups = _valuation(
            valuation,
            simulation,
            currency,
            groups,
            separate=trade_id,
            collapse=collapse,
        )
        remaining = []
        for group in groups:
            ids = tuple(k for k in group.trade_ids if k != trade_id)
            if ids:
                remaining.append(replace(group, trade_ids=ids))

        full_cp = replace(counterparty, netting_sets=tuple(groups))
        full = cls.calculate(
            values,
            full_cp,
            own,
            sets=groups,
            simulation=simulation,
            allow_mixed=allow_mixed,
            costs=costs,
            positions=_portfolio_from_map(pos_map),
        )
        if not remaining:
            return full
        before_cp = replace(counterparty, netting_sets=tuple(remaining))
        before_pos = {k: v for k, v in pos_map.items() if k != trade_id}
        before = cls.calculate(
            values,
            before_cp,
            own,
            sets=remaining,
            simulation=simulation,
            allow_mixed=allow_mixed,
            costs=costs if before_costs is None else before_costs,
            positions=_portfolio_from_map(before_pos),
        )
        return _combine((full, before), subtract=True)

    @classmethod
    def _incremental_portfolio(
        cls,
        valuation,
        counterparties,
        trade_id,
        own,
        *,
        simulation,
        currency,
        allow_mixed,
        costs,
        before_costs,
        positions,
        portfolio_costs,
        before_portfolio_costs,
    ):
        counterparties, _ = _validate_partition(valuation, counterparties)
        if not any(
            trade_id in g.trade_ids
            for cp in counterparties
            for g in cp.netting_sets
        ):
            raise KeyError(trade_id)
        collapse = not _has_capital_models(
            costs, portfolio_costs
        ) and not _has_capital_models(before_costs, before_portfolio_costs)
        all_ids = tuple(
            k for cp in counterparties for g in cp.netting_sets for k in g.trade_ids
        )
        pos_map = _resolve_positions(valuation, positions, trade_ids=all_ids)
        groups = tuple(g for cp in counterparties for g in cp.netting_sets)
        values, groups = _valuation(
            valuation,
            simulation,
            currency,
            groups,
            separate=trade_id,
            collapse=collapse,
        )
        full_cps = []
        start = 0
        for cp in counterparties:
            end = start + len(cp.netting_sets)
            full_cps.append(replace(cp, netting_sets=tuple(groups[start:end])))
            start = end
        full_cps = tuple(full_cps)

        full = cls.portfolio(
            values,
            full_cps,
            own,
            simulation=simulation,
            allow_mixed=allow_mixed,
            costs=costs,
            positions=_portfolio_from_map(pos_map),
            portfolio_costs=portfolio_costs,
        )
        remaining_cps = []
        for cp in full_cps:
            rem_sets = []
            for g in cp.netting_sets:
                ids = tuple(k for k in g.trade_ids if k != trade_id)
                if ids:
                    rem_sets.append(replace(g, trade_ids=ids))
            if rem_sets:
                remaining_cps.append(replace(cp, netting_sets=tuple(rem_sets)))
        if not remaining_cps:
            return full
        before_values = _drop_trade(values, trade_id)
        before_pos = {k: v for k, v in pos_map.items() if k != trade_id}
        raw_before_costs = costs if before_costs is None else before_costs
        if isinstance(raw_before_costs, Mapping):
            rem_cp_ids = {cp.counterparty_id for cp in remaining_cps}
            before_cp_costs = {
                k: v for k, v in raw_before_costs.items() if k in rem_cp_ids
            }
        else:
            before_cp_costs = raw_before_costs
        before_pf_costs = (
            portfolio_costs
            if before_portfolio_costs is None
            else before_portfolio_costs
        )
        before = cls.portfolio(
            before_values,
            remaining_cps,
            own,
            simulation=simulation,
            allow_mixed=allow_mixed,
            costs=before_cp_costs,
            positions=_portfolio_from_map(before_pos),
            portfolio_costs=before_pf_costs,
        )
        diff_by_cp = {}
        for cp in full_cps:
            cid = cp.counterparty_id
            if before.by_counterparty and cid in before.by_counterparty:
                diff_by_cp[cid] = _combine(
                    (full.by_counterparty[cid], before.by_counterparty[cid]),
                    subtract=True,
                )
            else:
                diff_by_cp[cid] = full.by_counterparty[cid]
        return _combine((full, before), subtract=True, by_counterparty=diff_by_cp)

    @classmethod
    def portfolio(
        cls,
        portfolio,
        counterparties,
        own=None,
        *,
        simulation=None,
        currency=None,
        costs=None,
        allow_mixed=False,
        portfolio_costs: XVACosts | None = None,
        positions=None,
    ):
        """Price a complete partition of trades, with no cross-counterparty netting.

        Supply shared terms or a mapping of counterparty IDs to XVACosts.
        PortfolioCapitalModel instances in shared costs or portfolio_costs are
        evaluated once across the full portfolio and added to total KVA.
        Pass positions alongside a precomputed ScenarioValuation when a
        CapitalModel inspects individual contracts.
        Each counterparty must define its own disjoint netting sets.
        """
        counterparties, ids = _validate_partition(portfolio, counterparties)
        pf_cost_entries: list[XVACosts] = []
        explicit_pf = _validate_portfolio_costs(portfolio_costs)
        if explicit_pf is not None:
            pf_cost_entries.append(explicit_pf)

        if isinstance(costs, Mapping):
            if set(costs) != ids:
                raise ValueError("Supply costs for exactly the portfolio counterparties")
            for k, c in costs.items():
                if c is not None and not isinstance(c, XVACosts):
                    raise TypeError(f"Supply XVACosts for counterparty {k!r}")
                if c is not None and c.has_portfolio_capital:
                    raise ValueError(
                        "PortfolioCapitalModel must be supplied via shared costs "
                        "or portfolio_costs, not per-counterparty costs"
                    )
            cp_costs_map = costs
        else:
            if costs is not None and not isinstance(costs, XVACosts):
                raise TypeError("Supply XVACosts for the selected trades")
            if costs is not None:
                shared_cp_costs, auto_pf = costs.split_portfolio_capital()
                if auto_pf is not None:
                    pf_cost_entries.insert(0, auto_pf)
            else:
                shared_cp_costs = None
            cp_costs_map = {cid: shared_cp_costs for cid in ids}

        collapse = not _has_capital_models(costs, explicit_pf)
        pos_map = _resolve_positions(portfolio, positions)
        groups = tuple(group for cp in counterparties for group in cp.netting_sets)
        values, groups = _valuation(
            portfolio, simulation, currency, groups, collapse=collapse
        )
        results = {}
        exposures = {}
        start = 0
        for cp in counterparties:
            key = cp.counterparty_id
            terms = cp_costs_map[key]
            end = start + len(cp.netting_sets)
            cp_sets = tuple(groups[start:end])
            cp_trade_ids = tuple(k for g in cp_sets for k in g.trade_ids)
            cp_positions = (
                {k: pos_map[k] for k in cp_trade_ids if k in pos_map}
                if pos_map
                else {}
            )
            exp = ExposureCalculator.calculate(values, cp_sets, simulation=simulation)
            exposures[key] = exp
            cp_obj = replace(cp, netting_sets=cp_sets)
            results[key] = _calculate_from_exposure(
                exp,
                cp_obj,
                own,
                allow_mixed=allow_mixed,
                costs=terms,
                simulation=simulation,
                valuation=values,
                sets=cp_sets,
                positions=cp_positions,
                allow_empty=bool(pf_cost_entries),
            )
            start = end

        combined = _combine(tuple(results.values()), by_counterparty=results)
        if not pf_cost_entries:
            return combined

        first_exp = next(iter(exposures.values()))
        pf_measures = [values.measure]
        so, ho, _ = _credit_inputs(own, first_exp, pf_measures)
        if len(set(pf_measures)) != 1 and not allow_mixed:
            raise ValueError("Mixed probability measures require allow_mixed=True")
        ctx = PortfolioCapitalContext(
            positions=pos_map,
            counterparties=counterparties,
            exposures=exposures,
            dates=values.dates,
            discounts=values.discounts,
            measure=values.measure,
            currency=values.currency,
            valuation=values,
            simulation=simulation,
        )
        n_steps = len(values.dates) - 1
        pf_kva = np.zeros(n_steps, dtype=float)
        pf_by_model: dict[str, np.ndarray] = {}
        ones_s = np.ones((len(values.dates), 1))
        zeros_h = np.zeros((n_steps, 1))
        for entry in pf_cost_entries:
            if entry.capital_models is not None:
                for model in entry.capital_models:
                    mode = model.validate_survival()
                    surv, haz = _survival_inputs(
                        mode, ones_s, zeros_h, so, ho, len(values.dates)
                    )
                    amount = model.capital(ctx)
                    steps = integrate_capital(
                        amount,
                        entry.cost_of_capital,
                        dates=values.dates,
                        discounts=values.discounts,
                        measure=values.measure,
                        currency=values.currency,
                        hazard=haz,
                        survival=surv,
                        simulation=simulation,
                        name=model.name,
                    )
                    _add_model_steps(pf_by_model, model.name, steps)
                    pf_kva += steps
            else:
                steps = integrate_capital(
                    entry.capital,
                    entry.cost_of_capital,
                    dates=values.dates,
                    discounts=values.discounts,
                    measure=values.measure,
                    currency=values.currency,
                    hazard=ho,
                    survival=so,
                    simulation=simulation,
                    name="capital",
                )
                _add_model_steps(pf_by_model, "capital", steps)
                pf_kva += steps

        zeros = np.zeros(n_steps, dtype=float)
        pf_result = XVAResult(
            0.0,
            0.0,
            0.0,
            0.0,
            zeros,
            zeros,
            tuple(pf_measures),
            zeros,
            zeros,
            zeros,
            pf_kva,
            kva_steps_by_model=pf_by_model,
        )
        return _combine((combined, pf_result), by_counterparty=results)

    @staticmethod
    def calculate(
        exposure,
        counterparty=None,
        own=None,
        *,
        allow_mixed=False,
        costs: XVACosts | None = None,
        simulation=None,
        currency=None,
        sets=None,
        trade_id=None,
        positions=None,
    ):
        """Calculate xVA for a profile, scenario valuation, portfolio or single trade.

        Pass a simulation for raw positions. Use a Counterparty with explicit
        sets or provide sets separately. Without sets, trades are gross.
        Use trade_id for standalone pricing under the trade's own CSA.
        Pass positions alongside a precomputed ScenarioValuation or
        ExposureProfile when a CapitalModel inspects individual positions.
        Missing default curves imply survival one for running costs.
        """
        if costs is not None and not isinstance(costs, XVACosts):
            raise TypeError("Supply XVACosts for the selected trades")
        if isinstance(own, Counterparty) and own.survival_curve is None:
            raise ValueError("Supply an explicit own default curve")

        valuation = None
        active_sets = sets
        if isinstance(exposure, ExposureProfile):
            if sets is not None or trade_id is not None:
                raise ValueError("Select and net trades before building the profile")
            if currency is not None and currency != exposure.currency:
                raise ValueError("Exposure currency differs from requested currency")
            pos_map = _resolve_positions(exposure, positions)
        else:
            if sets is None and isinstance(counterparty, Counterparty):
                sets = counterparty.netting_sets or None
            book, sets = _select(exposure, sets, trade_id)
            trade_ids = (
                tuple(k for g in sets for k in g.trade_ids) if sets else None
            )
            pos_map = _resolve_positions(book, positions, trade_ids=trade_ids)
            collapse = not _has_capital_models(costs)
            valuation, active_sets = _valuation(
                book, simulation, currency, sets, collapse=collapse
            )
            exposure = ExposureCalculator.calculate(
                valuation, active_sets, simulation=simulation
            )

        return _calculate_from_exposure(
            exposure,
            counterparty,
            own,
            allow_mixed=allow_mixed,
            costs=costs,
            simulation=simulation,
            valuation=valuation,
            sets=active_sets,
            positions=pos_map,
        )
