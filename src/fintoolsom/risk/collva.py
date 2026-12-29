"""Incremental valuation of collateral against the clean trade curves."""

from collections.abc import Sequence
from copy import copy
from datetime import date
from dataclasses import replace

import numpy as np

from ..derivatives import Calculator
from ..market import Currency, CurrencyPair, Index, Market, OvernightRateIndex
from ..rates import Curve, DAY_BASE, InterpolationMethod, PillarCurve
from ..simulation._collateral import cash_basis
from .bond_collateral import BondCollateralMethod, EligibleBondCollateral, _bond_terms
from .collateral import CSA, CollateralSimulator, EligibleCollateral


def static_collva(
    instrument, market: Market, currency: Currency, collateral: Index | Curve | None
) -> float:
    """Exact clean PV difference for a swap, forward or NDF under perfect VM.

    Pass the actual collateral index (None for the funding basis) or a
    domestic discount curve returned by ctd_discount_curve. A curve changes
    discounting only. The input trade and market remain untouched.
    """
    actual = market
    if isinstance(collateral, Curve):
        actual = copy(market)
        actual.curves = market.curves.copy()
        key = OvernightRateIndex("__CTD__", currency=market.risk_free_index.currency)
        if key in market.curves:
            raise ValueError("Reserved CTD index already present in market")
        actual.set_curve(key, collateral)
        collateral = key
    replacement = replace(instrument, collateral_index=collateral)
    return Calculator.valuate(replacement, actual, currency) - Calculator.valuate(
        instrument, market, currency
    )


def _premium(asset, interest, dt):
    """Extra interest over the unmodified index, in integrated rate units."""
    extra = asset.remuneration_spread * dt
    if asset.remuneration_floor is not None:
        extra = np.maximum(extra, asset.remuneration_floor * dt - interest)
    return extra


def _account(simulation, key):
    if key not in simulation.discounts:
        raise ValueError(f"Missing simulated account for {key}")
    return np.vstack(
        [np.ones(simulation.n_paths)]
        + [simulation.discounts[key][d] for d in simulation.dates]
    )


def _cash_terms(simulation, assets, times, decision, start, end):
    """Actual accrual accounts, realized q and ex-ante ranking by decision."""
    dt = np.diff(times)[:, None]
    horizon = (times[end] - times[start])[:, None]
    accounts, realized, ranking = [], [], []
    for asset in assets:
        index = asset.remuneration_index
        df = _account(simulation, index)
        q, forecast, interest = cash_basis(
            simulation,
            index,
            times,
            decision,
            start,
            end,
            project_interest=asset.remuneration_floor is not None,
        )
        extra = _premium(asset, -np.diff(np.log(df), axis=0), dt)
        realized.append(q + extra)
        ranking.append(forecast + _premium(asset, interest, horizon))
        if np.any(extra):
            df[1:] *= np.exp(-np.cumsum(extra, axis=0))
        accounts.append(df)
    return tuple(np.stack(data, axis=-1) for data in (accounts, realized, ranking))


def ctd_discount_curve(
    market: Market,
    eligible_collateral: Sequence[EligibleCollateral | EligibleBondCollateral],
    dates: Sequence[date],
    *,
    simulation=None,
) -> PillarCurve:
    """Domestic discount curve for frictionless full substitution.

    Supply at least two future dates. They are both decision grid endpoints
    and output pillars. Deterministic pricing maximizes the integrated spread
    per interval. With matching Q paths the poster ranks projected spreads at
    each interval's start and earns the realized spread of that choice.
    Use this MC curve for unit domestic payments. Correlated payoffs require joint simulation.
    """
    assets = CSA(eligible_collateral=eligible_collateral).eligible_collateral
    dates = tuple(dates)
    if (
        not assets
        or len(dates) < 2
        or any(d >= e for d, e in zip((market.t, *dates), dates))
    ):
        raise ValueError(
            "Supply eligible assets and at least two increasing future dates"
        )
    grid = (market.t, *dates)
    times = np.array([(d - market.t).days for d in grid]) / DAY_BASE
    domestic = market.risk_free_index
    for asset in assets:
        if isinstance(asset, EligibleBondCollateral) and (
            asset.method != BondCollateralMethod.FORWARD_CARRY
            or asset.repo_haircut
            or asset.default_rows is not None
        ):
            raise ValueError(
                "Use the exposure ledger for directional returns, repo haircuts or issuer defaults"
            )
    if simulation is None:
        spreads = []
        for asset in assets:
            f = -np.diff(
                np.log(market.get_discount_curve(asset.currency).get_dfs(grid))
            )
            if isinstance(asset, EligibleBondCollateral):
                repo = -np.diff(np.log(asset.repo_dfs(market, grid)))
                valid = [
                    asset.bond.start_date <= a and b <= asset.bond.end_dates[-1]
                    for a, b in zip(grid, dates)
                ]
                spreads.append(
                    np.where(valid, (repo - f) / asset.credit_fraction, -np.inf)
                )
            else:
                c = -np.diff(
                    np.log(
                        market.get_index_curve(asset.remuneration_index).get_dfs(grid)
                    )
                )
                spreads.append(
                    (c - f + _premium(asset, c, np.diff(times))) / asset.credit_fraction
                )
        if not np.isfinite(np.max(spreads, axis=0)).all():
            raise ValueError("No eligible collateral for one or more intervals")
        dfs = market.get_index_curve(domestic).get_dfs(dates) * np.exp(
            -np.cumsum(np.max(spreads, axis=0))
        )
    else:
        if (
            simulation.measure != "Q"
            or simulation.initial_market is not market
            or tuple(simulation.dates) != dates
        ):
            raise ValueError(
                "Supply matching Q simulation for the market and decision grid"
            )
        start = np.arange(len(dates))
        if all(
            isinstance(a, EligibleCollateral) and a.credit_fraction == 1 for a in assets
        ):
            _, realized, ranking = _cash_terms(
                simulation, assets, times, start, start, start + 1
            )
        else:
            realized, ranking = [], []
            for asset in assets:
                if isinstance(asset, EligibleBondCollateral):
                    _, q, _, scores = _bond_terms(
                        asset, simulation, domestic.currency, start, start, start + 1
                    )
                    realized.append(q / asset.credit_fraction)
                    ranking.append(scores / asset.credit_fraction)
                else:
                    _, q, scores = _cash_terms(
                        simulation, [asset], times, start, start, start + 1
                    )
                    realized.append(q[..., 0] / asset.credit_fraction)
                    ranking.append(scores[..., 0] / asset.credit_fraction)
            realized, ranking = np.stack(realized, axis=-1), np.stack(ranking, axis=-1)
            if not np.isfinite(np.max(ranking, axis=-1)).all():
                raise ValueError("No eligible collateral for one or more intervals")
        choice = np.argmax(ranking, axis=-1, keepdims=True)
        paid = np.take_along_axis(realized, choice, axis=-1)[..., 0]
        dfs = (
            _account(simulation, domestic)[1:] * np.exp(-np.cumsum(paid, axis=0))
        ).mean(axis=1)
    return PillarCurve.from_dfs(
        market.t, dates, dfs, InterpolationMethod.PiecewiseConstant
    )


def _spots(simulation, currency):
    market = simulation.initial_market
    domestic = market.risk_free_index.currency
    if currency == domestic:
        return np.ones((len(simulation.dates) + 1, simulation.n_paths))
    pair = CurrencyPair(currency, domestic)
    if pair not in simulation.cash_fx:
        raise ValueError(f"Missing simulated cash FX for {pair}")
    return np.vstack(
        [np.full(simulation.n_paths, market.get_cash_fx_rate(pair).value)]
        + [simulation.cash_fx[pair][d] for d in simulation.dates]
    )


def collateral_margin(csa, valuation, cols, net, simulation):
    """Build settled margin and signed first-order carry in reporting units."""
    dates = valuation.dates
    if (
        simulation is None
        or (simulation.initial_market.t, *simulation.dates) != dates
        or simulation.n_paths != net.shape[1]
        or valuation.measure != "Q"
        or simulation.measure != "Q"
    ):
        raise ValueError("CollVA requires matching Q valuation and simulation")
    if valuation.collateral_indices is None:
        raise ValueError("CollVA requires clean collateral_indices per trade")
    assets = csa.eligible_collateral
    if csa.substitution_mode == "NONE":
        assets = assets[:1]
    times = np.array([(d - dates[0]).days for d in dates]) / DAY_BASE
    rows = {d: i for i, d in enumerate(dates)}
    calls = dict(csa.schedule(dates[0], dates[-1]))
    if any(d not in rows for d in (*calls, *calls.values()) if d <= dates[-1]):
        raise ValueError("Include all CSA calls and settlements in SimulationGrid")
    # A choice made today applies to the period between settlements. Use
    # only today's state even if transfer takes several business days.
    periods = [(rows[d], rows[s]) for d, s in calls.items() if s < dates[-1]]
    decision, start = np.asarray(periods, dtype=int).reshape(-1, 2).T
    end = np.append(start[1:], len(dates) - 1) if start.size else start
    cash = [a for a in assets if isinstance(a, EligibleCollateral)]
    if cash:
        accounts, cash_q, cash_scores = _cash_terms(
            simulation, cash, times, decision, start, end
        )
        reporting = _spots(simulation, valuation.currency)
    single_cash = len(assets) == len(cash) == 1
    if single_cash:
        fx = _spots(simulation, cash[0].currency) / reporting
        if cash[0].credit_fraction != 1:
            csa = replace(csa, haircut=1 - (1 - csa.haircut) * cash[0].credit_fraction)
        ledger = CollateralSimulator.simulate(csa, dates, net, accounts[..., 0], fx=fx)
        ledger.asset_balances = ledger.balance[..., None]
        ledger.asset_calls = ledger.calls[..., None]
        balance = ledger.balance * fx
        ledger.asset_values = balance[..., None]
        paid = balance[:-1] * cash_q[..., 0]
    else:
        shape = (*net.shape, len(assets))
        prices = np.empty(shape)
        df = np.ones(shape)
        q = np.empty_like(prices[:-1])
        ranking = np.empty((len(decision), net.shape[1], len(assets)))
        spread = csa.ctd_funding_spread * (times[end] - times[start])[:, None]
        receivers = {}
        k = 0
        for i, asset in enumerate(assets):
            if isinstance(asset, EligibleCollateral):
                df[..., i] = accounts[..., k]
                prices[..., i] = _spots(simulation, asset.currency) / reporting
                q[..., i] = cash_q[..., k]
                scores = cash_scores[..., k]
                k += 1
            else:
                prices[..., i], q[..., i], receive, scores = _bond_terms(
                    asset, simulation, valuation.currency, decision, start, end
                )
                receivers[i] = receive
            # The score maximizes return net of marginal funding per covered unit.
            # Actual treasury spreads are charged separately in FVA.
            ranking[..., i] = (scores - spread) / asset.credit_fraction
        ledger = CollateralSimulator._simulate_buckets(
            csa, dates, net, df, prices, dict(zip(decision, ranking))
        )
        balance = ledger.balance.copy()
        for i, receive in receivers.items():
            asset = assets[i]
            value = ledger.asset_values[..., i]
            # The receiver only earns financing relief on repo proceeds.
            q[..., i] = np.where(
                value[:-1] > 0, receive if csa.reuse_received else 0, q[..., i]
            )
            haircut = (
                asset.repo_haircut if asset.has_repo and csa.reuse_received else 1.0
            )
            balance -= np.maximum(value, 0) * haircut
        paid = np.sum(ledger.asset_values[:-1] * q, axis=-1)

    # Sum the embedded clean carry trade by trade. The actual carry applies
    # to settled VM only, independently of the MPOR close-out freeze.
    refs = {
        asset.remuneration_index: cash_q[..., i]
        for i, asset in enumerate(cash)
        if asset.remuneration_spread == 0 and asset.remuneration_floor is None
    }
    carry = np.zeros_like(net[:-1])
    for col in cols:
        index = valuation.collateral_indices[col]
        if index is None or index == simulation.initial_market.risk_free_index:
            continue
        if index not in refs:
            refs[index] = cash_basis(
                simulation, index, times, decision[:0], start[:0], end[:0]
            )[0]
        carry += valuation.mtm[:-1, :, col] * refs[index]
    # Remove round-off from converting perfectly matched VM into native
    # units and back. Scale by the two carries, never by the notional.
    noise = 8 * np.finfo(float).eps * (abs(carry) + abs(paid))
    carry -= paid
    carry[abs(carry) <= noise] = 0.0
    ledger.collva_rate = carry / np.diff(times)[:, None]
    return ledger, balance
