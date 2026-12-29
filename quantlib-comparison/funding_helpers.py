"""Independent single-asset USD margin and funding benchmark for notebook 06."""

from datetime import timedelta

import numpy as np
import pandas as pd
import QuantLib as ql

import ql_compat as qc
from fintoolsom.market import Currency
from fintoolsom.portfolio import Portfolio
from fintoolsom.risk import (
    EligibleBondCollateral,
    ExposureCalculator,
    NettingSet,
    XVACalculator,
    XVACosts,
)


def _weights(dates, dfs, survival):
    """Integrate log-linear discount times joint survival by Gauss-Legendre quadrature."""
    dt = np.diff([d.toordinal() for d in dates])[:, None] / 365
    discounted = dfs * survival[:, None]
    ratio = discounted[1:] / discounted[:-1]
    nodes, weights = np.polynomial.legendre.leggauss(4)
    integral = sum(w * ratio ** ((x + 1) / 2) for x, w in zip(nodes, weights))
    return dt * discounted[:-1] * integral / 2


def _ql_bond_prices(asset, dates, model, rates):
    """Ex-payment price per original USD face on QuantLib Hull-White paths."""
    if (
        asset.currency != Currency.USD
        or asset.discount_curve_key is not None
        or asset.z_spread_bps
        or asset.survival is not None
        or hasattr(asset.bond.coupons, "legs")
        or asset.bond.start_date > dates[0]
        or asset.bond.end_dates[-1] <= dates[-1]
    ):
        raise ValueError(
            "Use an outstanding fixed USD bond discounted at SOFR through the horizon"
        )
    payments = list(zip(asset.bond.end_dates, asset.bond.coupons.flows))
    price = np.zeros_like(rates)
    for i, day in enumerate(dates):
        t = (day - dates[0]).days / 365
        for end, amount in payments:
            if end <= day:
                continue
            maturity = (end - dates[0]).days / 365
            # Hull-White is exponential affine in the short rate. Read the
            # intercept and slope from QuantLib for fast pathwise repricing.
            p0 = model.discountBond(t, maturity, 0.0)
            slope = np.log(model.discountBond(t, maturity, 1.0) / p0)
            price[i] += amount / 100 * p0 * np.exp(slope * rates[i])
    return price


def _financing_gap(dates, mtm, csa, unit_price):
    """Hold units of the SOFR account or bond face between successive settlements."""
    if csa is None:
        return mtm
    if (
        csa.calendar is not None
        or csa.csa_type != "BILATERAL"
        or csa.settlement_days >= csa.call_days
        or csa.collateral_index is not None
        or csa.collateral_currency not in (None, Currency.USD)
    ):
        raise ValueError(
            "Expected bilateral USD calls in calendar days without overlapping settlements"
        )
    fraction = 1 - csa.haircut
    reusable = float(csa.reuse_received)
    bond = bool(csa.eligible_collateral)
    if bond:
        (asset,) = csa.eligible_collateral
        fraction *= (1 - asset.haircut) * (1 - asset.fx_haircut)
        reusable *= (1 - asset.repo_haircut) if asset.has_repo else 0
    rows = {day: i for i, day in enumerate(dates)}
    changes = np.zeros_like(mtm)
    units = np.zeros(mtm.shape[1])
    for offset in range(0, (dates[-1] - dates[0]).days + 1, csa.call_days):
        call = dates[0] + timedelta(days=offset)
        settle = call + timedelta(days=csa.settlement_days)
        if settle > dates[-1]:
            break
        i, j = rows[call], rows[settle]
        unsecured = np.clip(mtm[i], -csa.threshold_own, csa.threshold_cpty)
        required = (mtm[i] - unsecured + csa.independent_amount) / fraction
        transfer = required - units * unit_price[i]
        minimum = np.where(transfer < 0, csa.mta_own, csa.mta_cpty)
        transfer[np.abs(transfer) < minimum] = 0
        if csa.rounding:
            transfer = np.trunc(transfer / csa.rounding) * csa.rounding
        # Face is fixed at call. Cash starts earning SOFR on settlement.
        changes[j] = transfer / unit_price[i if bond else j]
        units += changes[j]
    settled = changes.cumsum(axis=0) * unit_price
    return mtm - np.where(settled > 0, settled * reusable, settled)


def _costs(gap, weights, borrowing, lending):
    """Return interval means and path totals for FCA, FBA and signed FVA."""
    discounted = weights * gap[:-1]
    cost = borrowing * np.maximum(discounted, 0)
    benefit = lending * np.maximum(-discounted, 0)
    steps = np.array([cost.mean(axis=1), benefit.mean(axis=1)])
    totals = np.array([cost.sum(axis=0), benefit.sum(axis=0)])
    return steps, np.vstack((totals, totals[1] - totals[0]))


def compare_fva(
    val, sim, cases, ql_mtm, ql_df, ql_hw, ql_rates, cpty, own, borrowing, lending
):
    """Compare independent engines and isolate ledger errors by replaying FT marks."""
    if sim.n_paths < 2:
        raise ValueError("At least two paths are needed to estimate sampling error")
    dates = val.dates
    survival = np.ones(len(dates))
    for credit in (cpty, own):
        (hazard,) = credit.hazards
        curve = ql.FlatHazardRate(
            qc.to_ql_date(dates[0]),
            ql.QuoteHandle(ql.SimpleQuote(hazard)),
            ql.Actual365Fixed(),
        )
        survival *= np.array(
            [curve.survivalProbability(qc.to_ql_date(d)) for d in dates]
        )
    ft_weights = _weights(dates, val.discounts, survival)
    ql_weights = _weights(dates, ql_df, survival)
    costs = XVACosts(borrowing_spread=borrowing, lending_spread=lending)
    cash = (1 / val.cash_discounts, 1 / ql_df)
    bonds = {}
    rows = []
    for label, csa in cases.items():
        ft_price, ql_price = cash
        if csa and csa.eligible_collateral:
            (asset,) = csa.eligible_collateral
            if not isinstance(asset, EligibleBondCollateral):
                raise ValueError("Use the domestic cash account or one USD bond")
            if asset.position not in bonds:
                bonds[asset.position] = (
                    Portfolio([asset.position])
                    .valuate_scenarios(sim, Currency.USD)
                    .mtm[..., 0],
                    _ql_bond_prices(asset, dates, ql_hw, ql_rates),
                )
            ft_price, ql_price = bonds[asset.position]
        group = NettingSet(val.ids, close_out_netting=True, csa=csa)
        exposure = ExposureCalculator.calculate(val, group, simulation=sim)
        result = XVACalculator.calculate(
            exposure, counterparty=cpty, own=own, costs=costs
        )

        # Check the full time series on identical inputs before comparing independent MC runs.
        replay, ft_paths = _costs(
            _financing_gap(dates, val.mtm[..., 0], csa, ft_price),
            ft_weights,
            borrowing,
            lending,
        )
        steps = np.array([result.fca_steps, result.fba_steps])
        np.testing.assert_allclose(steps, replay, atol=1e-8, rtol=0, err_msg=label)
        _, ql_paths = _costs(
            _financing_gap(dates, ql_mtm, csa, ql_price), ql_weights, borrowing, lending
        )
        ft = np.array([result.fca, result.fba, result.fva])
        ref = ql_paths.mean(axis=1)
        se = np.sqrt(
            sum(x.var(axis=1, ddof=1) / x.shape[1] for x in (ft_paths, ql_paths))
        )
        diff = ft - ref
        z = np.divide(diff, se, out=np.zeros_like(diff), where=se > 1e-10)
        rows.append(
            {
                "CSA": label,
                "FCA FT": ft[0],
                "FCA ref.": ref[0],
                "FBA FT": ft[1],
                "FBA ref.": ref[1],
                "FVA FT": ft[2],
                "FVA ref.": ref[2],
                "Δ FVA": diff[2],
                "Error est. Δ": se[2],
                "z FVA": z[2],
                "máx. |z|": np.abs(z).max(),
                "error por paso": np.abs(steps - replay).max(),
            }
        )
        np.testing.assert_array_less(np.abs(diff), 4 * se + 1e-8, err_msg=label)
    return pd.DataFrame(rows).set_index("CSA")
