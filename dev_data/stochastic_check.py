"""Run the calibration smoke test with python -m dev_data.stochastic_check."""

import csv
from datetime import date, timedelta

import numpy as np
from dateutil.relativedelta import relativedelta

from dev_data.build_markets import OBSERVATIONS, build_markets
from fintoolsom.calibration import HybridCalibrator, estimate_correlation
from fintoolsom.dates import last_known_uf_date
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    MarketHistory,
    UFConvention,
)
from fintoolsom.market.uf import extend_with_cpi
from fintoolsom.models import (
    GBM,
    G2PlusPlus,
    HullWhite1F,
    GaussianSpreadModel,
    InflationModel,
)
from fintoolsom.rates import PillarCurve, InterpolationMethod
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import ModelSet, MarketSimulator
from market_checks.build_quotes import ICP, SOFR


USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
UFCLP = CurrencyPair(Currency.CLF, Currency.CLP)


def history_with_uf_proxy():
    markets = build_markets(full_icp_history=False)
    tenors = np.array([1, 2, 3, 4, 5, 10])
    with OBSERVATIONS.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            d = date.fromisoformat(row["date"])
            if d not in markets:
                continue
            # Par yields as continuous zeros are an intentional test approximation.
            zeros = np.array([float(row[f"spc_uf_{t}y"]) for t in tenors])
            dates = [d + timedelta(days=int(t) * 365) for t in tenors]
            curve = PillarCurve.from_dfs(
                d,
                dates,
                np.exp(-zeros * tenors),
                InterpolationMethod.PiecewiseConstant,
                precalculate=False,
            )
            markets[d].set_curve(Currency.CLF, curve)
    return MarketHistory.from_markets(markets)


def run():
    history = history_with_uf_proxy()
    day = history.dates[-1]
    market = history.get_market(day)
    # Only the spot UF was stored. Recover the current monthly slope using
    # observations through the calibration date. Never read subsequent levels.
    levels = {
        d: r.value for d, r in history.get_fx_history(UFCLP).historic_data.items()
    }
    base = last_known_uf_date(day) - relativedelta(months=1)
    cpi = UFConvention.implied_monthly_cpi_between(base, levels[base], day, levels[day])
    for d, u in extend_with_cpi({base: levels[base]}, cpi).items():
        if d > day:
            market.add_fx_rate(d, FX_Rate(UFCLP, u))

    def models(icp, sofr, basis, inflation, usdclp):
        return (
            ModelSet()
            .add_curve(ICP, icp)
            .add_curve(SOFR, sofr)
            .add_derived_curve(Currency.USD, SOFR, AdditiveSpread(), basis)
            .add_inflation(ICP, inflation)
            .add_fx(USDCLP, usdclp)
        )

    spec = models(
        G2PlusPlus(), HullWhite1F(), GaussianSpreadModel(), InflationModel(), GBM()
    )
    panels = spec.extract_history(history, ICP)
    fitted = {}
    for key, node in spec.curves.items():
        panel = panels[key]
        initial = GaussianSpreadModel() if key == Currency.CLF else node.model
        result = HybridCalibrator().calibrate(
            initial, panel, panel[day], tenors=[0.25, 0.5, 1, 2, 3, 5, 7, 10]
        )
        print(
            getattr(key, "name", key),
            result.parameters,
            "at bounds",
            result.diagnostics["historical_at_bounds"],
        )
        fitted[key] = result.model
    fx = HybridCalibrator().calibrate(GBM(), panels[USDCLP], as_of=day).model
    inflation = InflationModel.from_history(
        levels, expectations=fitted[Currency.CLF], as_of=day
    )
    spec = models(fitted[ICP], fitted[SOFR], fitted[Currency.USD], inflation, fx)
    spec.set_correlation(
        estimate_correlation(
            spec, history.as_of(day), [0.25, 0.5, 1, 2, 3, 5, 7, 10], collateral=ICP
        )
    )
    dates = [day + relativedelta(months=i) for i in range(1, 13)]
    paths = MarketSimulator(spec).simulate(market, dates, 1000, seed=42)
    for d, scenario in paths.get_markets().items():
        print(
            d,
            scenario.get_fx_rate(d, USDCLP).value,
            scenario.get_fx_rate(d, UFCLP).value,
        )
    return paths


if __name__ == "__main__":
    run()
