"""Run the calibration smoke test with python -m dev_data.stochastic_check."""

from dateutil.relativedelta import relativedelta

from dev_data.bloomberg import BloombergHistory
from dev_data.build_markets import build_markets
from fintoolsom.calibration import HybridCalibrator, estimate_correlation
from fintoolsom.market import Currency, CurrencyPair, MarketHistory
from fintoolsom.models import (
    GBM,
    G2PlusPlus,
    HullWhite1F,
    GaussianSpreadModel,
    InflationModel,
)
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import ModelSet, MarketSimulator
from market_checks.build_quotes import ICP, SOFR


USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
UFCLP = CurrencyPair(Currency.CLF, Currency.CLP)


def run():
    bloomberg = BloombergHistory()
    history = MarketHistory.from_markets(
        build_markets(bloomberg=bloomberg, full_icp_history=False)
    )
    day = history.dates[-1]
    market = history.get_market(day)
    levels = {d: level for d, level in bloomberg.uf.items() if d <= day}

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
