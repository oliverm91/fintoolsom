"""Abstract capital models across instrument, counterparty, and portfolio scopes."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from fintoolsom.credit import CreditRating, SurvivalCurve
from fintoolsom.derivatives import Forward
from fintoolsom.market import Currency, CurveKey
from fintoolsom.models import GaussianSpreadModel
from fintoolsom.portfolio import Portfolio, Position
from fintoolsom.risk import (
    CSA,
    Counterparty,
    CounterpartyCapitalContext,
    CounterpartyCapitalModel,
    ExposureProfile,
    InstrumentCapitalContext,
    InstrumentCapitalModel,
    NettingSet,
    PortfolioCapitalContext,
    PortfolioCapitalModel,
    XVACalculator,
    XVACosts,
)
from fintoolsom.risk_factors import AdditiveSpread
from fintoolsom.simulation import MarketSimulator, SimulationGrid
from tests.integration.test_market_simulation import (
    END,
    ICP,
    T,
    USDCLP,
    flat,
    market as market,
    models,
)


def _deterministic_profile():
    dates = (T, T + timedelta(days=100), END)
    mtm = np.array([[100, -40], [100, -40], [0, 0]], float)
    times = np.array([0, 100 / 365, 1])
    discounts = np.exp(-0.05 * times[:, None]) * np.ones_like(mtm)
    return ExposureProfile(dates, mtm.clip(min=0), mtm.clip(max=0), discounts, "Q")


class ConstantInstrumentCapital(InstrumentCapitalModel):
    def __init__(self, amount, *, survival="joint", name=None):
        self.amount = amount
        self.survival = survival
        if name is not None:
            self.name = name

    def capital(self, ctx: InstrumentCapitalContext):
        return self.amount


class ConstantCounterpartyCapital(CounterpartyCapitalModel):
    def __init__(self, amount, *, survival="joint", name=None):
        self.amount = amount
        self.survival = survival
        if name is not None:
            self.name = name

    def capital(self, ctx: CounterpartyCapitalContext):
        return self.amount


class ConstantPortfolioCapital(PortfolioCapitalModel):
    def __init__(self, amount, *, survival="own", name=None):
        self.amount = amount
        self.survival = survival
        if name is not None:
            self.name = name

    def capital(self, ctx: PortfolioCapitalContext):
        return self.amount


class TradeNotionalCapital(InstrumentCapitalModel):
    """Additive per-instrument capital proportional to active notional until maturity."""

    name = "TradeNotional"

    def __init__(self, rate=0.05):
        self.rate = rate

    def capital(self, ctx: InstrumentCapitalContext):
        assert ctx.position is not None
        fwd = ctx.position.instrument
        notional = abs(ctx.position.quantity * fwd.notional)
        alive = np.array([1.0 if d < fwd.payment_date else 0.0 for d in ctx.dates])
        return self.rate * notional * alive


class RatingWeightedCCRCapital(CounterpartyCapitalModel):
    """Counterparty-level capital using exposure and counterparty credit rating."""

    name = "CCR"
    WEIGHTS = {
        CreditRating("AA"): 0.04,
        CreditRating("BBB"): 0.12,
    }

    def capital(self, ctx: CounterpartyCapitalContext):
        assert ctx.counterparty is not None
        weight = self.WEIGHTS.get(ctx.counterparty.rating, 0.08)
        return weight * ctx.exposure.positive


class TenorBandNettingCapital(PortfolioCapitalModel):
    """Portfolio-level capital netting signed notionals by maturity band across clients."""

    name = "TenorBands"

    def __init__(self, charge_rate=0.10):
        self.charge_rate = charge_rate

    def capital(self, ctx: PortfolioCapitalContext):
        profile = np.zeros(len(ctx.dates), dtype=float)
        for i, d in enumerate(ctx.dates):
            buckets = {"short": 0.0, "long": 0.0}
            for pos in ctx.positions.values():
                fwd = pos.instrument
                remaining_days = (fwd.payment_date - d).days
                if remaining_days <= 0:
                    continue
                signed = pos.quantity * fwd.notional * (1.0 if fwd.is_buy else -1.0)
                band = "short" if remaining_days <= 180 else "long"
                buckets[band] += signed
            profile[i] = self.charge_rate * (
                abs(buckets["short"]) + abs(buckets["long"])
            )
        return profile


def test_survival_modes_match_closed_form_annuities():
    exp = _deterministic_profile()
    cp = SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q")
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    # Discount r=0.05; joint=0.09, own=0.06, none=0.05.
    def annuity(rate):
        return -np.expm1(-rate) / rate

    for cls, expected_default_rate in (
        (ConstantInstrumentCapital, 0.09),
        (ConstantCounterpartyCapital, 0.09),
        (ConstantPortfolioCapital, 0.06),
    ):
        res = XVACalculator.calculate(
            exp,
            cp,
            own,
            costs=XVACosts(capital=cls(30), cost_of_capital=0.1),
        )
        assert res.kva == pytest.approx(30 * 0.1 * annuity(expected_default_rate))
        assert res.kva_by_model == {cls.__name__: pytest.approx(res.kva)}

    # Explicit overrides: own and none.
    own_res = XVACalculator.calculate(
        exp,
        cp,
        own,
        costs=XVACosts(
            capital=ConstantCounterpartyCapital(30, survival="own"),
            cost_of_capital=0.1,
        ),
    )
    assert own_res.kva == pytest.approx(30 * 0.1 * annuity(0.06))

    none_res = XVACalculator.calculate(
        exp,
        cp,
        own,
        costs=XVACosts(
            capital=ConstantPortfolioCapital(30, survival="none"),
            cost_of_capital=0.1,
        ),
    )
    assert none_res.kva == pytest.approx(30 * 0.1 * annuity(0.05))


def test_instrument_capital_model_additive_and_single_trade_csa(market):
    mid = T + timedelta(days=120)
    f1 = Forward(100, 900, mid, True, USDCLP)
    f2 = Forward(200, 900, END, False, USDCLP)
    book = Portfolio([Position(f1, trade_id="t1"), Position(f2, trade_id="t2")])
    csa = CSA(threshold_cpty=0, settlement_days=1, mpor_days=2)
    bank = Counterparty(
        "bank",
        (NettingSet(("t1",), csa=csa), NettingSet(("t2",))),
        SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q"),
    )
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    grid = SimulationGrid.from_portfolio(book, T, [mid, END], agreements=[csa])
    paths = MarketSimulator(models()).simulate(market, grid, 16, seed=7)

    seen_csa = {}
    seen_cp = {}

    class InspectingInstrumentModel(InstrumentCapitalModel):
        def capital(self, ctx: InstrumentCapitalContext):
            seen_csa[ctx.trade_id] = bool(ctx.exposure.collateral)
            seen_cp[ctx.trade_id] = ctx.counterparty
            assert ctx.mtm is not None
            assert ctx.position is not None
            return 0.05 * abs(ctx.position.quantity * ctx.position.instrument.notional)

    costs = XVACosts(capital=InspectingInstrumentModel(), cost_of_capital=0.10)
    full = XVACalculator.calculate(book, bank, own, simulation=paths, costs=costs)
    assert seen_csa == {"t1": True, "t2": False}
    assert seen_cp["t1"].counterparty_id == "bank"
    assert seen_cp["t2"].counterparty_id == "bank"

    # Standalone trade pricing sums identically to full book for additive instrument capital.
    t1 = XVACalculator.calculate(
        book, bank, own, simulation=paths, trade_id="t1", costs=costs
    )
    t2 = XVACalculator.calculate(
        book, bank, own, simulation=paths, trade_id="t2", costs=costs
    )
    assert full.kva == pytest.approx(t1.kva + t2.kva)
    assert full.kva_by_model["InspectingInstrumentModel"] == pytest.approx(full.kva)

    # Precomputed ScenarioValuation + positions=book matches Portfolio directly.
    values = book.valuate_scenarios(paths)
    from_val = XVACalculator.calculate(
        values, bank, own, simulation=paths, costs=costs, positions=book
    )
    assert from_val.kva == pytest.approx(full.kva)

    # Raw single instrument without explicit trade_id works seamlessly.
    raw = XVACalculator.calculate(
        f1, bank.survival_curve, own, simulation=paths, costs=costs
    )
    assert raw.kva == pytest.approx(t1.kva)


def test_counterparty_capital_model_uses_rating_and_netting_sets(market):
    f_a = Forward(100, 900, END, True, USDCLP)
    f_b = Forward(100, 900, END, True, USDCLP)
    book = Portfolio([Position(f_a, trade_id="a1"), Position(f_b, trade_id="b1")])
    credit = SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q")
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    cp_a = Counterparty(
        "a", (NettingSet(("a1",)),), credit, rating=CreditRating("AA")
    )
    cp_b = Counterparty(
        "b", (NettingSet(("b1",)),), credit, rating=CreditRating("BBB")
    )
    paths = MarketSimulator(models()).simulate(
        market, [T + timedelta(days=90), END], 24, seed=11
    )

    costs = XVACosts(capital=RatingWeightedCCRCapital(), cost_of_capital=0.12)
    report = XVACalculator.portfolio(
        book, [cp_a, cp_b], own, simulation=paths, costs=costs
    )
    # Identical trade & credit curve, only rating differs (BBB weight 0.12 vs AA 0.04 = 3x).
    assert report.by_counterparty["b"].kva == pytest.approx(
        3.0 * report.by_counterparty["a"].kva
    )
    assert report.kva == pytest.approx(
        report.by_counterparty["a"].kva + report.by_counterparty["b"].kva
    )
    assert report.kva_by_model == {"CCR": pytest.approx(report.kva)}


def test_portfolio_capital_model_nets_tenor_bands_across_counterparties(market):
    short_end = T + timedelta(days=120)
    # Client A: long 100 in short band, long 80 in long band.
    # Client B: short 100 in short band (fully offsets Client A in short band!).
    book = Portfolio(
        [
            Position(Forward(100, 900, short_end, True, USDCLP), trade_id="a_short"),
            Position(Forward(80, 900, END, True, USDCLP), trade_id="a_long"),
            Position(Forward(100, 900, short_end, False, USDCLP), trade_id="b_short"),
        ]
    )
    cp_a = Counterparty(
        "a",
        (NettingSet(("a_short", "a_long"), close_out_netting=True),),
        SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q"),
        rating=CreditRating("AA"),
    )
    cp_b = Counterparty(
        "b",
        (NettingSet(("b_short",)),),
        SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q"),
        rating=CreditRating("BBB"),
    )
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    paths = MarketSimulator(models()).simulate(
        market, [short_end, END], 24, seed=13
    )

    # Combined: instrument + counterparty + portfolio models in one XVACosts!
    combined_costs = XVACosts(
        borrowing_spread=0.01,
        capital=(
            TradeNotionalCapital(0.02),
            RatingWeightedCCRCapital(),
            TenorBandNettingCapital(0.10),
        ),
        cost_of_capital=0.12,
    )
    full = XVACalculator.portfolio(
        book, [cp_a, cp_b], own, simulation=paths, costs=combined_costs
    )

    # Check breakdown sums exactly to total KVA.
    assert set(full.kva_by_model) == {"TradeNotional", "CCR", "TenorBands"}
    assert sum(full.kva_by_model.values()) == pytest.approx(full.kva)
    np.testing.assert_allclose(
        sum(full.kva_steps_by_model.values()), full.kva_steps
    )
    assert full.total == pytest.approx(
        full.bcva + full.fva - full.mva - full.kva
    )

    # Portfolio-level TenorBands KVA is NOT in by_counterparty, while CCR & TradeNotional are.
    cp_kva_sum = (
        full.by_counterparty["a"].kva + full.by_counterparty["b"].kva
    )
    assert full.kva == pytest.approx(cp_kva_sum + full.kva_by_model["TenorBands"])

    # In the full portfolio, a_short (+100) and b_short (-100) cancel completely,
    # so TenorBands KVA equals that of a_long alone!
    only_long = Portfolio([book.positions[1]])
    only_a = Counterparty(
        "a",
        (NettingSet(("a_long",)),),
        cp_a.survival_curve,
        rating=CreditRating("AA"),
    )
    pf_only_costs = XVACosts(
        capital=TenorBandNettingCapital(0.10), cost_of_capital=0.12
    )
    ref_long = XVACalculator.portfolio(
        only_long, [only_a], own, simulation=paths, costs=pf_only_costs
    )
    assert full.kva_by_model["TenorBands"] == pytest.approx(ref_long.kva)

    # Consistency: calculate() and portfolio() match identically on a 1-counterparty book.
    calc_single = XVACalculator.calculate(
        only_long, only_a, own, simulation=paths, costs=pf_only_costs
    )
    assert calc_single.kva == pytest.approx(ref_long.kva)
    np.testing.assert_allclose(calc_single.kva_steps, ref_long.kva_steps)


def test_portfolio_incremental_shows_negative_market_risk_kva_on_hedge(market):
    mid = T + timedelta(days=60)
    short_end = T + timedelta(days=120)
    book = Portfolio(
        [
            Position(Forward(100, 950, short_end, True, USDCLP), trade_id="a_short"),
            Position(Forward(80, 950, END, True, USDCLP), trade_id="a_long"),
            Position(Forward(100, 950, short_end, False, USDCLP), trade_id="b_short"),
        ]
    )
    cp_a = Counterparty(
        "a",
        (NettingSet(("a_short", "a_long"), close_out_netting=True),),
        SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q"),
        rating=CreditRating("AA"),
    )
    cp_b = Counterparty(
        "b",
        (NettingSet(("b_short",)),),
        SurvivalCurve.from_flat_hazard(T, 0.03, measure="Q"),
        rating=CreditRating("BBB"),
    )
    own = SurvivalCurve.from_flat_hazard(T, 0.01, measure="Q")
    paths = MarketSimulator(models()).simulate(
        market, [mid, short_end, END], 24, seed=17
    )

    costs = XVACosts(
        borrowing_spread=0.01,
        capital=(RatingWeightedCCRCapital(), TenorBandNettingCapital(0.10)),
        cost_of_capital=0.12,
    )
    # Adding b_short adds CCR capital for client B, but offsets client A's short-band risk!
    inc = XVACalculator.incremental(
        book, [cp_a, cp_b], "b_short", own, simulation=paths, costs=costs
    )
    assert inc.kva_by_model["CCR"] > 0
    assert inc.kva_by_model["TenorBands"] < 0
    assert inc.kva == pytest.approx(
        inc.kva_by_model["CCR"] + inc.kva_by_model["TenorBands"]
    )
    assert inc.by_counterparty["a"].total == pytest.approx(0.0, abs=1e-12)
    assert inc.by_counterparty["b"].cva > 0

    # Matches precomputed ScenarioValuation + positions=book identically.
    values = book.valuate_scenarios(paths)
    inc_val = XVACalculator.incremental(
        values,
        [cp_a, cp_b],
        "b_short",
        own,
        simulation=paths,
        costs=costs,
        positions=book,
    )
    assert inc_val.total == pytest.approx(inc.total)
    assert inc_val.kva_by_model == pytest.approx(inc.kva_by_model)

    # Also test per-counterparty costs mapping + separate portfolio_costs (different hurdle rate).
    cp_map = {
        "a": XVACosts(
            borrowing_spread=0.01,
            capital=RatingWeightedCCRCapital(),
            cost_of_capital=0.10,
        ),
        "b": XVACosts(
            borrowing_spread=0.02,
            capital=RatingWeightedCCRCapital(),
            cost_of_capital=0.14,
        ),
    }
    pf_costs = XVACosts(
        capital=TenorBandNettingCapital(0.10), cost_of_capital=0.15
    )
    full_sep = XVACalculator.portfolio(
        book,
        [cp_a, cp_b],
        own,
        simulation=paths,
        costs=cp_map,
        portfolio_costs=pf_costs,
    )
    inc_sep = XVACalculator.incremental(
        book,
        [cp_a, cp_b],
        "b_short",
        own,
        simulation=paths,
        costs=cp_map,
        portfolio_costs=pf_costs,
    )
    assert inc_sep.kva_by_model["TenorBands"] < 0
    assert full_sep.kva_by_model["TenorBands"] == pytest.approx(
        full_sep.kva
        - full_sep.by_counterparty["a"].kva
        - full_sep.by_counterparty["b"].kva
    )


def test_single_counterparty_incremental_updates_positions_and_netting_sets(market):
    long = Forward(100, 900, END, True, USDCLP)
    short = replace(long, is_buy=False)
    book = Portfolio(
        [Position(long, trade_id="long"), Position(short, trade_id="short")]
    )
    cp = Counterparty(
        "c",
        (NettingSet(("long", "short"), close_out_netting=True),),
        SurvivalCurve.from_flat_hazard(T, 0.02, measure="Q"),
        rating=CreditRating("BBB"),
    )
    paths = MarketSimulator(models()).simulate(
        market, [T + timedelta(days=90), END], 16, seed=19
    )

    seen_trade_counts = []

    class CheckingCounterpartyModel(CounterpartyCapitalModel):
        def capital(self, ctx: CounterpartyCapitalContext):
            net_ids = tuple(
                tid for ns in ctx.counterparty.netting_sets for tid in ns.trade_ids
            )
            assert set(net_ids) == set(ctx.positions)
            seen_trade_counts.append(len(ctx.positions))
            return 0.10 * ctx.exposure.positive

    costs = XVACosts(capital=CheckingCounterpartyModel(), cost_of_capital=0.12)
    inc = XVACalculator.incremental(
        book, cp, "short", simulation=paths, costs=costs
    )
    assert seen_trade_counts == [2, 1]
    standalone = XVACalculator.calculate(
        book, cp, simulation=paths, trade_id="long", costs=costs
    )
    assert inc.kva == pytest.approx(-standalone.kva)


def test_portfolio_model_with_no_counterparty_credit_and_curve_key_cost(market):
    spread = flat(0.08)
    key = CurveKey("hurdle", Currency.CLP)
    market.set_curve(key, AdditiveSpread().reconstruct(market.curves[ICP], spread))
    spec = models().add_derived_curve(
        key, ICP, AdditiveSpread(), GaussianSpreadModel(sigma=0.0)
    )
    book = Portfolio(
        [
            Position(Forward(100, 900, END, True, USDCLP), trade_id="t1"),
            Position(Forward(50, 900, END, True, USDCLP), trade_id="t2"),
        ]
    )
    cp_a = Counterparty("a", (NettingSet(("t1",)),))
    cp_b = Counterparty("b", (NettingSet(("t2",)),))
    sim = MarketSimulator(spec).simulate(market, [END], 16, seed=21)

    res_key = XVACalculator.portfolio(
        book,
        [cp_a, cp_b],
        simulation=sim,
        costs=XVACosts(capital=TenorBandNettingCapital(0.10), cost_of_capital=key),
    )
    res_curve = XVACalculator.portfolio(
        book,
        [cp_a, cp_b],
        simulation=sim,
        costs=XVACosts(capital=TenorBandNettingCapital(0.10), cost_of_capital=spread),
    )
    assert res_key.kva > 0
    assert res_key.kva == pytest.approx(res_curve.kva)
    assert res_key.cva == 0.0 and res_key.dva == 0.0


def test_legacy_counterparty_capital_combines_cleanly_with_portfolio_model(market):
    book = Portfolio(
        [
            Position(Forward(100, 900, END, True, USDCLP), trade_id="t1"),
            Position(Forward(50, 900, END, True, USDCLP), trade_id="t2"),
        ]
    )
    cp_a = Counterparty("a", (NettingSet(("t1",)),))
    cp_b = Counterparty("b", (NettingSet(("t2",)),))
    sim = MarketSimulator(models()).simulate(market, [END], 8, seed=23)

    res = XVACalculator.portfolio(
        book,
        [cp_a, cp_b],
        simulation=sim,
        costs={
            "a": XVACosts(capital=100, cost_of_capital=0.10),
            "b": XVACosts(capital=200, cost_of_capital=0.10),
        },
        portfolio_costs=XVACosts(
            capital=ConstantPortfolioCapital(50, name="MarketRisk"),
            cost_of_capital=0.12,
        ),
    )
    assert set(res.kva_by_model) == {"capital", "MarketRisk"}
    assert sum(res.kva_by_model.values()) == pytest.approx(res.kva)


def test_capital_model_validation_and_error_cases(market):
    exp = _deterministic_profile()

    # Passing class instead of instance.
    with pytest.raises(TypeError, match="instance"):
        XVACosts(capital=TenorBandNettingCapital, cost_of_capital=0.1)
    with pytest.raises(TypeError, match="instance"):
        XVACosts(capital=[TenorBandNettingCapital], cost_of_capital=0.1)

    # Mixing CapitalModel with non-model values in a sequence.
    with pytest.raises(TypeError, match="only CapitalModel"):
        XVACosts(capital=[ConstantCounterpartyCapital(10), 10], cost_of_capital=0.1)

    # Invalid survival modes.
    with pytest.raises(ValueError, match="Invalid survival"):
        XVACosts(
            capital=ConstantPortfolioCapital(10, survival="joint"),
            cost_of_capital=0.1,
        )
    with pytest.raises(ValueError, match="Invalid survival"):
        XVACosts(
            capital=ConstantCounterpartyCapital(10, survival="bogus"),
            cost_of_capital=0.1,
        )

    # Direct call to XVACosts.steps with a CapitalModel.
    costs_model = XVACosts(
        capital=ConstantCounterpartyCapital(10), cost_of_capital=0.1
    )
    with pytest.raises(TypeError, match="XVACalculator"):
        costs_model.steps(exp, np.zeros((2, 1)), np.ones((3, 1)), None)

    # PortfolioCapitalModel inside per-counterparty mapping.
    book = Portfolio([Position(Forward(10, 900, END, True, USDCLP), trade_id="t1")])
    cp = Counterparty("a", (NettingSet(("t1",)),))
    sim = MarketSimulator(models()).simulate(market, [END], 4, seed=1)
    with pytest.raises(ValueError, match="shared costs or portfolio_costs"):
        XVACalculator.portfolio(
            book,
            [cp],
            simulation=sim,
            costs={"a": XVACosts(capital=ConstantPortfolioCapital(10), cost_of_capital=0.1)},
        )

    # Invalid portfolio_costs fields or model types.
    with pytest.raises(ValueError, match="portfolio_costs only supports"):
        XVACalculator.portfolio(
            book,
            [cp],
            simulation=sim,
            portfolio_costs=XVACosts(borrowing_spread=0.01),
        )
    with pytest.raises(TypeError, match="PortfolioCapitalModel"):
        XVACalculator.portfolio(
            book,
            [cp],
            simulation=sim,
            portfolio_costs=XVACosts(
                capital=ConstantCounterpartyCapital(10), cost_of_capital=0.1
            ),
        )

    # Multi-trade ExposureProfile without ScenarioValuation cannot run InstrumentCapitalModel.
    two = Portfolio(
        [
            Position(Forward(10, 900, END, True, USDCLP), trade_id="t1"),
            Position(Forward(10, 900, END, False, USDCLP), trade_id="t2"),
        ]
    )
    with pytest.raises(ValueError, match="multiple trades"):
        XVACalculator.calculate(
            exp,
            costs=XVACosts(capital=TradeNotionalCapital(), cost_of_capital=0.1),
            positions=two,
        )

    # Passing both book and a different positions argument.
    with pytest.raises(ValueError, match="not both"):
        XVACalculator.calculate(
            book,
            cp,
            simulation=sim,
            costs=XVACosts(capital=ConstantCounterpartyCapital(10), cost_of_capital=0.1),
            positions=two,
        )
