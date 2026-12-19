"""Real CLP/USD inputs and the basis sign on the USD leg."""

from pathlib import Path

import pytest

from fintoolsom.cashflows import OvernightLeg
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.fixedIncome import BondYieldConvention, InternationalBond
from fintoolsom.market import (
    CrossCurrencyFloatFloatQuote,
    Currency,
    CurrencyPair,
    IRSQuote,
    OvernightInterestPriceIndex,
)
from fintoolsom.rates import CL_BOND_YIELD, SOFR_CONVENTION, US_BOND_YIELD, Rate
from market_checks.build_quotes import build_quotes
from tests.factories.clbond_factory import bullet_clbond, bullet_coupons
from tests.factories.quote_factory import QUOTE_DATE, SOFR, built_market

QUOTES = Path(__file__).resolve().parents[2] / "market_checks" / "quotes.json"


def test_snapshot_loads_quoted_basis_in_basis_points():
    quotes = build_quotes(QUOTE_DATE, QUOTES)
    basis = next(
        q
        for q in quotes
        if isinstance(q, CrossCurrencyFloatFloatQuote) and str(q.term) == "5Y"
    )
    assert basis.pay_leg.currency == Currency.USD
    assert basis.pay_leg.index.name == "SOFR"
    assert basis.pay_leg.spread.rate == pytest.approx(9.5 / 10_000)
    assert isinstance(basis.receive_leg.index, OvernightInterestPriceIndex)
    assert basis.receive_leg.spread.rate == 0


@pytest.fixture(scope="module")
def snapshot_curves():
    quotes = build_quotes(QUOTE_DATE, QUOTES)
    market, _ = built_market(quotes)
    five_year = [q for q in quotes if str(q.term) == "5Y"]
    swaps = {
        q.fixed_leg.currency: q.fixed_leg.rate.rate
        for q in five_year
        if isinstance(q, IRSQuote)
    }
    basis = next(q for q in five_year if isinstance(q, CrossCurrencyFloatFloatQuote))
    # Receive ICP and pay SOFR plus basis. This par-rate difference is a
    # cross-check only. Coupon dates and interest conventions differ.
    gap = swaps[Currency.CLP] - swaps[Currency.USD] - basis.pay_leg.spread.rate
    return market, gap


def test_five_year_usd_bullet_swapped_to_clp(snapshot_curves):
    market, gap = snapshot_curves
    bond = InternationalBond(bullet_coupons(market.t, 10, 2.5), "usd", 1_000_000)
    irr = Rate(US_BOND_YIELD, 0.05)
    clp = bond.get_swapped_yield(market, Currency.CLP, irr)
    assert clp.rate_convention == US_BOND_YIELD
    assert gap * 1e4 == pytest.approx(89.38)
    assert abs(clp.rate - irr.rate - gap) < 10e-4
    # Independent repricing at par for ten regular half-year periods.
    pair = CurrencyPair(Currency.USD, Currency.CLP)
    paid = 100 * market.get_cash_fx_rate(pair).value
    pv = sum(
        (102.5 if i == 10 else 2.5)
        * market.get_future_fx_rate(c.end_date, pair).value
        / (1 + clp.rate / 2) ** i
        for i, c in enumerate(bond.coupons, 1)
    )
    assert abs(pv - paid) < 1e-8
    annual = bond.get_swapped_yield(
        market, Currency.CLP, irr, yield_convention=CL_BOND_YIELD
    )
    assert annual.rate == pytest.approx(0.06023904333, abs=1e-9)


def test_chilean_bond_hedged_into_usd(snapshot_curves):
    market, gap = snapshot_curves
    bond = bullet_clbond(market.t, 10, 3)
    irr = Rate(CL_BOND_YIELD, 0.06)
    usd = bond.get_swapped_yield(market, Currency.USD, irr)
    assert abs(usd.rate - irr.rate + gap) < 10e-4


def test_five_year_sofr_floater_swapped_to_clp(snapshot_curves):
    market, gap = snapshot_curves
    adj = ModifiedFollowingConvention("US")
    leg = OvernightLeg.from_term(
        100,
        market.t,
        Term(5, TermUnit.Y, adj),
        "QUARTERLY",
        adj,
        index=SOFR,
        spread=Rate(SOFR_CONVENTION, 0.015),
    )
    bond = InternationalBond(
        leg,
        "usd",
        1_000_000,
        yield_convention=BondYieldConvention(US_BOND_YIELD, frequency=4),
    )
    irr = bond.valuate(market.t, market=market, clean_price=100).irr
    clp = bond.get_swapped_yield(market, Currency.CLP, irr)
    assert abs(clp.rate - irr.rate - gap) < 10e-4
    assert bond.flows_amount is None
