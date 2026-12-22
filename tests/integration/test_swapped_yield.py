"""Real CLP/USD inputs and the basis sign on the USD leg."""

import json
from datetime import date

import pytest

from fintoolsom.cashflows import OvernightLeg
from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.fixedIncome import (
    BondYieldConvention,
    InternationalBond,
    SwappedYieldMethod,
)
from fintoolsom.market import (
    CrossCurrencyFloatFloatQuote,
    Currency,
    CurrencyPair,
    IRSQuote,
    OvernightInterestPriceIndex,
)
from fintoolsom.rates import CL_BOND_YIELD, SOFR_CONVENTION, US_BOND_YIELD, Rate
from market_checks.build_quotes import QUOTES_FILE, build_quotes
from tests.factories.clbond_factory import bullet_clbond, bullet_coupons
from tests.factories.quote_factory import SOFR, built_market, load_quotes


def test_snapshot_loads_quoted_basis_in_basis_points(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    quotes = build_quotes()
    assert len(quotes) == 73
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


def test_snapshot_supports_custom_path_and_date(tmp_path):
    group = json.loads(QUOTES_FILE.read_text(encoding="utf-8"))[0]
    group["quotes"] = group["quotes"][:1]
    path = tmp_path / "one_quote.json"
    path.write_text(json.dumps([group]), encoding="utf-8")
    quote_date = date(2025, 1, 15)
    (quote,) = load_quotes(quote_date, path=path)
    assert quote.quote_date == quote_date

    group["quoteType"] = "UnknownQuote"
    path.write_text(json.dumps([group]), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported quote type"):
        build_quotes(quote_date, path)


@pytest.fixture(scope="module")
def snapshot_curves():
    market, quotes = built_market()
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
    clp = bond.get_swapped_yield(
        market, irr, Currency.CLP, method=SwappedYieldMethod.FX_FORWARD
    )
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
        market,
        irr,
        Currency.CLP,
        CL_BOND_YIELD,
        SwappedYieldMethod.FX_FORWARD,
    )
    assert annual.rate == pytest.approx(0.06023904333, abs=1e-9)
    # Default method is PAR_COUPON_SWAP.
    pcs = bond.get_swapped_yield(market, irr, Currency.CLP)
    assert abs(pcs.rate - irr.rate - gap) < 10e-4


def test_chilean_bond_hedged_into_usd(snapshot_curves):
    market, gap = snapshot_curves
    bond = bullet_clbond(market.t, 10, 3)
    irr = Rate(CL_BOND_YIELD, 0.06)
    usd = bond.get_swapped_yield(market, irr, Currency.USD)
    assert abs(usd.rate - irr.rate + gap) < 10e-4


def test_five_year_sofr_floater_raises(snapshot_curves):
    market, _ = snapshot_curves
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
    with pytest.raises(ValueError, match="fixed-rate"):
        bond.get_swapped_yield(market, irr, Currency.CLP)
