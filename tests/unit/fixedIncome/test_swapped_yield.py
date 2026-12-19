from datetime import date, timedelta

import pytest

from fintoolsom.fixedIncome import InternationalBond, OvernightCoupon
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    OvernightInterestPriceIndex,
    OvernightRateHistory,
    OvernightRateIndex,
)
from fintoolsom.rates import (
    CL_BOND_YIELD,
    CONTINUOUS,
    SOFR_CONVENTION,
    US_BOND_YIELD,
    Rate,
)
from tests.factories.clbond_factory import bullet_clbond, bullet_coupons
from tests.factories.curve_factory import flat_curve

T = date(2025, 1, 6)
USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
ICP = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)


@pytest.fixture
def market():
    m = Market(
        T,
        risk_free_index=ICP,
        curves={
            ICP: flat_curve(T, 0.06),
            Currency.USD: flat_curve(T, 0.04),
            SOFR: flat_curve(T, 0.035),
        },
    )
    m.add_fx_rate(T, FX_Rate(USDCLP, 900))
    return m


@pytest.mark.parametrize("settlement", [T, T + timedelta(days=3), date(2025, 7, 6)])
@pytest.mark.parametrize("rate", [0.05, -0.01])
def test_flat_curves_change_continuous_yield_by_funding_differential(
    market, settlement, rate
):
    # The USD funding curve is deliberately different from the SOFR projection curve.
    usd = InternationalBond(bullet_coupons(T, 10, 2.5), "usd", 1_000_000)
    clp = bullet_clbond(T, 10, 3.0)
    irr = Rate(CONTINUOUS, rate)
    for note, ccy, delta in [(usd, Currency.CLP, 0.02), (clp, Currency.USD, -0.02)]:
        old_flows = note.coupons.get_remaining_flows(settlement)
        result = note.get_swapped_yield(market, ccy, irr, settlement_date=settlement)
        assert result.rate_convention == CONTINUOUS
        assert result.rate == pytest.approx(rate + delta, abs=1e-12)
        assert note.coupons.get_remaining_flows(settlement) == pytest.approx(old_flows)


def test_clbond_to_icma_and_same_currency(market):
    note = bullet_clbond(T, 10, 3)
    irr = Rate(CL_BOND_YIELD, 0.06)
    y = note.get_swapped_yield(
        market, Currency.USD, irr, yield_convention=US_BOND_YIELD
    )
    assert y.rate_convention == US_BOND_YIELD
    converted = sum(
        c.flow
        * market.get_future_fx_rate(c.end_date, USDCLP.invert()).value
        / (1 + y.rate / 2) ** i
        for i, c in enumerate(note.coupons, 1)
    )
    assert converted * market.get_cash_fx_rate(USDCLP).value == pytest.approx(
        note.get_present_value(T, irr), abs=1e-10
    )
    no_curves = Market(T)
    assert note.get_swapped_yield(no_curves, Currency.CLP, irr).rate == pytest.approx(
        0.06
    )
    converted = note.get_swapped_yield(
        no_curves, Currency.CLP, irr, yield_convention=CONTINUOUS
    )
    assert note.get_present_value(T, converted) == pytest.approx(
        note.get_present_value(T, irr)
    )


def test_floating_coupon_with_amortization_and_payment_lag(market):
    start, mid, end = date(2025, 1, 3), date(2025, 4, 3), date(2025, 7, 3)
    spread = Rate(SOFR_CONVENTION, 0.01)
    note = InternationalBond(
        [
            OvernightCoupon(
                100, 40, start, mid, mid + timedelta(days=1), spread, index=SOFR
            ),
            OvernightCoupon(
                60, 60, mid, end, end + timedelta(days=4), spread, index=SOFR
            ),
        ],
        "USD",
        1000,
    )
    irr = Rate(US_BOND_YIELD, 0.055)
    with pytest.raises(KeyError):
        note.get_swapped_yield(market, Currency.CLP, irr)
    market.add_index(OvernightRateHistory(SOFR, {start: Rate(SOFR_CONVENTION, 0.031)}))
    s = T + timedelta(days=1)
    y = note.get_swapped_yield(
        market, Currency.CLP, irr, settlement_date=s, yield_convention=CL_BOND_YIELD
    )
    resolved = note.project(s, market)
    price = (
        resolved.get_present_value(s, irr) * market.get_future_fx_rate(s, USDCLP).value
    )
    pv = sum(
        f
        * market.get_future_fx_rate(c.payment_date, USDCLP).value
        / (1 + y.rate) ** ((c.payment_date - s).days / 365)
        for f, c in zip(resolved.flows_amount, note.coupons, strict=True)
    )
    assert pv == pytest.approx(price, rel=1e-12)
    assert note.flows_amount is None


def test_uf_known_until_and_usd_via_clp(market):
    note = bullet_clbond(T, 2, 1, currency="clf")
    ufclp = CurrencyPair(Currency.CLF, Currency.CLP)
    market.set_curve(Currency.CLF, flat_curve(T, 0.01))
    market.add_fx_rate(T, FX_Rate(ufclp, 39000))
    market.add_fx_rate(T + timedelta(days=2), FX_Rate(ufclp, 39012))
    irr = Rate(CONTINUOUS, 0.02)
    clp = note.get_swapped_yield(market, Currency.CLP, irr)
    usd = note.get_swapped_yield(market, Currency.USD, irr)
    assert usd.rate == pytest.approx(clp.rate - 0.02, abs=1e-12)
    target = sum(
        c.flow
        * market.get_future_fx_rate(c.end_date, ufclp).value
        * clp.get_discount_factor(T, c.end_date)
        for c in note.coupons
    )
    assert target == pytest.approx(39000 * note.get_present_value(T, irr), rel=1e-12)


def test_bad_settlement_or_missing_fx():
    bond = bullet_clbond(T, 2, 1)
    irr = Rate(CL_BOND_YIELD, 0.04)
    for s in (T - timedelta(days=1), bond.get_maturity_date()):
        with pytest.raises(ValueError, match="Settlement"):
            bond.get_swapped_yield(Market(T), Currency.USD, irr, settlement_date=s)
    with pytest.raises(KeyError, match="CLP/USD"):
        bond.get_swapped_yield(Market(T), Currency.USD, irr)
