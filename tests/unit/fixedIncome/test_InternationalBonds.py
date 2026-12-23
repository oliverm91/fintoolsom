from copy import copy
from datetime import date, timedelta

import pytest
from dateutil.relativedelta import relativedelta

from fintoolsom.curve_builder import build_curve_from_instruments
from fintoolsom.fixedIncome import (
    Bond,
    BondRisk,
    BondValuation,
    BondYieldConvention,
    Coupon,
    Coupons,
    InternationalBond,
)
from fintoolsom.fixedIncome.CLBonds import Coupon as LegacyCoupon
from fintoolsom.models import NelsonSiegelSvensson
from fintoolsom.rates import (
    US_BOND_YIELD,
    USD_CORPORATE,
    USD_DEPOSIT,
    CONTINUOUS,
    ModelCurve,
    Rate,
)

START = date(2024, 1, 1)
MID = date(2024, 7, 1)
END = date(2025, 1, 1)
T = date(2024, 4, 1)


def bullet(n=2, interest=3.0, start=START, convention=US_BOND_YIELD):
    dates = [start + relativedelta(months=6 * i) for i in range(n + 1)]
    coupons = Coupons(
        [
            Coupon(100 if b == dates[-1] else 0, interest, 100, a, b, USD_DEPOSIT)
            for a, b in zip(dates, dates[1:])
        ]
    )
    return InternationalBond(coupons, "USD", 1_000_000, convention)


def test_treasury_appendix_b_regular_issue():
    # 31 CFR 356 Appendix B, part II, regular first payment, page 418.
    # https://www.treasurydirect.gov/files/laws-and-regulations/auction-regulations-uoc/31-cfr-part-356.pdf#page=30
    issue = date(1990, 5, 15)
    bond = bullet(60, 4.375, issue)
    result = bond.valuate(issue, irr=Rate(US_BOND_YIELD, 0.0884))
    assert round(result.clean_price, 6) == 99.057893
    assert result.accrued_interest == 0
    assert result.dirty_price == result.clean_price
    assert bond.valuate(issue, clean_price=99.057893).irr.rate == pytest.approx(
        0.0884, abs=1e-9
    )


@pytest.mark.parametrize("y", [0.05, -0.05, 0, 0.52, -1.4])
@pytest.mark.parametrize(
    "key", ["irr", "amount", "present_value", "clean_price", "dirty_price"]
)
def test_five_quotes_one_valuation(key, y):
    bond = bullet()
    dirty = 3 / (1 + y / 2) ** 0.5 + 103 / (1 + y / 2) ** 1.5
    quotes = dict(
        irr=Rate(US_BOND_YIELD, y),
        amount=dirty * 10_000 * 1.2,
        present_value=dirty,
        clean_price=dirty - 1.5,
        dirty_price=dirty,
    )
    value = bond.valuate(T, fx=1.2, **{key: quotes[key]})
    assert isinstance(value, BondValuation)
    assert value.accrued_interest == pytest.approx(1.5)
    assert value.irr.rate_convention == US_BOND_YIELD
    assert value.irr.rate == pytest.approx(y, abs=1e-11)
    for name, expected in quotes.items():
        if name != "irr":
            assert getattr(value, name) == pytest.approx(expected, rel=1e-12)


def test_outstanding_principal_and_direct_conversions():
    coupons = Coupons(
        [
            Coupon(400, 30, 1000, START, MID, USD_DEPOSIT),
            Coupon(600, 18, 600, MID, END, USD_DEPOSIT),
        ]
    )
    bond = InternationalBond(coupons, "USD", 2000)
    assert isinstance(bond, Bond)
    assert LegacyCoupon is Coupon
    assert coupons.coupons[0].residual == 1000
    assert copy(bond).coupons is not bond.coupons
    assert bond.valuate(MID, clean_price=100).amount == 1200
    assert bond.get_accrued_interest(MID) == 0
    t = MID + timedelta(days=92)
    v = bond.valuate(t, clean_price=99, fx=2)
    assert v.accrued_interest == pytest.approx(1.5)
    assert v.dirty_price == pytest.approx(100.5)
    assert v.present_value == pytest.approx(60.3)
    assert v.amount == pytest.approx(2412)
    assert bond.get_present_value(t, v.irr) == pytest.approx(v.present_value)
    from_irr = bond.valuate(t, irr=v.irr, fx=2)
    assert from_irr.clean_price == pytest.approx(99)
    assert from_irr.dirty_price == pytest.approx(100.5)
    assert from_irr.amount == pytest.approx(2412)
    from_amount = bond.valuate(t, amount=2412, fx=2)
    assert from_amount.dirty_price == pytest.approx(100.5)
    assert from_amount.clean_price == pytest.approx(99)
    assert from_amount.irr.rate == pytest.approx(v.irr.rate)
    assert bond.valuate(t, dirty_price=100.5, fx=2).amount == pytest.approx(2412)
    assert bond.valuate(t, dirty_price=100.5).irr.rate == pytest.approx(v.irr.rate)
    assert bond.valuate(t, clean_price=99).irr.rate == pytest.approx(v.irr.rate)


def test_long_first_coupon_and_explicit_nominal_dates():
    issue = date(2023, 10, 1)
    refs = (date(2023, 7, 1), START, MID, END)
    convention = BondYieldConvention(reference_dates=refs)
    bond = InternationalBond(
        Coupons(
            [
                Coupon(0, 4.5, 100, issue, MID, USD_DEPOSIT),
                Coupon(100, 3, 100, MID, END, USD_DEPOSIT),
            ]
        ),
        "USD",
        100,
        convention,
    )
    v = bond.valuate(issue, irr=Rate(US_BOND_YIELD, 0.06))
    assert v.present_value == pytest.approx(4.5 / 1.03**1.5 + 103 / 1.03**2.5)
    assert bond.get_accrued_interest(START) == pytest.approx(4.5 * 92 / (92 + 182))


def test_short_first_coupon_uses_actual_days_in_nominal_period():
    bond = InternationalBond(
        Coupons([Coupon(100, 1.5, 100, T, MID, USD_DEPOSIT)]), "USD", 100
    )
    assert bond.get_present_value(T, Rate(US_BOND_YIELD, 0.06)) == pytest.approx(
        101.5 / 1.03**0.5
    )


def test_one_cash_flow_can_span_many_periods():
    zero = InternationalBond(
        Coupons([Coupon(100, 0, 100, START, date(2029, 1, 1), USD_DEPOSIT)]), "USD", 100
    )
    assert zero.valuate(
        START, irr=Rate(US_BOND_YIELD, 0.06)
    ).clean_price == pytest.approx(100 / 1.03**10)


@pytest.mark.parametrize(
    "convention", [US_BOND_YIELD, USD_CORPORATE, CONTINUOUS, USD_DEPOSIT]
)
def test_risk_and_inversion(convention):
    bond = bullet(6, convention=convention)
    y = Rate(convention, 0.033)
    v = bond.valuate(T, irr=y)
    assert bond.get_irr_from_present_value(T, v.present_value).rate == pytest.approx(
        y.rate
    )
    up, down = (bond.get_present_value(T, y.bump_bps(b)) for b in (1, -1))
    assert bond.get_dv01(T, y) == pytest.approx((up - down) / 2 * 10_000, rel=1e-6)
    assert bond.get_convexity(T, y) == pytest.approx(
        (up + down - 2 * v.present_value) / 1e-8 / v.present_value, rel=1e-6
    )


@pytest.mark.parametrize(
    "kw",
    [
        {},
        dict(amount=1, clean_price=3),
        dict(amount=0),
        dict(dirty_price=-1),
        dict(amount=2, fx=0),
        dict(clean_price=float("nan")),
        dict(irr=Rate(USD_CORPORATE, 0.1)),
    ],
)
def test_invalid_valuation(kw):
    with pytest.raises(ValueError):
        bullet().valuate(T, **kw)


@pytest.mark.parametrize("t", [START - timedelta(days=1), END, END + timedelta(days=1)])
def test_settlement_outside_bond_life(t):
    with pytest.raises(ValueError, match="Settlement"):
        bullet().valuate(t, clean_price=100)


def test_international_curve_and_nss():
    reference = NelsonSiegelSvensson(0.05, -0.012, 0.010, 0.008, 1.2, 9.0)
    curve = ModelCurve(T, reference, date(2055, 1, 1))
    instruments = []
    for n in [2, 4, 6, 10, 14, 20, 30, 40]:
        bond = bullet(n)
        irr = bond.get_irr_with_zcc(T, curve)
        assert bond.get_z_spread(T, irr, curve) == pytest.approx(0, abs=1e-8)
        instruments.append((bond, irr))
    fitted = build_curve_from_instruments(T, instruments)
    for bond, irr in instruments:
        assert bond.get_present_value_zc(T, fitted) == pytest.approx(
            bond.get_present_value(T, irr), abs=1e-8
        )
    model = NelsonSiegelSvensson()
    errors = model.calibrate_from_bonds(T, instruments, humps=[1.2, 9.0])
    assert max(abs(error["error_bps"]) for error in errors) < 1e-5


def test_settlement_after_curve_date():
    bond = bullet(10)
    model = NelsonSiegelSvensson(0.05, -0.012, 0.010, 0.008, 1.2, 9.0)
    curve = ModelCurve(START, model, date(2030, 1, 1))
    expected = sum(
        c.flow * curve.get_df_fwd(T, c.end_date) for c in bond.coupons.coupons
    )
    assert bond.get_present_value_zc(T, curve) == pytest.approx(expected)
    irr = bond.get_irr_from_present_value(T, expected)
    assert bond.get_z_spread(T, irr, curve.parallel_bump_bps(25)) == pytest.approx(
        -25, abs=1e-8
    )


def test_quote_conversion_does_not_solve_a_yield(monkeypatch):
    bond = bullet()

    def fail(*args):
        pytest.fail("compute_irr=False must not solve for a yield")

    monkeypatch.setattr(bond, "get_irr_from_present_value", fail)
    from_clean = bond.valuate(T, clean_price=100, compute_irr=False)
    assert from_clean.amount == pytest.approx(1015000)
    assert from_clean.irr is None
    from_amount = bond.valuate(T, amount=1015000, compute_irr=False)
    assert from_amount.clean_price == pytest.approx(100)
    assert from_amount.irr is None


def test_fixed_bond_get_risk():
    from fintoolsom.market import Currency, Market, OvernightRateIndex

    bond = bullet(6)
    sofr = OvernightRateIndex("SOFR", currency=Currency.USD)
    curve = ModelCurve(
        T, NelsonSiegelSvensson(0.05, -0.01, 0.01, 0.0, 1.5, 5.0), date(2035, 1, 1)
    )
    m = Market(T, risk_free_index=sofr, curves={sofr: curve})
    risk = bond.get_risk(T, m, discount_margin_bps=25)
    assert isinstance(risk, BondRisk)
    assert risk.projection_dv01 == 0.0
    assert risk.dv01 == pytest.approx(risk.discount_dv01)
    assert risk.dv01 == pytest.approx(
        bond.get_dv01(T, market=m, discount_margin_bps=25)
    )
    assert risk.discount_dv01 < 0
    assert risk.spread_dv01 < 0


def test_compounding_and_coupon_frequency_can_differ():
    from fintoolsom.dates import ActualActualICMA
    from fintoolsom.rates import Compounded, RateConvention

    annual = RateConvention(Compounded(1), ActualActualICMA())
    bond = bullet(convention=BondYieldConvention(annual, frequency=2))
    expected = 3 / 1.06**0.25 + 103 / 1.06**0.75
    assert bond.get_irr_from_present_value(T, expected).rate == pytest.approx(0.06)
