from datetime import date, timedelta
from math import exp

import pytest

from fintoolsom.cashflows import OvernightLeg
from fintoolsom.dates import ModifiedFollowingConvention
from fintoolsom.fixedIncome import (
    BondRisk,
    FixedCoupon,
    InternationalBond,
    OvernightCoupon,
    TermRateCoupon,
)
from fintoolsom.market import (
    Currency,
    Market,
    OvernightRateIndex,
    OvernightRateHistory,
    Term,
    TermRateHistory,
    TermRateIndex,
    TermUnit,
)
from fintoolsom.rates import Rate, SOFR_CONVENTION, US_BOND_YIELD
from tests.factories.curve_factory import flat_curve

A, T, B, C = date(2025, 1, 3), date(2025, 1, 6), date(2025, 4, 3), date(2025, 7, 3)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)
TERM = TermRateIndex(
    "TERM",
    Term(3, TermUnit.M, ModifiedFollowingConvention()),
    spot_lag=0,
    currency=Currency.USD,
)
FUND = OvernightRateIndex("FUND", currency=Currency.USD)
SPREAD = Rate(SOFR_CONVENTION, 0.015)
FIXING = Rate(SOFR_CONVENTION, 0.03)


def market(t=T, projection=0.05, discount=0.04):
    m = Market(
        t,
        risk_free_index=FUND,
        curves={
            FUND: flat_curve(t, discount),
            SOFR: flat_curve(t, projection),
            TERM: flat_curve(t, projection),
        },
    )
    m.add_index(OvernightRateHistory(SOFR, {A: FIXING}))
    m.add_index(TermRateHistory(TERM, {A: FIXING}))
    return m


def bond(index=SOFR, spread=SPREAD):
    cls = OvernightCoupon if index is SOFR else TermRateCoupon
    return InternationalBond(
        [
            cls(1000, 0, A, B, B, spread, index=index),
            cls(1000, 1000, B, C, C, spread, index=index),
        ],
        "usd",
        1_000_000,
    )


@pytest.mark.parametrize("index", [SOFR, TERM])
def test_project_and_reprice(index):
    note, m = bond(index), market()
    fixed = (
        0.03 * 90 / 360
        if index is TERM
        else (1 + 0.03 * 3 / 360) * exp(0.05 * 87 / 365) - 1
    )
    first = 100 * (fixed + 0.015 * 90 / 360)
    second = 100 * (exp(0.05 * 91 / 365) + 0.015 * 91 / 360)
    expected = first * exp(-0.04 * 87 / 365) + second * exp(-0.04 * 178 / 365)
    v = note.valuate_from_market(T, m)
    assert v.accrued_interest == pytest.approx(100 * 0.045 * 3 / 360)
    assert v.present_value == pytest.approx(expected, abs=1e-10)
    assert v.clean_price == pytest.approx(expected - v.accrued_interest)
    assert v.amount == pytest.approx(expected * 10000)
    assert v.irr.rate_convention == US_BOND_YIELD
    snapshot = note.project(T, m)
    assert snapshot.flows_amount == pytest.approx([first, second])
    assert snapshot.get_present_value(T, v.irr) == pytest.approx(expected)
    assert note.flows_amount is None
    assert (
        note.valuate_from_market(T, market(projection=0.06)).dirty_price > v.dirty_price
    )
    assert note.valuate_from_market(T, m).dirty_price == v.dirty_price
    for key in ("clean_price", "dirty_price", "amount", "present_value", "irr"):
        quote = note.valuate(T, market=m, **{key: getattr(v, key)})
        assert quote.amount == pytest.approx(v.amount)
        assert quote.irr.rate == pytest.approx(v.irr.rate)
    with pytest.raises(ValueError, match="market"):
        note.valuate(T, clean_price=100)
    with pytest.raises(ValueError, match="settlement"):
        snapshot.valuate(B, clean_price=100)


def test_accrual_is_independent_of_future_forwards():
    note = bond()
    for p in (0.01, 0.35):
        m = market(projection=p)
        assert note.get_accrued_interest(T, market=m) == pytest.approx(
            100 * 0.045 * 3 / 360
        )
        settlement = T + timedelta(days=2)
        assert note.valuate_from_market(
            settlement, m
        ).accrued_interest == pytest.approx(
            100 * ((1 + 0.03 * 3 / 360) * exp(p * 2 / 365) - 1 + 0.015 * 5 / 360)
        )
    with pytest.raises(ValueError, match="precedes"):
        note.valuate_from_market(A, market())


def test_mixed_amortizing():
    coupons = [
        FixedCoupon(1000, 400, A, B, B, FIXING),
        OvernightCoupon(600, 600, B, C, C, SPREAD, index=SOFR),
    ]
    note = InternationalBond(coupons, "USD", 5000)
    v = note.valuate_from_market(T, market())
    assert v.accrued_interest == pytest.approx(100 * 0.03 * 3 / 360)
    assert coupons[0].residual == 1000
    on_reset = note.valuate(B, market=market(B), clean_price=100)
    assert on_reset.amount == pytest.approx(3000)
    assert on_reset.present_value == pytest.approx(60)
    assert on_reset.accrued_interest == 0
    assert note.copy().project(B, market(B)).flows_amount == pytest.approx(
        [60 * (exp(0.05 * 91 / 365) + 0.015 * 91 / 360)]
    )


def test_leg_input_and_lagged_payment():
    pay = B + timedelta(days=1)
    leg = OvernightLeg([OvernightCoupon(100, 100, A, B, pay, SPREAD)], SOFR, SPREAD)
    note = InternationalBond(leg, "usd", 100)
    v = note.valuate_from_market(B, market())
    earned = 100 * ((1 + 0.03 * 3 / 360) * exp(0.05 * 87 / 365) - 1 + 0.015 * 90 / 360)
    assert v.accrued_interest == pytest.approx(earned)
    assert v.amount == pytest.approx((100 + earned) * exp(-0.04 / 365))
    assert leg.coupons[0].index is None


def test_missing_fixings_and_bad_contracts():
    m = market()
    m.indexes_history.clear()
    with pytest.raises(KeyError):
        bond(TERM).valuate_from_market(T, m)
    with pytest.raises(TypeError):
        InternationalBond([OvernightCoupon(100, 100, A, B, B, SPREAD)], "usd", 100)
    with pytest.raises(ValueError, match="currencies"):
        InternationalBond(
            [OvernightCoupon(100, 100, A, B, B, SPREAD, index=SOFR)], "eur", 100
        )
    with pytest.raises(ValueError, match="repay"):
        InternationalBond(
            [OvernightCoupon(100, 0, A, B, B, SPREAD, index=SOFR)], "usd", 100
        )


@pytest.mark.parametrize("bps", [-50, 0, 150, 350])
@pytest.mark.parametrize(
    "key", ["dirty_price", "clean_price", "amount", "present_value", "irr"]
)
def test_margin_in_both_directions(bps, key):
    note, m = bond(), market()
    quote = note.valuate(T, market=m, discount_margin_bps=bps, fx=1.25)
    f1, f2 = note.project(T, m).flows_amount
    growth1 = exp(0.04 * 87 / 365) + bps / 10000 * 87 / 360
    growth2 = exp(0.04 * 91 / 365) + bps / 10000 * 91 / 360
    assert quote.dirty_price == pytest.approx((f1 + f2 / growth2) / growth1, abs=1e-11)
    back = note.valuate(T, market=m, fx=1.25, **{key: getattr(quote, key)})
    assert back.discount_margin_bps == pytest.approx(bps, abs=1e-8)
    assert back.amount == pytest.approx(quote.amount)
    assert quote.accrued_interest == pytest.approx(100 * 0.045 * 3 / 360)


def test_margin_equals_quoted_spread_at_par_on_reset():
    note = bond()
    m = market(A, projection=0.04, discount=0.04)
    m.indexes_history.clear()
    v = note.valuate(A, market=m, discount_margin_bps=150)
    assert v.clean_price == pytest.approx(100, abs=1e-11)
    assert note.valuate(
        A, market=m, clean_price=100
    ).discount_margin_bps == pytest.approx(150)
    assert note.valuate_from_market(A, m).discount_margin_bps == 0
    assert (
        note.valuate_from_market(A, m, discount_curve=flat_curve(A, 0.07)).amount
        < v.amount
    )


def test_margin_basis_and_validation():
    from fintoolsom.dates import Actual365

    m = market(A, projection=0.04, discount=0.04)
    note = InternationalBond(
        bond().coupons[:], "usd", 100, discount_margin_basis=Actual365()
    )
    assert note.copy().valuate(
        A, market=m, clean_price=100
    ).discount_margin_bps == pytest.approx(150 * 365 / 360)
    for kw in [
        dict(discount_margin_bps=150, dirty_price=100),
        dict(discount_margin_bps=-50000),
        dict(discount_margin_bps=float("nan")),
    ]:
        with pytest.raises(ValueError):
            note.valuate(A, market=m, **kw)
    with pytest.raises(ValueError, match="discount curve"):
        note.project(A, m).valuate(A, discount_margin_bps=150)


@pytest.mark.parametrize("index", [SOFR, TERM])
def test_risk_against_repricing(index):
    note, m = bond(index), market()
    original = m.curves.copy()

    def value(p=0.05, d=0.04, s=100):
        return note.valuate(T, market=market(T, p, d), discount_margin_bps=s).amount

    projection = (value(p=0.0501) - value(p=0.0499)) / 2
    discount = (value(d=0.0401) - value(d=0.0399)) / 2
    spread = (value(s=101) - value(s=99)) / 2
    total = (value(0.0501, 0.0401) - value(0.0499, 0.0399)) / 2
    risk = note.get_risk(T, m, discount_margin_bps=100)
    assert isinstance(risk, BondRisk)
    assert risk.projection_dv01 == pytest.approx(projection, abs=1e-8)
    assert risk.discount_dv01 == pytest.approx(discount, abs=1e-8)
    assert risk.spread_dv01 == pytest.approx(spread, abs=1e-8)
    assert risk.dv01 == pytest.approx(total, abs=1e-8)
    assert note.get_dv01(T, market=m, discount_margin_bps=100) == pytest.approx(
        total, abs=1e-8
    )
    assert m.curves == original
    irr = note.valuate_from_market(T, m).irr
    snapshot = note.project(T, m)
    up, down = (snapshot.valuate(T, irr=irr.bump_bps(b)).amount for b in (1, -1))
    assert note.get_dv01(T, irr, market=m) == pytest.approx((up - down) / 2, rel=1e-7)
    fast = note.valuate_from_market(T, m, compute_irr=False)
    assert fast.irr is None
    assert fast.discount_margin_bps == 0.0


def test_joint_curve_risk_offsets_at_reset():
    note = bond()
    m = Market(A, risk_free_index=SOFR, curves={SOFR: flat_curve(A, 0.05)})
    assert note.get_dv01(A, market=m, discount_margin_bps=150) == pytest.approx(
        0, abs=1e-8
    )
    risk = note.get_risk(A, m)
    assert risk.discount_dv01 < 0
    assert risk.projection_dv01 > 0
    assert risk.spread_dv01 < 0
    assert note.get_dv01(A, Rate(US_BOND_YIELD, 0.04), market=m) < 0
    assert bond(TERM).get_risk(B, market(B - timedelta(days=1))).projection_dv01 > 0


def test_coupon_sequence_and_common_terms():
    from tests.factories.clbond_factory import btp0470930

    fixed = btp0470930()
    assert fixed.index is fixed.spread is None
    assert len(fixed.coupons) == 25
    assert fixed.coupons[0] is next(iter(fixed.coupons))
    assert fixed.coupons[-1].amortization == 100
    assert fixed.fixed_rate == fixed.coupons[0].accrue_rate
    note = bond()
    assert note.coupons[:1] == [note.coupons[0]]
    assert note.coupons[0].index is note.index is SOFR
    assert note.coupons.spread == note.spread == SPREAD
    assert note.fixed_rate is None
    assert note.indexes == (SOFR, SOFR)
    assert note.spreads == (SPREAD, SPREAD)
    assert note.with_spread(FIXING).spread == FIXING
    assert note.spread == SPREAD
    assert (
        note.bump_spread_bps(10).valuate_from_market(T, market()).amount
        > note.valuate_from_market(T, market()).amount
    )


def test_steps_and_mixed_terms_are_unambiguous():
    step = InternationalBond(
        [
            OvernightCoupon(100, 0, A, B, B, SPREAD, index=SOFR),
            OvernightCoupon(100, 100, B, C, C, FIXING, index=SOFR),
        ],
        "usd",
        100,
    )
    assert step.index is SOFR
    with pytest.raises(ValueError, match="spreads"):
        _ = step.spread
    bumped = step.project(T, market()).bump_spread_bps(-5)
    assert bumped.flows_amount is None
    assert bumped.spreads == (SPREAD.bump_bps(-5), FIXING.bump_bps(-5))
    assert step.with_spread(SPREAD).spread == SPREAD
    mixed = InternationalBond(
        [FixedCoupon(100, 0, A, B, B, FIXING), step.coupons[1]], "usd", 100
    )
    assert mixed.fixed_rates == (FIXING, None)
    assert mixed.indexes == (None, SOFR)
    assert mixed.with_spread(SPREAD).spreads == (None, SPREAD)
    for name in ("spread", "index", "fixed_rate"):
        with pytest.raises(ValueError):
            getattr(mixed, name)
