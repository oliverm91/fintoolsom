from datetime import date

import pytest

from fintoolsom.cashflows.coupons import FixedCoupon
from fintoolsom.dates import (
    AccrualContext,
    Actual360,
    ActualDayCountConvention,
    ThirtyE360ISDA,
)
from fintoolsom.fixedIncome import Coupon
from fintoolsom.rates import (
    CL_BOND_YIELD,
    ICP_CONVENTION,
    SOFR_CONVENTION,
    UF_DEPOSIT,
    US_BOND_YIELD,
    USD_CORPORATE,
    Linear,
    Rate,
    RateConvention,
)
from tests.factories.curve_factory import flat_curve

A, B, C = date(2023, 8, 31), date(2024, 2, 29), date(2024, 8, 31)


def test_uf_convention():
    assert SOFR_CONVENTION == ICP_CONVENTION == UF_DEPOSIT
    assert UF_DEPOSIT == RateConvention(Linear(), time_fraction=Actual360())
    assert Rate(UF_DEPOSIT, 0.05).get_discount_factor(A, B) == pytest.approx(
        1 / (1 + 0.05 * 182 / 360)
    )
    assert RateConvention() == CL_BOND_YIELD


def test_convention_requires_a_time_fraction():
    with pytest.raises(TypeError, match="TimeFraction"):
        RateConvention(Linear(), ActualDayCountConvention)
    with pytest.raises(TypeError, match="interest convention"):
        RateConvention(Actual360(), Actual360())


def test_icma_rate_roundtrip():
    ctx = AccrualContext(2, reference_dates=(A, B, C))
    rate = Rate(US_BOND_YIELD, 0.06)
    assert rate.get_discount_factor(A, [B, C], context=ctx) == pytest.approx(
        [1 / 1.03, 1 / 1.03**2]
    )
    assert Rate.from_discount_factor(
        US_BOND_YIELD, 1 / 1.03, A, B, context=ctx
    ).rate == pytest.approx(0.06)
    assert rate.convert_to(CL_BOND_YIELD, A, C, context=ctx).convert_to(
        US_BOND_YIELD, A, C, context=ctx
    ).rate == pytest.approx(0.06)
    assert Rate.from_wealth_factor(USD_CORPORATE, 1.03, A, date(2024, 3, 1)).rate > 0


def test_schedule_context_is_shared_by_curves_and_coupons():
    ctx = AccrualContext(2, A, B)
    rate = Rate(US_BOND_YIELD, 0.06)
    swap = FixedCoupon(100, 0, A, B, B, rate, context=ctx)
    coupon = Coupon(0, 3, 100, A, B, US_BOND_YIELD, context=ctx)
    assert swap.flow == pytest.approx(coupon.interest)
    assert coupon.copy().accrue_rate.rate == pytest.approx(rate.rate)
    curve = flat_curve(A, 0.04)
    y = curve.get_zero_rate(B, US_BOND_YIELD, context=ctx)
    assert y.get_discount_factor(A, B, context=ctx) == pytest.approx(curve.get_df(B))
    assert curve.get_forward_rate(
        A, B, US_BOND_YIELD, context=ctx
    ).rate == pytest.approx(y.rate)


def test_fixed_coupon_preserves_termination_when_context_is_supplied():
    rate = Rate(RateConvention(Linear(), ThirtyE360ISDA()), 0.06)
    ctx = AccrualContext(2, A, B)
    coupon = FixedCoupon(100, 0, A, B, B, rate, context=ctx, termination_date=B)
    assert coupon.flow == pytest.approx(6 * 179 / 360)
    assert ctx.termination_date is None
