from datetime import date
import pytest
from fintoolsom.dates import AccrualContext, Actual360, ActualDayCountConvention
from fintoolsom.rates import (
    Linear,
    Rate,
    RateConvention,
    LinearInterestConvention,
    UF_DEPOSIT,
    US_BOND_YIELD,
    CL_BOND_YIELD,
    USD_CORPORATE,
)

A, B, C = date(2023, 8, 31), date(2024, 2, 29), date(2024, 8, 31)


def test_uf_convention():
    legacy = RateConvention(LinearInterestConvention, ActualDayCountConvention, 360)
    assert UF_DEPOSIT == legacy == RateConvention(Linear(), time_fraction=Actual360())
    assert Rate(UF_DEPOSIT, 0.05).get_discount_factor(A, B) == pytest.approx(
        1 / (1 + 0.05 * 182 / 360)
    )
    assert RateConvention() == CL_BOND_YIELD
    with pytest.raises(TypeError):
        RateConvention(Linear(), Actual360(), 365)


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
