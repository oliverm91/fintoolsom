import numpy as np
import pytest

from fintoolsom.rates import (
    Linear,
    Continuous,
    Compounded,
    LinearInterestConvention,
    CompoundedInterestConvention,
    ExponentialInterestConvention,
)


@pytest.mark.parametrize(
    "interest",
    [
        Linear(),
        Continuous(),
        Compounded(),
        Compounded(2),
        Compounded(4),
        Compounded(12),
        LinearInterestConvention,
        CompoundedInterestConvention,
        ExponentialInterestConvention,
    ],
)
def test_discount_factor_derivatives(interest):
    r = np.array([-0.01, 0, 0.06])
    t = np.array([0.5, 1, 3.1])
    h = 1e-5
    df = interest.get_df_from_rate
    first = interest.get_df_derivative
    np.testing.assert_allclose(
        first(r, t), (df(r + h, t) - df(r - h, t)) / (2 * h), rtol=1e-8
    )
    np.testing.assert_allclose(
        interest.get_df_second_derivative(r, t),
        (first(r + h, t) - first(r - h, t)) / (2 * h),
        rtol=1e-8,
    )
    np.testing.assert_allclose(interest.get_rate_from_df(df(r, t), t), r, atol=1e-14)


@pytest.mark.parametrize("frequency", [0, -1, 0.5, True])
def test_invalid_frequency(frequency):
    with pytest.raises(ValueError):
        Compounded(frequency)


def test_semiannual():
    interest = Compounded(2)
    assert interest.get_wf_from_rate(0.06, 1) == pytest.approx(1.03**2)
    assert interest.get_rate_from_wf(1.03, 0.5) == pytest.approx(0.06)
    with pytest.raises(ValueError):
        interest.get_df_from_rate(-2, 1)
