from datetime import date
import pytest
import numpy as np
from fintoolsom.dates import (
    AccrualContext,
    ActualActualICMA,
    ActualActualISDA,
    Actual360,
    Actual365L,
    ThirtyE360ISDA,
    NL365,
)

A, B, C = date(2023, 8, 31), date(2024, 2, 29), date(2024, 8, 31)
CTX = AccrualContext(2, reference_dates=(A, B, C), termination_date=B)


@pytest.mark.parametrize(
    "tf",
    [
        ActualActualICMA(),
        ActualActualISDA(),
        Actual360(),
        Actual365L(),
        ThirtyE360ISDA(),
        NL365(),
    ],
)
def test_vector_fraction_matches_each_period(tf):
    def f(s, e):
        return tf.get_time_fraction(s, e, context=CTX)

    np.testing.assert_array_equal(f([A, B], [B, C]), [f(A, B), f(B, C)])
    np.testing.assert_array_equal(f(A, [B, C]), [f(A, B), f(A, C)])
    np.testing.assert_array_equal(f([A, B], C), [f(A, C), f(B, C)])
    with pytest.raises(ValueError):
        f([A, B], [C])


def test_reference_periods():
    tf = ActualActualICMA()
    t = date(2023, 12, 31)
    assert tf.get_time_fraction(t, C, context=CTX) == pytest.approx(0.5 + 60 / 364)
    assert tf.get_time_fraction(t, B, context=AccrualContext(2, A, B)) == 60 / 364
    assert Actual365L().get_time_fraction(A, t, context=CTX) == 122 / 366
    assert ThirtyE360ISDA().get_time_fraction(A, B, context=CTX) == 179 / 360
    with pytest.raises(ValueError, match="reference"):
        tf.get_time_fraction(A, C)
    with pytest.raises(ValueError, match="cover"):
        tf.get_time_fraction(A, C, context=AccrualContext(2, A, B))
    with pytest.raises(ValueError):
        AccrualContext(2, reference_dates=(B, A))
