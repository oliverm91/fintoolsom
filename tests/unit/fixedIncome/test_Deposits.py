from datetime import date
import pytest
from fintoolsom.fixedIncome import Deposit
from fintoolsom.rates import Rate, UF_DEPOSIT, USD_CORPORATE


@pytest.fixture
def sample_deposit() -> Deposit:
    return Deposit("TEST", "usd", date(2024, 7, 1), 1000)


def test_deposit_get_value_scales_linearly_with_fx(sample_deposit):
    t = date(2024, 1, 1)
    rate_value = 0.05
    value = sample_deposit.get_value(t, rate_value)
    value_fx2 = sample_deposit.get_value(t, rate_value, fx=2)
    assert value_fx2 == pytest.approx(2 * value)


def test_deposit_get_duration_matches_act365_year_fraction(sample_deposit):
    t = date(2024, 1, 1)
    duration = sample_deposit.get_duration(t)
    expected = (sample_deposit.payment_date - t).days / 365
    assert duration == pytest.approx(expected)


def test_deposit_get_dv01_is_negative_for_positive_rate(sample_deposit):
    t = date(2024, 1, 1)
    dv01 = sample_deposit.get_dv01(t, 0.05)
    assert dv01 < 0


@pytest.mark.parametrize(
    "currency, base", [("clp", 30), ("usd", 360), ("uf", 360), ("clf", 360)]
)
def test_signed_dv01_per_bp_of_quote(currency, base):
    deposit = Deposit("test", currency, date(2024, 3, 31), 1_000_000)
    t = date(2024, 1, 1)
    y = 0.005
    assert deposit.get_value(t, y) == pytest.approx(1_000_000 / (1 + y * 90 / base))
    h = 1e-6
    slope = (deposit.get_value(t, y + h) - deposit.get_value(t, y - h)) / (2 * h)
    assert deposit.get_dv01(t, y) == pytest.approx(slope / 10_000, rel=1e-8)
    if currency in ("uf", "clf"):
        assert deposit.get_value(t, Rate(UF_DEPOSIT, y)) == deposit.get_value(t, y)
    quote = Rate(USD_CORPORATE, 0.06)
    assert deposit.get_value(t, quote) == pytest.approx(
        deposit.payment * quote.get_discount_factor(t, deposit.payment_date)
    )
