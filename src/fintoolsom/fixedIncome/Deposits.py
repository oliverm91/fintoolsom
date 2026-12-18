from typing import Self
from datetime import date

from ..rates import Rate, CLP_DEPOSIT, UF_DEPOSIT, USD_DEPOSIT


class Deposit:
    def __init__(self, nemo: str, currency: str, payment_date: date, payment: float):
        self.currency = currency.lower()
        self.payment_date = payment_date
        self.payment = payment
        self.nemo = nemo

    def _quote(self, rate_value: float | Rate) -> Rate:
        if isinstance(rate_value, Rate):
            return rate_value
        convention = {"clp": CLP_DEPOSIT, "uf": UF_DEPOSIT, "clf": UF_DEPOSIT}.get(
            self.currency, USD_DEPOSIT
        )
        return Rate(convention, rate_value)

    def get_value(self, t: date, rate_value: float | Rate, fx: float = 1) -> float:
        return (
            self.payment
            * self._quote(rate_value).get_discount_factor(t, self.payment_date)
            * fx
        )

    def get_dv01(self, t: date, rate_value: float | Rate) -> float:
        """Signed sensitivity to one bp of the quoted rate (monthly for CLP)."""
        quote = self._quote(rate_value)
        rc = quote.rate_convention
        tf = rc.get_time_fraction(t, self.payment_date)
        return self.payment * rc.compounding.get_df_derivative(quote.rate, tf) / 10_000

    def get_duration(self, t: date, base_year_fraction: int = 365) -> float:
        dur = (self.payment_date - t).days / base_year_fraction
        return dur

    def copy(self) -> Self:
        return Deposit(self.nemo, self.currency, self.payment_date, self.payment)

    def __copy__(self) -> Self:
        return self.copy()
