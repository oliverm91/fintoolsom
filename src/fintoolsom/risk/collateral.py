"""Discrete variation margin ledger. Positive balances are collateral received."""

from dataclasses import dataclass
from datetime import timedelta
import numpy as np


@dataclass(frozen=True)
class CSA:
    threshold_own: float = 0.0
    threshold_cpty: float = 0.0
    mta_own: float = 0.0
    mta_cpty: float = 0.0
    independent_amount: float = 0.0
    call_days: int = 1
    settlement_days: int = 0
    mpor_days: int = 0
    haircut: float = 0.0
    rounding: float = 0.0
    csa_type: str = "BILATERAL"
    calendar: object = None
    collateral_currency: object = None
    collateral_index: object = None
    reuse_received: bool = True

    def __post_init__(self):
        terms = [
            self.threshold_own,
            self.threshold_cpty,
            self.mta_own,
            self.mta_cpty,
            self.rounding,
        ]
        lags = [self.call_days, self.settlement_days, self.mpor_days]
        if (
            not np.isfinite([*terms, self.independent_amount]).all()
            or min(terms) < 0
            or not 0 <= self.haircut < 1
            or any(not isinstance(x, int) or x < 0 for x in lags)
            or not self.call_days
            or not isinstance(self.reuse_received, bool)
            or self.csa_type
            not in {"BILATERAL", "UNILATERAL_POST", "UNILATERAL_RECEIVE", "NONE"}
        ):
            raise ValueError("Invalid CSA terms")

    def shift(self, day, n):
        return (
            self.calendar.add_business_days(day, n)
            if self.calendar and n
            else day + timedelta(days=n)
        )

    def schedule(self, start, end):
        call = self.calendar.add_business_days(start, 0) if self.calendar else start
        while call <= end:
            yield call, self.shift(call, self.settlement_days)
            call = self.shift(call, self.call_days)

    def target(self, mtm):
        receive = np.maximum(mtm - self.threshold_cpty, 0.0)
        post = np.maximum(-mtm - self.threshold_own, 0.0)
        total = (receive - post + self.independent_amount) / (1 - self.haircut)
        if self.csa_type == "UNILATERAL_POST":
            return np.minimum(0, total)
        if self.csa_type == "UNILATERAL_RECEIVE":
            return np.maximum(0, total)
        if self.csa_type == "NONE":
            return np.zeros_like(mtm)
        return total


CollateralAgreement = CSA


@dataclass
class CollateralLedger:
    calls: np.ndarray
    settled: np.ndarray
    balance: np.ndarray
    effective: np.ndarray
    pending: np.ndarray


class CollateralSimulator:
    @staticmethod
    def simulate(csa, dates, mtm, discounts, *, fx=1.0, initial=0.0):
        """Calls, pending transfers and balance in collateral units.

        fx is reporting currency per collateral unit. Effective collateral
        freezes the last eligible balance at the beginning of the MPOR,
        then accrues it to closeout and converts it at closeout FX.
        """
        mtm = np.asarray(mtm, float)
        df = np.broadcast_to(discounts, mtm.shape)
        fx = np.broadcast_to(fx, mtm.shape)
        if (
            mtm.ndim != 2
            or len(mtm) != len(dates)
            or not len(dates)
            or any(d >= e for d, e in zip(dates, dates[1:]))
            or np.any(df <= 0)
            or np.any(fx <= 0)
            or not np.isfinite([mtm, df, fx]).all()
        ):
            raise ValueError("Invalid collateral inputs")
        calls, settled, balance, effective, pending = (
            np.zeros_like(mtm) for _ in range(5)
        )
        when = dict(csa.schedule(dates[0], dates[-1]))
        index = {d: i for i, d in enumerate(dates)}
        if any(d not in index for d in (*when, *when.values()) if d <= dates[-1]):
            raise ValueError("Include all CSA calls and settlements in SimulationGrid")
        for i, d in enumerate(dates):
            balance[i] = (
                initial if i == 0 else balance[i - 1] * df[i - 1] / df[i] + settled[i]
            )
            pending[i] = 0 if i == 0 else pending[i - 1] - settled[i]
            if d in when:
                transfer = csa.target(mtm[i] / fx[i]) - balance[i] - pending[i]
                valid = (transfer >= csa.mta_cpty) | (transfer <= -csa.mta_own)
                if csa.rounding:
                    transfer = np.trunc(transfer / csa.rounding) * csa.rounding
                calls[i] = np.where(valid, transfer, 0.0)
                due = when[d]
                if due == d:
                    balance[i] += calls[i]
                    settled[i] += calls[i]
                else:
                    pending[i] += calls[i]
                    if due in index:
                        settled[index[due]] += calls[i]
            cutoff = csa.shift(d, -csa.mpor_days)
            if cutoff < dates[0]:
                frozen = initial * df[0] / df[i]
            else:
                j = np.searchsorted(dates, cutoff, side="right") - 1
                frozen = balance[j] * df[j] / df[i]
            effective[i] = frozen * fx[i] * (1 - csa.haircut)
        return CollateralLedger(calls, settled, balance, effective, pending)
