"""Discrete variation margin ledger. Positive balances are collateral received."""

from dataclasses import dataclass
from datetime import timedelta
import numpy as np

from ..market import Currency, OvernightIndex
from .bond_collateral import EligibleBondCollateral


@dataclass(frozen=True)
class EligibleCollateral:
    """Deliverable cash. Spread and all-in floor are annual Act/365 decimals."""

    currency: Currency
    remuneration_index: OvernightIndex
    remuneration_spread: float = 0.0
    remuneration_floor: float | None = None
    haircut: float = 0.0
    fx_haircut: float = 0.0

    @property
    def credit_fraction(self):
        return (1 - self.haircut) * (1 - self.fx_haircut)

    def __post_init__(self):
        if not (0 <= self.haircut < 1 and 0 <= self.fx_haircut < 1):
            raise ValueError("Cash haircuts must be in [0, 1)")
        if (
            not isinstance(self.currency, Currency)
            or not self.currency.is_deliverable
            or not isinstance(self.remuneration_index, OvernightIndex)
            or self.remuneration_index.currency != self.currency
        ):
            raise ValueError(
                "Expected a deliverable currency and matching overnight index"
            )
        if not np.isfinite(self.remuneration_spread) or (
            self.remuneration_floor is not None
            and not np.isfinite(self.remuneration_floor)
        ):
            raise ValueError("Expected finite remuneration terms")


@dataclass(frozen=True)
class CSA:
    """Margin terms. A nonempty eligible_collateral opts into CollVA.

    FULL permits switching on each call, INCREMENTAL_ONLY chooses only
    new postings, and NONE always uses the first asset. Use the legacy collateral
    currency/index pair for margin simulation without a valuation adjustment.
    """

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
    eligible_collateral: tuple[EligibleCollateral | EligibleBondCollateral, ...] = ()
    substitution_mode: str = "FULL"
    ctd_funding_spread: float = 0.0

    def __post_init__(self):
        assets = tuple(self.eligible_collateral)
        object.__setattr__(self, "eligible_collateral", assets)
        if self.substitution_mode not in {"FULL", "INCREMENTAL_ONLY", "NONE"}:
            raise ValueError("Invalid collateral substitution mode")
        if assets:
            if (
                self.collateral_index is not None
                or self.collateral_currency is not None
            ):
                raise ValueError("Use eligible_collateral alone for CollVA")
            if not all(
                isinstance(a, (EligibleCollateral, EligibleBondCollateral))
                for a in assets
            ):
                raise TypeError("Expected eligible cash or bond terms")
            if any(item in assets[:i] for i, item in enumerate(assets)):
                raise ValueError("Duplicate eligible collateral terms")
        terms = [
            self.threshold_own,
            self.threshold_cpty,
            self.mta_own,
            self.mta_cpty,
            self.rounding,
        ]
        lags = [self.call_days, self.settlement_days, self.mpor_days]
        if (
            not np.isfinite(
                [*terms, self.independent_amount, self.ctd_funding_spread]
            ).all()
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

    def _transfer(self, delta):
        valid = (delta >= self.mta_cpty) | (delta <= -self.mta_own)
        if self.rounding:
            delta = np.trunc(delta / self.rounding) * self.rounding
        return np.where(valid, delta, 0.0)


CollateralAgreement = CSA


@dataclass
class CollateralLedger:
    """Margin ledger. Bond and multi-asset totals are in reporting currency.

    For eligible collateral, asset_balances holds native units by date,
    path and asset. Bond units denote original face. Single cash totals
    retain legacy native units. Asset calls are signed native transfers.
    Asset values are gross market values in reporting currency.
    Effective collateral is always in reporting currency.
    """

    calls: np.ndarray
    settled: np.ndarray
    balance: np.ndarray
    effective: np.ndarray
    pending: np.ndarray
    asset_balances: np.ndarray | None = None
    collva_rate: np.ndarray | None = None
    asset_calls: np.ndarray | None = None
    asset_values: np.ndarray | None = None


class CollateralSimulator:
    @staticmethod
    def simulate(csa, dates, mtm, discounts, *, fx=1.0, initial=0.0):
        """Calls, pending transfers and balance in collateral units.

        Supply a single, already remunerated account. For eligible collateral
        schedules use ExposureCalculator.calculate with a simulation.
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
                calls[i] = csa._transfer(transfer)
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

    @staticmethod
    def _simulate_buckets(csa, dates, mtm, discounts, prices, rankings):
        """Fix cash or original face at call and reprice through settlement.

        Calls, pending and settlements use collateral value after asset
        haircuts. Thresholds, rounding and MTA use reporting currency.
        """
        if (
            not np.isfinite(mtm).all()
            or not np.isfinite(prices).all()
            or np.any(prices < 0)
            or not np.isfinite(discounts).all()
            or np.any(discounts <= 0)
        ):
            raise ValueError("Invalid collateral inputs")
        assets = csa.eligible_collateral[: prices.shape[-1]]
        fractions = np.array([a.credit_fraction for a in assets])
        calls, settled, balance, effective, pending = (
            np.zeros_like(mtm) for _ in range(5)
        )
        units = np.zeros_like(prices)
        asset_calls = np.zeros_like(prices)
        outstanding = np.zeros_like(prices[0])
        schedule = dict(csa.schedule(dates[0], dates[-1]))
        rows = {d: i for i, d in enumerate(dates)}
        due = {}
        scores = np.zeros_like(prices[0])
        for i, day in enumerate(dates):
            credit = prices[i] * fractions
            if i:
                units[i] = units[i - 1] * discounts[i - 1] / discounts[i]
            if day in due:
                transfer = due.pop(day)
                units[i] += transfer
                outstanding -= transfer
                settled[i] = (transfer * credit).sum(axis=1)
            # Principal and coupons go back to the owner. A redeemed
            # security no longer covers VM, including during the MPOR.
            units[i][credit == 0] = 0
            if day in schedule:
                settlement = schedule[day]
                scores = rankings.get(i, scores)
                eligible = (credit > 0) & np.array(
                    [
                        not isinstance(a, EligibleBondCollateral)
                        or settlement < a.bond.end_dates[-1]
                        for a in assets
                    ]
                )
                scores = np.where(eligible, scores, -np.inf)
                # A bond redeeming by settlement cannot be returned or
                # retained. Call for replacement in either substitution mode.
                current = np.where(eligible, (units[i] + outstanding) * credit, 0.0)
                total = current.sum(axis=1)
                delta = csa.target(mtm[i]) - total
                calls[i] = csa._transfer(delta)
                target = total + calls[i]
                desired = np.zeros_like(current)
                if csa.substitution_mode == "INCREMENTAL_ONLY":
                    # Return the least attractive same-side holdings first.
                    order = np.argsort(-scores, axis=1, kind="stable")
                    available = np.maximum(current * np.sign(target[:, None]), 0.0)
                    sorted_value = np.take_along_axis(available, order, axis=1)
                    kept = np.minimum(
                        np.cumsum(sorted_value, axis=1), abs(target[:, None])
                    )
                    retained = np.diff(kept, axis=1, prepend=0.0)
                    np.put_along_axis(
                        desired, order, retained * np.sign(target[:, None]), axis=1
                    )
                best = scores.argmax(axis=1)
                addition = target - desired.sum(axis=1)
                if np.any((addition != 0) & ~np.isfinite(scores).any(axis=1)):
                    raise ValueError(
                        f"No eligible collateral for settlement on {settlement}"
                    )
                desired[np.arange(len(best)), best] += addition
                transfer = asset_calls[i]
                np.divide(desired - current, credit, where=credit > 0, out=transfer)
                if settlement == day:
                    units[i] += transfer
                    settled[i] += calls[i]
                else:
                    outstanding += transfer
                    if settlement in rows:
                        due[settlement] = due.get(settlement, 0.0) + transfer
            balance[i] = (units[i] * prices[i]).sum(axis=1)
            pending[i] = (outstanding * credit).sum(axis=1)
            cutoff = csa.shift(day, -csa.mpor_days)
            j = np.searchsorted(dates, cutoff, side="right") - 1
            if j >= 0:
                frozen = units[j] * discounts[j] / discounts[i]
                effective[i] = (frozen * credit).sum(axis=1) * (1 - csa.haircut)
        return CollateralLedger(
            calls,
            settled,
            balance,
            effective,
            pending,
            units,
            asset_calls=asset_calls,
            asset_values=units * prices,
        )
