"""Interest-rate caps, floors, collars and individual caplets/floorlets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from ...dates import (
    AdjustmentDateConventionBase,
    ModifiedFollowingConvention,
    ScheduleGenerator,
    Term,
)
from ...market.conventions import PaymentFrequency
from ...market.index import InterestIndex, OvernightRateIndex, TermRateIndex
from ...rates import Rate

if TYPE_CHECKING:
    from ...market.currencies import Currency

_FREQ_TO_TENOR = {
    PaymentFrequency.MONTHLY: "1m",
    PaymentFrequency.QUARTERLY: "3m",
    PaymentFrequency.SEMIANNUAL: "6m",
    PaymentFrequency.ANNUAL: "1y",
}


def _strike_decimal(strike: float | Rate) -> float:
    return float(strike.rate) if isinstance(strike, Rate) else float(strike)


@dataclass(frozen=True)
class Caplet:
    """Single interest-rate caplet (or floorlet when ``is_cap=False``)."""

    notional: float
    strike: float
    fixing_date: date
    start_date: date
    end_date: date
    payment_date: date
    index: InterestIndex
    currency: Currency | None = None
    collateral_index: InterestIndex | None = None
    is_cap: bool = True
    is_buy: bool = True

    def __post_init__(self):
        if isinstance(self.strike, Rate):
            object.__setattr__(self, "strike", float(self.strike.rate))
        if self.notional <= 0:
            raise ValueError("Notional must be positive")
        if self.end_date <= self.start_date:
            raise ValueError("Caplet end_date must follow start_date")
        if self.payment_date < self.end_date:
            raise ValueError("Caplet payment_date cannot precede end_date")
        if self.currency is None:
            if self.index.currency is None:
                raise ValueError("Specify currency when index has no currency")
            object.__setattr__(self, "currency", self.index.currency)

    @property
    def sign(self) -> int:
        return 1 if self.is_buy else -1

    @property
    def option_sign(self) -> int:
        return 1 if self.is_cap else -1

    @property
    def accrual(self) -> float:
        return float(
            self.index.rate_convention.get_time_fraction(self.start_date, self.end_date)
        )


def Floorlet(
    notional: float,
    strike: float | Rate,
    fixing_date: date,
    start_date: date,
    end_date: date,
    payment_date: date,
    index: InterestIndex,
    currency: Currency | None = None,
    collateral_index: InterestIndex | None = None,
    is_buy: bool = True,
) -> Caplet:
    """Convenience constructor for a floorlet (``Caplet(..., is_cap=False)``)."""
    return Caplet(
        notional=notional,
        strike=_strike_decimal(strike),
        fixing_date=fixing_date,
        start_date=start_date,
        end_date=end_date,
        payment_date=payment_date,
        index=index,
        currency=currency,
        collateral_index=collateral_index,
        is_cap=False,
        is_buy=is_buy,
    )


@dataclass(frozen=True)
class CapFloorOption:
    """Portfolio of contiguous caplets or floorlets sharing index and strike."""

    caplets: tuple[Caplet, ...]
    is_cap: bool = True
    is_buy: bool = True

    def __post_init__(self):
        caplets = tuple(self.caplets)
        if not caplets:
            raise ValueError("Cap/Floor requires at least one caplet")
        object.__setattr__(self, "caplets", caplets)

    @property
    def notional(self) -> float:
        return self.caplets[0].notional

    @property
    def strike(self) -> float:
        return self.caplets[0].strike

    @property
    def index(self) -> InterestIndex:
        return self.caplets[0].index

    @property
    def currency(self) -> Currency:
        return self.caplets[0].currency

    @property
    def collateral_index(self) -> InterestIndex | None:
        return self.caplets[0].collateral_index

    @property
    def start_date(self) -> date:
        return self.caplets[0].start_date

    @property
    def maturity(self) -> date:
        return self.caplets[-1].payment_date

    def __len__(self) -> int:
        return len(self.caplets)

    def __iter__(self):
        return iter(self.caplets)


class Cap(CapFloorOption):
    """Interest-rate cap (strip of caplets)."""


class Floor(CapFloorOption):
    """Interest-rate floor (strip of floorlets)."""


@dataclass(frozen=True)
class Collar:
    """Long cap + short floor (or reversed when ``is_buy=False``)."""

    cap: Cap
    floor: Floor


def _build_caplets(
    notional: float,
    strike: float | Rate,
    start_date: date,
    term: Term,
    frequency: str | PaymentFrequency,
    adj_convention: AdjustmentDateConventionBase | None,
    index: InterestIndex,
    *,
    is_cap: bool,
    is_buy: bool = True,
    currency: Currency | None = None,
    collateral_index: InterestIndex | None = None,
    skip_first_period: bool = False,
) -> tuple[Caplet, ...]:
    freq = (
        PaymentFrequency(frequency.upper())
        if isinstance(frequency, str)
        else frequency
    )
    if freq not in _FREQ_TO_TENOR:
        raise ValueError(f"Unsupported cap/floor frequency: {freq}")
    adj = (
        ModifiedFollowingConvention(index.calendar)
        if adj_convention is None
        else adj_convention
    )
    dates = ScheduleGenerator.generate_schedule(
        start_date=start_date,
        maturity_tenor=str(term),
        frequency_tenor=_FREQ_TO_TENOR[freq],
        adj_conv=adj,
        maturity_adj_conv=term.adj_convention,
    )
    periods = list(zip(dates[:-1], dates[1:]))
    if skip_first_period and len(periods) > 1:
        periods = periods[1:]
    k = _strike_decimal(strike)
    out = []
    for s, e in periods:
        if isinstance(index, TermRateIndex):
            fixing = index.calendar.add_business_days(s, -index.spot_lag)
        elif isinstance(index, OvernightRateIndex):
            fixing = s
        else:
            fixing = s
        out.append(
            Caplet(
                notional=notional,
                strike=k,
                fixing_date=fixing,
                start_date=s,
                end_date=e,
                payment_date=e,
                index=index,
                currency=currency,
                collateral_index=collateral_index,
                is_cap=is_cap,
                is_buy=is_buy,
            )
        )
    return tuple(out)


def cap(
    notional: float,
    strike: float | Rate,
    start_date: date,
    term: Term,
    frequency: str | PaymentFrequency,
    adj_convention: AdjustmentDateConventionBase | None,
    index: InterestIndex,
    *,
    is_buy: bool = True,
    currency: Currency | None = None,
    collateral_index: InterestIndex | None = None,
    skip_first_period: bool = False,
) -> Cap:
    """Build a :class:`Cap` over a schedule."""
    return Cap(
        caplets=_build_caplets(
            notional,
            strike,
            start_date,
            term,
            frequency,
            adj_convention,
            index,
            is_cap=True,
            is_buy=is_buy,
            currency=currency,
            collateral_index=collateral_index,
            skip_first_period=skip_first_period,
        ),
        is_cap=True,
        is_buy=is_buy,
    )


def floor(
    notional: float,
    strike: float | Rate,
    start_date: date,
    term: Term,
    frequency: str | PaymentFrequency,
    adj_convention: AdjustmentDateConventionBase | None,
    index: InterestIndex,
    *,
    is_buy: bool = True,
    currency: Currency | None = None,
    collateral_index: InterestIndex | None = None,
    skip_first_period: bool = False,
) -> Floor:
    """Build a :class:`Floor` over a schedule."""
    return Floor(
        caplets=_build_caplets(
            notional,
            strike,
            start_date,
            term,
            frequency,
            adj_convention,
            index,
            is_cap=False,
            is_buy=is_buy,
            currency=currency,
            collateral_index=collateral_index,
            skip_first_period=skip_first_period,
        ),
        is_cap=False,
        is_buy=is_buy,
    )


def collar(
    notional: float,
    cap_strike: float | Rate,
    floor_strike: float | Rate,
    start_date: date,
    term: Term,
    frequency: str | PaymentFrequency,
    adj_convention: AdjustmentDateConventionBase | None,
    index: InterestIndex,
    *,
    is_buy: bool = True,
    currency: Currency | None = None,
    collateral_index: InterestIndex | None = None,
    skip_first_period: bool = False,
) -> Collar:
    """Build a :class:`Collar` (long cap / short floor when ``is_buy=True``)."""
    return Collar(
        cap=cap(
            notional,
            cap_strike,
            start_date,
            term,
            frequency,
            adj_convention,
            index,
            is_buy=is_buy,
            currency=currency,
            collateral_index=collateral_index,
            skip_first_period=skip_first_period,
        ),
        floor=floor(
            notional,
            floor_strike,
            start_date,
            term,
            frequency,
            adj_convention,
            index,
            is_buy=not is_buy,
            currency=currency,
            collateral_index=collateral_index,
            skip_first_period=skip_first_period,
        ),
    )
