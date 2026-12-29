"""Market volatility quotes for interest-rate caps, floors, and swaptions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..dates import Term, TermUnit
from ..models.sabr import RateVolType
from .conventions import PaymentFrequency
from .index import Index


def term_to_years(term: Term | float | int) -> float:
    """Convert a :class:`Term` or numeric year count to Act/365 year fraction."""
    if isinstance(term, (int, float)):
        val = float(term)
        if val <= 0:
            raise ValueError(f"Term in years must be positive, got {val}.")
        return val
    if term.unit == TermUnit.Y:
        return float(term.value)
    if term.unit == TermUnit.M:
        return float(term.value) / 12.0
    if term.unit == TermUnit.W:
        return float(term.value) * 7.0 / 365.0
    if term.unit == TermUnit.D:
        return float(term.value) / 365.0
    raise ValueError(f"Unsupported term unit: {term.unit}")


@dataclass(frozen=True)
class CapFloorVolQuote:
    """Flat market volatility quote for an interest-rate cap or floor.

    ``vol`` is expressed in decimal: e.g. ``0.0085`` for 85 bps normal vol, or
    ``0.25`` for 25% shifted-Black vol. Use :meth:`from_bps` for normal quotes
    given in basis points.
    """

    quote_date: date
    index: Index
    maturity: Term | float
    vol: float
    vol_type: RateVolType = RateVolType.NORMAL
    strike: float | None = None
    strike_spread: float | None = None
    shift: float = 0.0
    is_cap: bool = True
    frequency: PaymentFrequency = PaymentFrequency.QUARTERLY
    skip_first_period: bool = True
    collateral_index: Index | None = None

    def __post_init__(self) -> None:
        if self.vol <= 0:
            raise ValueError(f"Volatility must be positive, got {self.vol}.")
        if self.strike is not None and self.strike_spread is not None:
            raise ValueError("Specify either strike or strike_spread, not both.")
        if self.shift < 0:
            raise ValueError(f"Shift must be non-negative, got {self.shift}.")

    @property
    def maturity_years(self) -> float:
        return term_to_years(self.maturity)

    @property
    def is_atm(self) -> bool:
        return self.strike is None and (
            self.strike_spread is None or abs(self.strike_spread) < 1e-12
        )

    @classmethod
    def from_bps(
        cls,
        quote_date: date,
        index: Index,
        maturity: Term | float,
        vol_bps: float,
        **kwargs,
    ) -> CapFloorVolQuote:
        """Create a normal (Bachelier) cap/floor quote from basis points."""
        return cls(
            quote_date=quote_date,
            index=index,
            maturity=maturity,
            vol=float(vol_bps) * 1e-4,
            vol_type=RateVolType.NORMAL,
            **kwargs,
        )


@dataclass(frozen=True)
class SwaptionVolQuote:
    """European swaption volatility quote by ``(expiry, swap_tenor, strike)``.

    ``vol`` is in decimal: e.g. ``0.0090`` for 90 bps normal vol. Use
    :meth:`from_bps` when quoting normal vol in basis points.
    """

    quote_date: date
    index: Index
    expiry: Term | float
    swap_tenor: Term | float
    vol: float
    vol_type: RateVolType = RateVolType.NORMAL
    strike: float | None = None
    strike_spread: float | None = None
    shift: float = 0.0
    payer: bool = True
    collateral_index: Index | None = None

    def __post_init__(self) -> None:
        if self.vol <= 0:
            raise ValueError(f"Volatility must be positive, got {self.vol}.")
        if self.strike is not None and self.strike_spread is not None:
            raise ValueError("Specify either strike or strike_spread, not both.")
        if self.shift < 0:
            raise ValueError(f"Shift must be non-negative, got {self.shift}.")

    @property
    def expiry_years(self) -> float:
        return term_to_years(self.expiry)

    @property
    def swap_tenor_years(self) -> float:
        return term_to_years(self.swap_tenor)

    @property
    def is_atm(self) -> bool:
        return self.strike is None and (
            self.strike_spread is None or abs(self.strike_spread) < 1e-12
        )

    @classmethod
    def from_bps(
        cls,
        quote_date: date,
        index: Index,
        expiry: Term | float,
        swap_tenor: Term | float,
        vol_bps: float,
        **kwargs,
    ) -> SwaptionVolQuote:
        """Create a normal (Bachelier) swaption quote from basis points."""
        return cls(
            quote_date=quote_date,
            index=index,
            expiry=expiry,
            swap_tenor=swap_tenor,
            vol=float(vol_bps) * 1e-4,
            vol_type=RateVolType.NORMAL,
            **kwargs,
        )
