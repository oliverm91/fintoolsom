"""Abstract capital models for instrument, counterparty, and portfolio KVA."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ..market import Currency
from ..portfolio import BondPosition, Position, ScenarioValuation
from .exposure import Counterparty, ExposureProfile, NettingSet


CapitalSurvival = Literal["joint", "own", "none"]
_VALID_SURVIVAL = ("joint", "own", "none")
_PORTFOLIO_SURVIVAL = ("own", "none")


@dataclass(frozen=True)
class InstrumentCapitalContext:
    """Inputs provided to an InstrumentCapitalModel for a single trade."""

    trade_id: str
    position: Position | BondPosition | None
    exposure: ExposureProfile
    mtm: np.ndarray | None = None
    counterparty: Counterparty | None = None
    netting_set: NettingSet | None = None
    simulation: object | None = None
    ccp: object | None = None
    clearing_account: object | None = None

    @property
    def dates(self) -> tuple[date, ...]:
        return self.exposure.dates

    @property
    def currency(self) -> Currency | None:
        return self.exposure.currency


@dataclass(frozen=True)
class CounterpartyCapitalContext:
    """Inputs provided to a CounterpartyCapitalModel for one counterparty."""

    counterparty: Counterparty | None
    exposure: ExposureProfile
    positions: Mapping[str, Position | BondPosition] = field(default_factory=dict)
    netting_sets: tuple[NettingSet, ...] = ()
    valuation: ScenarioValuation | None = None
    simulation: object | None = None

    @property
    def dates(self) -> tuple[date, ...]:
        return self.exposure.dates

    @property
    def currency(self) -> Currency | None:
        return self.exposure.currency


@dataclass(frozen=True)
class CCPCapitalContext:
    """Inputs provided to a CCPCapitalModel for one CCP clearing account."""

    ccp: object
    account: object
    exposure: ExposureProfile
    positions: Mapping[str, Position | BondPosition] = field(default_factory=dict)
    netting_set: NettingSet | None = None
    valuation: ScenarioValuation | None = None
    simulation: object | None = None

    @property
    def dates(self) -> tuple[date, ...]:
        return self.exposure.dates

    @property
    def currency(self) -> Currency | None:
        return self.exposure.currency


@dataclass(frozen=True)
class PortfolioCapitalContext:
    """Inputs provided to a PortfolioCapitalModel across the entire book."""

    positions: Mapping[str, Position | BondPosition]
    counterparties: tuple[Counterparty, ...]
    exposures: Mapping[str, ExposureProfile]
    dates: tuple[date, ...]
    discounts: np.ndarray
    measure: str
    currency: Currency | None = None
    valuation: ScenarioValuation | None = None
    simulation: object | None = None
    ccps: tuple = ()
    ccp_exposures: Mapping[str, ExposureProfile] = field(default_factory=dict)


class _DefaultName:
    """Non-data descriptor returning the class name unless overridden."""

    def __get__(self, obj, owner=None) -> str:
        return (owner if obj is None else type(obj)).__name__


class CapitalModel(ABC):
    """Base class for user-defined regulatory or economic capital models."""

    survival: CapitalSurvival = "joint"
    name: str = _DefaultName()  # type: ignore[assignment]

    def validate_survival(self) -> CapitalSurvival:
        allowed = (
            _PORTFOLIO_SURVIVAL
            if isinstance(self, PortfolioCapitalModel)
            else _VALID_SURVIVAL
        )
        if self.survival not in allowed:
            raise ValueError(
                f"Invalid survival {self.survival!r} for {self.name}; "
                f"expected one of {allowed}"
            )
        return self.survival


class InstrumentCapitalModel(CapitalModel):
    """Capital model evaluated independently per trade and summed."""

    survival: CapitalSurvival = "joint"

    @abstractmethod
    def capital(self, ctx: InstrumentCapitalContext) -> ArrayLike:
        """Return nonnegative capital in reporting currency for one trade."""


class CounterpartyCapitalModel(CapitalModel):
    """Capital model evaluated per bilateral counterparty with its netting sets and trades."""

    survival: CapitalSurvival = "joint"

    @abstractmethod
    def capital(self, ctx: CounterpartyCapitalContext) -> ArrayLike:
        """Return nonnegative capital in reporting currency for one counterparty."""


class CCPCapitalModel(CapitalModel):
    """Capital model evaluated per CCP clearing account (QCCP weights, STM, default fund)."""

    survival: CapitalSurvival = "own"

    @abstractmethod
    def capital(self, ctx: CCPCapitalContext) -> ArrayLike:
        """Return nonnegative capital in reporting currency for one CCP account."""


class PortfolioCapitalModel(CapitalModel):
    """Capital model evaluated across the full portfolio, allowing cross-client netting."""

    survival: CapitalSurvival = "own"

    @abstractmethod
    def capital(self, ctx: PortfolioCapitalContext) -> ArrayLike:
        """Return nonnegative capital in reporting currency for the full portfolio."""


def extract_capital_models(capital) -> tuple[CapitalModel, ...] | None:
    """Return a tuple of CapitalModel instances, or None for legacy balance inputs."""
    if capital is None:
        return None
    if isinstance(capital, type) and issubclass(capital, CapitalModel):
        raise TypeError("Pass an instance of CapitalModel, not the class")
    if isinstance(capital, CapitalModel):
        capital.validate_survival()
        return (capital,)
    if (
        isinstance(capital, Sequence)
        and not isinstance(capital, (str, bytes, np.ndarray))
        and len(capital) > 0
    ):
        if any(
            isinstance(x, CapitalModel)
            or (isinstance(x, type) and issubclass(x, CapitalModel))
            for x in capital
        ):
            models = []
            for item in capital:
                if isinstance(item, type) and issubclass(item, CapitalModel):
                    raise TypeError("Pass an instance of CapitalModel, not the class")
                if not isinstance(item, CapitalModel):
                    raise TypeError(
                        "Supply only CapitalModel instances in a capital model sequence"
                    )
                item.validate_survival()
                models.append(item)
            return tuple(models)
    return None
