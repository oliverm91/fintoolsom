"""Holdings and bond discount conventions, separate from contract definitions."""

from dataclasses import dataclass, field
from enum import StrEnum
import numpy as np
from ..market import Currency, CurveKey, Index
from ..fixedIncome import Bond
from ..credit import SurvivalCurve


class ClearingStatus(StrEnum):
    """Clearing lifecycle state of a portfolio position."""

    BILATERAL = "BILATERAL"
    CLEARED = "CLEARED"
    PENDING_NOVATION = "PENDING_NOVATION"


def _normalize_id(value, attr_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"Expected non-empty {attr_name}")
        return value
    if hasattr(value, attr_name):
        return _normalize_id(getattr(value, attr_name), attr_name)
    raise TypeError(
        f"Expected str or object with .{attr_name}, got {type(value).__name__}"
    )


def _validate_clearing_fields(obj) -> None:
    cp = _normalize_id(obj.counterparty, "counterparty_id")
    ccp = _normalize_id(obj.ccp, "ccp_id")
    acct = _normalize_id(obj.clearing_account, "account_id")
    status = obj.clearing_status
    if status is None:
        status = ClearingStatus.CLEARED if ccp is not None else ClearingStatus.BILATERAL
    else:
        status = ClearingStatus(status)
    if status is ClearingStatus.CLEARED and ccp is None:
        raise ValueError("CLEARED position requires a ccp identifier")
    if acct is not None and ccp is None:
        raise ValueError("clearing_account requires a ccp identifier")
    object.__setattr__(obj, "counterparty", cp)
    object.__setattr__(obj, "ccp", ccp)
    object.__setattr__(obj, "clearing_account", acct)
    object.__setattr__(obj, "clearing_status", status)


@dataclass(frozen=True)
class Position:
    instrument: object
    quantity: float = 1.0
    trade_id: str | None = None
    counterparty: str | None = field(default=None, kw_only=True)
    ccp: str | None = field(default=None, kw_only=True)
    clearing_account: str | None = field(default=None, kw_only=True)
    clearing_status: ClearingStatus | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not np.isfinite(self.quantity):
            raise ValueError("Nonfinite quantity")
        _validate_clearing_fields(self)

    @property
    def is_cleared(self) -> bool:
        return self.ccp is not None and self.clearing_status is ClearingStatus.CLEARED


@dataclass(frozen=True)
class BondPosition:
    """Dirty value in currency units. Quantity multiplies original face amount.

    For a defaultable bond supply Q survival and use the funding curve.
    A named discount curve is an alternative all-in spread valuation.
    """

    bond: Bond
    discount_curve_key: CurveKey | Index | Currency | None = None
    z_spread_bps: float = 0.0
    quantity: float = 1.0
    trade_id: str | None = None
    survival: SurvivalCurve | None = None
    counterparty: str | None = field(default=None, kw_only=True)
    ccp: str | None = field(default=None, kw_only=True)
    clearing_account: str | None = field(default=None, kw_only=True)
    clearing_status: ClearingStatus | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if (
            not isinstance(self.bond, Bond)
            or not np.isfinite([self.quantity, self.z_spread_bps]).all()
        ):
            raise ValueError("Invalid bond position")
        key = self.discount_curve_key
        if (
            key is not None
            and (key if isinstance(key, Currency) else key.currency) != self.currency
        ):
            raise ValueError("Discount curve currency differs from bond")
        if self.survival is not None and (
            self.survival.measure != "Q" or key is not None or self.z_spread_bps
        ):
            raise ValueError("Use Q survival with risk-free discounting only")
        _validate_clearing_fields(self)

    @property
    def is_cleared(self) -> bool:
        return self.ccp is not None and self.clearing_status is ClearingStatus.CLEARED

    @property
    def currency(self):
        return getattr(
            Currency,
            {"UF": "CLF"}.get(self.bond.currency.upper(), self.bond.currency.upper()),
        )

    @property
    def scale(self):
        return self.quantity * self.bond.notional / 100

    def weights(self, t):
        """Payment weights and recovery-of-face legs on the coupon grid."""
        start = t
        for j, d in enumerate(self.bond.end_dates):
            if d <= t:
                continue
            if self.survival is None:
                yield (
                    j,
                    d,
                    np.exp(-self.z_spread_bps * 1e-4 * (d - t).days / 365),
                    None,
                    0.0,
                )
            else:
                c = self.survival
                alive = c.get_survival(t)
                recovery = (
                    self.bond.coupons[j].residual
                    * c.recovery_rate
                    * c.get_incremental_pd(start, d)
                    / alive
                )
                yield (
                    j,
                    d,
                    c.get_survival(d) / alive,
                    start + (d - start) // 2,
                    recovery,
                )
            start = d

    def valuate(self, market, currency):
        if market.t >= self.bond.end_dates[-1]:
            return 0.0
        key = self.discount_curve_key
        curve = (
            market.get_discount_curve(key or self.currency)
            if key is None or isinstance(key, Currency)
            else market.curves[key]
        )
        if self.survival is None and self.z_spread_bps:
            curve = curve.parallel_bump_bps(self.z_spread_bps)
        table = self.bond.coupons
        if hasattr(table, "legs"):
            from ..cashflows.projection import project_flows

            flows = np.concatenate(
                [project_flows(leg, market)[1] for leg in table.legs]
            )
        else:
            flows = table.get_remaining_flows(market.t)
        if self.survival is None:
            pv = np.sum(flows * curve.get_dfs(table.get_remaining_end_dates(market.t)))
        else:
            pv = sum(
                f * s * curve.get_df(d) + r * curve.get_df(mid)
                for f, (_, d, s, mid, r) in zip(flows, self.weights(market.t))
            )
        return market.convert_value_currency(
            float(pv * self.scale), self.currency, currency
        )


class Portfolio:
    """Ordered, uniquely identified positions. Plain instruments have unit quantity."""

    def __init__(self, positions):
        self.positions = tuple(
            p if isinstance(p, (BondPosition, Position)) else Position(p)
            for p in positions
        )
        self.ids = tuple(p.trade_id or str(i) for i, p in enumerate(self.positions))
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected a nonempty portfolio with unique ids")

    def __len__(self):
        return len(self.positions)

    def values(self, market, currency):
        from ..derivatives import Calculator

        return Calculator.valuate_many(self.positions, market, currency)

    def valuate(self, market, currency):
        return float(self.values(market, currency).sum())

    def valuate_scenarios(self, simulation, currency=None, **kwargs):
        from .valuation import valuate_scenarios

        return valuate_scenarios(self, simulation, currency, **kwargs)

    def by_executing_counterparty(self) -> dict[str | None, tuple[str, ...]]:
        """Group trade IDs by their commercial/executing counterparty (including cleared trades)."""
        grouped: dict[str | None, list[str]] = {}
        for tid, pos in zip(self.ids, self.positions):
            grouped.setdefault(pos.counterparty, []).append(tid)
        return {k: tuple(v) for k, v in grouped.items()}

    def by_risk_bearer(self) -> dict[tuple[str, ...], tuple[str, ...]]:
        """Group trade IDs by post-novation legal risk bearer.

        Cleared trades map to ``("CCP", ccp_id)`` or ``("CCP", ccp_id, account_id)``.
        Bilateral and pending-novation trades map to ``("COUNTERPARTY", counterparty_id)``
        (or ``("UNASSIGNED",)`` when neither is set).
        """
        grouped: dict[tuple[str, ...], list[str]] = {}
        for tid, pos in zip(self.ids, self.positions):
            if pos.is_cleared:
                key = (
                    ("CCP", pos.ccp, pos.clearing_account)
                    if pos.clearing_account is not None
                    else ("CCP", pos.ccp)
                )
            elif pos.counterparty is not None:
                key = ("COUNTERPARTY", pos.counterparty)
            else:
                key = ("UNASSIGNED",)
            grouped.setdefault(key, []).append(tid)
        return {k: tuple(v) for k, v in grouped.items()}

    def cleared_ids(self, ccp: str | None = None) -> tuple[str, ...]:
        """Return trade IDs that are currently cleared (optionally filtered to one CCP)."""
        target = _normalize_id(ccp, "ccp_id")
        return tuple(
            tid
            for tid, pos in zip(self.ids, self.positions)
            if pos.is_cleared and (target is None or pos.ccp == target)
        )

    def bilateral_ids(self, counterparty: str | None = None) -> tuple[str, ...]:
        """Return non-cleared trade IDs (optionally filtered to one counterparty)."""
        target = _normalize_id(counterparty, "counterparty_id")
        return tuple(
            tid
            for tid, pos in zip(self.ids, self.positions)
            if not pos.is_cleared and (target is None or pos.counterparty == target)
        )
