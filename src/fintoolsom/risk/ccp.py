"""First-class Central Counterparty (CCP), clearing accounts, IM models, and topology."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..credit import CreditRating, DefaultScenarios, SurvivalCurve
from ..market import Currency, OvernightIndex
from ..portfolio.positions import BondPosition, Portfolio, Position
from .collateral import CSA
from .exposure import Counterparty, ExposureProfile, NettingSet
from .funding import Balance, Spread, XVACosts

if TYPE_CHECKING:
    from ..portfolio.valuation import ScenarioValuation
    from .xva import XVAResult


class ClearingRole(StrEnum):
    """How the institution accesses the CCP."""

    DIRECT_MEMBER = "DIRECT_MEMBER"
    CLIENT = "CLIENT"


class SegregationType(StrEnum):
    """Client collateral segregation and portability model."""

    INDIVIDUAL = "INDIVIDUAL"
    OMNIBUS = "OMNIBUS"


class SettlementStyle(StrEnum):
    """Daily variation margin legal treatment at the CCP.

    * ``STM``: Settled-to-Market (daily cash settlement resets MTM; pays PAA).
    * ``CTM``: Collateralized-to-Market (pledged variation margin; pays PAI).
    """

    STM = "STM"
    CTM = "CTM"


@dataclass(frozen=True)
class InitialMarginContext:
    """Inputs supplied to an InitialMarginModel for a ClearingAccount."""

    ccp: CCP
    account: ClearingAccount
    exposure: ExposureProfile
    valuation: ScenarioValuation | None = None
    positions: Mapping[str, Position | BondPosition] = field(default_factory=dict)
    simulation: object | None = None

    @property
    def dates(self) -> tuple[date, ...]:
        return self.exposure.dates

    @property
    def currency(self) -> Currency | None:
        return self.exposure.currency


class InitialMarginModel(ABC):
    """Base class for dynamic CCP Initial Margin models driving MVA."""

    @abstractmethod
    def margin(self, ctx: InitialMarginContext) -> ArrayLike:
        """Return nonnegative segregated Initial Margin in reporting currency."""


@dataclass(frozen=True)
class QuantileMPORMarginModel(InitialMarginModel):
    """Pathwise rolling MPOR quantile IM approximation (HVaR/SPAN proxy).

    For each simulation date ``d_i``, estimates the clean MTM change over the next
    ``mpor_days`` window across simulated paths, scales by ``sqrt(mpor_days / dt)``
    when the grid step differs from ``mpor_days``, and takes the ``confidence``
    quantile of ``|ΔV|`` floored at ``floor``. Returns ``0`` once all trades expire.
    """

    confidence: float = 0.99
    mpor_days: int = 5
    floor: float = 0.0

    def __post_init__(self):
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        if self.mpor_days <= 0:
            raise ValueError("mpor_days must be positive.")
        if not np.isfinite(self.floor) or self.floor < 0.0:
            raise ValueError("floor must be finite and nonnegative.")

    def margin(self, ctx: InitialMarginContext) -> np.ndarray:
        dates = ctx.dates
        n_dates = len(dates)
        if ctx.valuation is not None and ctx.account.trade_ids:
            id_to_col = {k: i for i, k in enumerate(ctx.valuation.ids)}
            cols = [id_to_col[k] for k in ctx.account.trade_ids if k in id_to_col]
            if cols:
                mtm = ctx.valuation.mtm[:, :, cols].sum(axis=2)
            else:
                mtm = ctx.exposure.positive + ctx.exposure.negative
        else:
            mtm = ctx.exposure.positive + ctx.exposure.negative

        im = np.zeros(n_dates, dtype=float)
        ordinals = np.array([d.toordinal() for d in dates], dtype=float)
        for i in range(n_dates - 1):
            if not np.any(mtm[i:] != 0.0):
                break
            target = ordinals[i] + self.mpor_days
            j = int(np.searchsorted(ordinals, target, side="left"))
            j = min(max(j, i + 1), n_dates - 1)
            dt = max(ordinals[j] - ordinals[i], 1.0)
            dv = np.abs(mtm[j] - mtm[i]) * np.sqrt(self.mpor_days / dt)
            q = float(np.quantile(dv, self.confidence))
            im[i] = max(self.floor, q)
        return im


@dataclass(frozen=True)
class ScheduleMarginModel(InitialMarginModel):
    """Notional-schedule IM model (``rate * sum(|quantity * notional|)`` while active)."""

    rate: float = 0.02
    floor: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.rate) or self.rate < 0.0:
            raise ValueError("rate must be finite and nonnegative.")
        if not np.isfinite(self.floor) or self.floor < 0.0:
            raise ValueError("floor must be finite and nonnegative.")

    def margin(self, ctx: InitialMarginContext) -> np.ndarray:
        from ..simulation.grid import contract_dates

        dates = ctx.dates
        im = np.zeros(len(dates), dtype=float)
        if not ctx.positions:
            im[:-1] = self.floor
            return im
        for pos in ctx.positions.values():
            c_dates = [d for d in contract_dates(pos) if d]
            maturity = max(c_dates) if c_dates else dates[0]
            inst = pos.bond if isinstance(pos, BondPosition) else pos.instrument
            notional = getattr(inst, "notional", None)
            if notional is None:
                notional = getattr(inst, "purchase_price", 0.0)
            if notional is None and hasattr(inst, "receive_leg"):
                notional = float(inst.receive_leg.residuals[0])
            size = abs(float(pos.quantity) * float(notional or 0.0))
            for i, d in enumerate(dates):
                if d < maturity:
                    im[i] += self.rate * size
        if self.floor > 0.0:
            im[:-1] = np.maximum(im[:-1], self.floor)
        return im


def _default_ccp_csa(
    settlement_style: SettlementStyle,
    mpor_days: int = 5,
    pai_index: OvernightIndex | None = None,
    use_pai_on_csa: bool = False,
) -> CSA:
    kwargs = {}
    if use_pai_on_csa and pai_index is not None:
        kwargs["collateral_currency"] = pai_index.currency
        kwargs["collateral_index"] = pai_index
    return CSA(
        threshold_own=0.0,
        threshold_cpty=0.0,
        mta_own=0.0,
        mta_cpty=0.0,
        call_days=1,
        settlement_days=0,
        mpor_days=mpor_days,
        reuse_received=(settlement_style is SettlementStyle.STM),
        **kwargs,
    )


@dataclass(frozen=True)
class ClearingAccount:
    """One legal netting and margining silo inside a CCP (e.g., IRS, FX, House)."""

    account_id: str
    trade_ids: tuple[str, ...] | None = None
    settlement_style: SettlementStyle = SettlementStyle.STM
    pai_index: OvernightIndex | None = None
    vm_csa: CSA | None = None
    mpor_days: int = 5
    initial_margin: InitialMarginModel | Balance | None = None
    costs: XVACosts | None = None

    def __post_init__(self):
        if not self.account_id or not self.account_id.strip():
            raise ValueError("ClearingAccount requires a non-empty account_id.")
        object.__setattr__(
            self, "settlement_style", SettlementStyle(self.settlement_style)
        )
        if self.trade_ids is not None:
            tids = tuple(self.trade_ids)
            if len(set(tids)) != len(tids):
                raise ValueError("Duplicate trade_ids in ClearingAccount.")
            object.__setattr__(self, "trade_ids", tids)
        if self.mpor_days < 0:
            raise ValueError("mpor_days must be nonnegative.")

    @property
    def effective_csa(self) -> CSA:
        if self.vm_csa is not None:
            return self.vm_csa
        return _default_ccp_csa(self.settlement_style, mpor_days=self.mpor_days)

    def as_netting_set(self, trade_ids: Sequence[str] | None = None) -> NettingSet:
        tids = self.trade_ids if trade_ids is None else tuple(trade_ids)
        if not tids:
            raise ValueError(
                f"ClearingAccount {self.account_id!r} has no trades assigned."
            )
        return NettingSet(
            tuple(tids),
            close_out_netting=True,
            payment_netting=True,
            csa=self.effective_csa,
        )


@dataclass(frozen=True)
class CCP:
    """First-class Central Counterparty (QCCP / non-QCCP) entity.

    Separates cleared risk, margining (STM/CTM, PAI/PAA, dynamic IM/MVA,
    Default Fund/DFVA, QCCP capital) from bilateral executing Counterparties.
    """

    ccp_id: str
    is_qccp: bool = True
    accounts: tuple[ClearingAccount, ...] = ()
    role: ClearingRole = ClearingRole.DIRECT_MEMBER
    clearing_member: Counterparty | None = None
    segregation: SegregationType = SegregationType.INDIVIDUAL
    survival_curve: SurvivalCurve | DefaultScenarios | None = None
    rating: CreditRating | None = None
    default_fund: Balance | None = None
    default_fund_spread: Spread | None = None
    clearing_fee_spread: Spread | None = None
    # Convenience single-account shorthand when accounts is empty:
    settlement_style: SettlementStyle = SettlementStyle.STM
    pai_index: OvernightIndex | None = None
    vm_csa: CSA | None = None
    mpor_days: int = 5
    initial_margin: InitialMarginModel | Balance | None = None
    costs: XVACosts | None = None

    def __post_init__(self):
        if not self.ccp_id or not self.ccp_id.strip():
            raise ValueError("CCP requires a non-empty ccp_id.")
        object.__setattr__(self, "role", ClearingRole(self.role))
        object.__setattr__(self, "segregation", SegregationType(self.segregation))
        object.__setattr__(
            self, "settlement_style", SettlementStyle(self.settlement_style)
        )
        if self.role is ClearingRole.CLIENT and self.default_fund is not None:
            raise ValueError("Client clearing does not post a direct Default Fund.")
        accts = tuple(self.accounts)
        if not accts:
            accts = (
                ClearingAccount(
                    "DEFAULT",
                    settlement_style=self.settlement_style,
                    pai_index=self.pai_index,
                    vm_csa=self.vm_csa,
                    mpor_days=self.mpor_days,
                    initial_margin=self.initial_margin,
                    costs=self.costs,
                ),
            )
        acct_ids = [a.account_id for a in accts]
        if len(acct_ids) != len(set(acct_ids)):
            raise ValueError(f"Duplicate ClearingAccount IDs on CCP {self.ccp_id!r}.")
        all_explicit = [
            tid for a in accts if a.trade_ids is not None for tid in a.trade_ids
        ]
        if len(all_explicit) != len(set(all_explicit)):
            raise ValueError(
                f"Overlapping trade_ids across accounts on CCP {self.ccp_id!r}."
            )
        object.__setattr__(self, "accounts", accts)

    def get_account(self, account_id: str | None = None) -> ClearingAccount:
        if account_id is None:
            if len(self.accounts) == 1:
                return self.accounts[0]
            for a in self.accounts:
                if a.account_id == "DEFAULT":
                    return a
            raise ValueError(
                f"CCP {self.ccp_id!r} has multiple accounts; specify clearing_account."
            )
        for a in self.accounts:
            if a.account_id == account_id:
                return a
        raise KeyError(
            f"ClearingAccount {account_id!r} not found on CCP {self.ccp_id!r}."
        )

    @property
    def agreements(self) -> tuple[CSA, ...]:
        """All VM CSA agreements across this CCP's clearing accounts."""
        return tuple(a.effective_csa for a in self.accounts)


@dataclass(frozen=True)
class ClearingTopology:
    """Resolved partition of a book into bilateral counterparties and cleared CCP accounts."""

    bilateral: dict[str, tuple[Counterparty, tuple[NettingSet, ...]]]
    cleared: dict[str, tuple[CCP, tuple[tuple[ClearingAccount, NettingSet], ...]]]

    @property
    def counterparty_ids(self) -> tuple[str, ...]:
        return tuple(self.bilateral.keys())

    @property
    def ccp_ids(self) -> tuple[str, ...]:
        return tuple(self.cleared.keys())


def resolve_clearing_topology(
    book,
    counterparties: Sequence[Counterparty] = (),
    ccps: Sequence[CCP] = (),
    *,
    positions: Portfolio | Mapping[str, Position | BondPosition] | None = None,
) -> ClearingTopology:
    """Partition every trade in `book` into bilateral counterparties and CCP accounts.

    Supports both:

    * Explicit trade assignments on ``Counterparty.netting_sets`` and
      ``ClearingAccount.trade_ids``, and
    * Automatic metadata-driven routing from ``Position.counterparty``,
      ``Position.ccp``, ``Position.clearing_account``, and ``Position.clearing_status``.

    Guarantees that cleared trades are never netted inside a bilateral ISDA CSA and
    that every trade in `book` is assigned to exactly one legal risk bearer.
    """
    counterparties = tuple(counterparties)
    ccps = tuple(ccps)
    if not all(isinstance(cp, Counterparty) for cp in counterparties):
        raise TypeError("counterparties must contain Counterparty instances.")
    if not all(isinstance(c, CCP) for c in ccps):
        raise TypeError("ccps must contain CCP instances.")

    cp_map = {cp.counterparty_id: cp for cp in counterparties}
    if len(cp_map) != len(counterparties):
        raise ValueError("Expected distinct counterparty IDs.")
    ccp_map = {c.ccp_id: c for c in ccps}
    if len(ccp_map) != len(ccps):
        raise ValueError("Expected distinct CCP IDs.")

    pos_map: dict[str, Position | BondPosition] = {}
    if isinstance(book, Portfolio):
        pos_map = dict(zip(book.ids, book.positions))
    elif isinstance(positions, Portfolio):
        pos_map = dict(zip(positions.ids, positions.positions))
    elif isinstance(positions, Mapping):
        pos_map = dict(positions)

    book_ids = set(book.ids)
    assigned_bilateral: dict[str, list[NettingSet]] = {
        cp.counterparty_id: list(cp.netting_sets) for cp in counterparties
    }
    assigned_ccp_explicit: dict[tuple[str, str], list[str]] = {}
    explicit_bilateral_ids: set[str] = set()
    explicit_ccp_ids: set[str] = set()

    for cp in counterparties:
        for ns in cp.netting_sets:
            for tid in ns.trade_ids:
                if tid in explicit_bilateral_ids:
                    raise ValueError(
                        f"Trade {tid!r} assigned to multiple bilateral sets."
                    )
                if tid in pos_map and pos_map[tid].is_cleared:
                    raise ValueError(
                        f"Cleared trade {tid!r} cannot be placed in bilateral counterparty "
                        f"{cp.counterparty_id!r}."
                    )
                explicit_bilateral_ids.add(tid)

    for ccp in ccps:
        for acct in ccp.accounts:
            if acct.trade_ids:
                key = (ccp.ccp_id, acct.account_id)
                bucket = assigned_ccp_explicit.setdefault(key, [])
                for tid in acct.trade_ids:
                    if tid in explicit_ccp_ids or tid in explicit_bilateral_ids:
                        raise ValueError(
                            f"Trade {tid!r} assigned to overlapping netting/clearing sets."
                        )
                    bucket.append(tid)
                    explicit_ccp_ids.add(tid)

    # Auto-route remaining trades using Position metadata.
    auto_bilateral: dict[str, list[str]] = {}
    auto_ccp: dict[tuple[str, str], list[str]] = {}
    already = explicit_bilateral_ids | explicit_ccp_ids

    for tid in book.ids:
        if tid in already:
            continue
        pos = pos_map.get(tid)
        if pos is None:
            continue
        if pos.is_cleared:
            if pos.ccp not in ccp_map:
                raise KeyError(
                    f"Trade {tid!r} references CCP {pos.ccp!r} which was not provided."
                )
            ccp_obj = ccp_map[pos.ccp]
            acct = ccp_obj.get_account(pos.clearing_account)
            auto_ccp.setdefault((ccp_obj.ccp_id, acct.account_id), []).append(tid)
            already.add(tid)
        elif pos.counterparty is not None:
            if pos.counterparty not in cp_map:
                raise KeyError(
                    f"Trade {tid!r} references counterparty {pos.counterparty!r} "
                    "which was not provided."
                )
            auto_bilateral.setdefault(pos.counterparty, []).append(tid)
            already.add(tid)

    if already != book_ids:
        missing = book_ids - already
        extra = already - book_ids
        if extra:
            raise ValueError(
                f"Unknown trade IDs in netting/clearing sets: {sorted(extra)}"
            )
        raise ValueError(
            f"Assign every portfolio trade to one counterparty or CCP; missing {sorted(missing)}"
        )

    bilateral_out: dict[str, tuple[Counterparty, tuple[NettingSet, ...]]] = {}
    for cp in counterparties:
        sets = list(assigned_bilateral[cp.counterparty_id])
        auto_ids = auto_bilateral.get(cp.counterparty_id, [])
        if auto_ids:
            csa = cp.default_csa
            sets.append(
                NettingSet(
                    tuple(auto_ids),
                    close_out_netting=True,
                    payment_netting=True,
                    csa=csa,
                )
            )
        if sets:
            cp_with_sets = replace(cp, netting_sets=tuple(sets))
            bilateral_out[cp.counterparty_id] = (cp_with_sets, tuple(sets))

    cleared_out: dict[
        str, tuple[CCP, tuple[tuple[ClearingAccount, NettingSet], ...]]
    ] = {}
    for ccp in ccps:
        acct_pairs: list[tuple[ClearingAccount, NettingSet]] = []
        for acct in ccp.accounts:
            key = (ccp.ccp_id, acct.account_id)
            tids = list(assigned_ccp_explicit.get(key, [])) + list(
                auto_ccp.get(key, [])
            )
            if tids:
                resolved_acct = replace(acct, trade_ids=tuple(tids))
                acct_pairs.append((resolved_acct, resolved_acct.as_netting_set(tids)))
        if acct_pairs:
            cleared_out[ccp.ccp_id] = (ccp, tuple(acct_pairs))

    return ClearingTopology(bilateral=bilateral_out, cleared=cleared_out)


@dataclass(frozen=True)
class ClearingImpactResult:
    """Comparison of pre-clearing (bilateral) vs. post-clearing (novated to CCP) xVA."""

    trade_ids: tuple[str, ...]
    ccp_id: str
    clearing_account: str
    before: XVAResult
    after: XVAResult
    delta: XVAResult

    @property
    def cva_change(self) -> float:
        return self.delta.cva

    @property
    def mva_change(self) -> float:
        return self.delta.mva

    @property
    def fva_change(self) -> float:
        return self.delta.fva

    @property
    def dfva_change(self) -> float:
        return self.delta.dfva

    @property
    def kva_change(self) -> float:
        return self.delta.kva

    @property
    def total_xva_change(self) -> float:
        """Signed change in total xVA (positive = economic benefit of clearing)."""
        return self.delta.total
