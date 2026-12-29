"""International Repo and Chilean Pacto secured-financing instruments.

Both instruments model the secured cash leg (asset = reverse repo / lending cash,
liability = repo / borrowing cash) separately from the pledged collateral basket so
that securities already held on the bond/deposit book are never double-counted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, Literal, Sequence

import numpy as np

from ..market.currencies import Currency, CurrencyPair
from ..market.index import Index
from ..market.market import CurveKey
from ..rates import (
    CLP_DEPOSIT,
    UF_DEPOSIT,
    USD_DEPOSIT,
    Rate,
    RateConvention,
)
from .Bonds import Bond
from .CLBonds import CLBond
from .Deposits import Deposit
from .InternationalBonds import InternationalBond

if TYPE_CHECKING:
    from ..market.market import Market

__all__ = [
    "RepoSide",
    "CollateralItem",
    "Repo",
    "Pacto",
    "AgreementMarginSummary",
    "agreement_margin_summary",
]


def _normalize_currency(value: Currency | str) -> Currency:
    if isinstance(value, Currency):
        return value
    name = str(value).strip().upper()
    name = {"UF": "CLF"}.get(name, name)
    return getattr(Currency, name)


class RepoSide(StrEnum):
    """Direction of the secured cash leg.

    * ``ASSET`` (+1): reverse repo / pacto de compra (lending cash, receiving collateral).
    * ``LIABILITY`` (-1): repo / pacto de venta (borrowing cash, pledging collateral).
    """

    ASSET = "ASSET"
    LIABILITY = "LIABILITY"

    @property
    def sign(self) -> int:
        return 1 if self is RepoSide.ASSET else -1


@dataclass(frozen=True)
class CollateralItem:
    """One pledged or received security in a Repo or Pacto collateral basket."""

    instrument: InternationalBond | CLBond | Deposit
    quantity: float = 1.0
    haircut: float | None = None
    fx_haircut: float = 0.0
    initial_dirty_price: float | None = None
    discount_curve_key: CurveKey | Index | Currency | None = None
    z_spread_bps: float = 0.0
    deposit_rate: float | Rate | None = None

    def __post_init__(self):
        if not isinstance(self.instrument, (InternationalBond, CLBond, Deposit)):
            raise TypeError(
                "CollateralItem instrument must be InternationalBond, CLBond, or Deposit; "
                f"got {type(self.instrument).__name__}."
            )
        if not np.isfinite(self.quantity) or self.quantity <= 0:
            raise ValueError("CollateralItem quantity must be finite and positive.")
        if self.haircut is not None and (
            not np.isfinite(self.haircut) or not 0.0 <= self.haircut < 1.0
        ):
            raise ValueError("CollateralItem haircut must be in [0, 1).")
        if not np.isfinite(self.fx_haircut) or not 0.0 <= self.fx_haircut < 1.0:
            raise ValueError("CollateralItem fx_haircut must be in [0, 1).")
        if self.initial_dirty_price is not None and (
            not np.isfinite(self.initial_dirty_price) or self.initial_dirty_price <= 0
        ):
            raise ValueError("initial_dirty_price must be finite and positive.")
        if not np.isfinite(self.z_spread_bps):
            raise ValueError("z_spread_bps must be finite.")

    @property
    def currency(self) -> Currency:
        return _normalize_currency(self.instrument.currency)

    def effective_haircut(self, default_haircut: float = 0.0) -> float:
        return default_haircut if self.haircut is None else self.haircut

    def credit_fraction(self, default_haircut: float = 0.0) -> float:
        h = self.effective_haircut(default_haircut)
        return (1.0 - h) * (1.0 - self.fx_haircut)

    def market_value(
        self,
        market: Market,
        currency: Currency | None = None,
        *,
        default_haircut: float = 0.0,
        apply_haircuts: bool = False,
        fx_mode: Literal["spot", "cash"] = "spot",
    ) -> float:
        """Dirty market value of this collateral item in `currency`."""
        target = self.currency if currency is None else _normalize_currency(currency)
        if isinstance(self.instrument, Bond):
            from ..portfolio.positions import BondPosition

            pos = BondPosition(
                self.instrument,
                discount_curve_key=self.discount_curve_key,
                z_spread_bps=self.z_spread_bps,
                quantity=self.quantity,
            )
            native_val = pos.valuate(market, self.currency)
        else:
            dep = self.instrument
            if market.t >= dep.payment_date:
                native_val = 0.0
            elif self.deposit_rate is not None:
                native_val = self.quantity * dep.get_value(market.t, self.deposit_rate)
            else:
                key = self.discount_curve_key
                curve = (
                    market.get_discount_curve(key or self.currency)
                    if key is None or isinstance(key, Currency)
                    else market.curves[key]
                )
                if self.z_spread_bps:
                    curve = curve.parallel_bump_bps(self.z_spread_bps)
                native_val = (
                    self.quantity * dep.payment * curve.get_df(dep.payment_date)
                )

        if target == self.currency:
            val = float(native_val)
        elif fx_mode == "spot":
            val = float(
                native_val
                * market.get_fx_rate(
                    market.t, CurrencyPair(self.currency, target)
                ).value
            )
        else:
            val = float(
                market.convert_value_currency(native_val, self.currency, target)
            )

        if apply_haircuts:
            val *= self.credit_fraction(default_haircut)
        return val


@dataclass(frozen=True)
class _SecuredFinancing:
    """Base class for Repo and Pacto secured cash-leg instruments."""

    side: RepoSide | str
    currency: Currency | str
    start_date: date
    end_date: date | None
    purchase_price: float
    rate: float | Rate = 0.0
    rate_convention: RateConvention | None = None
    repurchase_price: float | None = None
    collateral: tuple[CollateralItem, ...] = ()
    haircut: float = 0.0
    fx_mode: Literal["spot", "cash"] = "spot"
    valuation_mode: Literal["accrued", "discounted"] = "accrued"
    discount_curve_key: CurveKey | Index | Currency | None = None
    include_forward_start: bool = False
    floating_index: Index | None = None
    spread: float = 0.0
    is_open: bool = False
    notice_days: int = 0
    calendar: object | None = None
    master_agreement_id: str | None = None
    margin_threshold: float = 0.0
    mta: float = 0.0
    substitution_allowed: bool = False
    rehypothecation_allowed: bool = True
    coupon_pass_through: bool = True

    _allowed_collateral_types: ClassVar[tuple[type, ...]] = (
        InternationalBond,
        CLBond,
        Deposit,
    )

    def __post_init__(self):
        object.__setattr__(self, "side", RepoSide(self.side))
        object.__setattr__(self, "currency", _normalize_currency(self.currency))

        wrapped = tuple(
            item if isinstance(item, CollateralItem) else CollateralItem(item)
            for item in self.collateral
        )
        for item in wrapped:
            if not isinstance(item.instrument, self._allowed_collateral_types):
                allowed = ", ".join(t.__name__ for t in self._allowed_collateral_types)
                raise TypeError(
                    f"{type(self).__name__} collateral must be ({allowed}); "
                    f"got {type(item.instrument).__name__}."
                )
        object.__setattr__(self, "collateral", wrapped)

        if not np.isfinite(self.purchase_price) or self.purchase_price <= 0:
            raise ValueError("purchase_price must be finite and positive.")
        if self.repurchase_price is not None and (
            not np.isfinite(self.repurchase_price) or self.repurchase_price <= 0
        ):
            raise ValueError("repurchase_price must be finite and positive.")
        if not self.is_open:
            if self.end_date is None:
                raise ValueError("end_date is required unless is_open=True.")
            if self.end_date <= self.start_date:
                raise ValueError("end_date must be strictly after start_date.")
        elif self.end_date is not None and self.end_date <= self.start_date:
            raise ValueError("end_date must be strictly after start_date when given.")
        if not np.isfinite(self.haircut) or not 0.0 <= self.haircut < 1.0:
            raise ValueError("haircut must be in [0, 1).")
        if self.fx_mode not in ("spot", "cash"):
            raise ValueError("fx_mode must be 'spot' or 'cash'.")
        if self.valuation_mode not in ("accrued", "discounted"):
            raise ValueError("valuation_mode must be 'accrued' or 'discounted'.")
        if not np.isfinite(self.spread):
            raise ValueError("spread must be finite.")
        if self.notice_days < 0:
            raise ValueError("notice_days must be nonnegative.")
        if (
            not np.isfinite(self.margin_threshold)
            or self.margin_threshold < 0
            or not np.isfinite(self.mta)
            or self.mta < 0
        ):
            raise ValueError("margin_threshold and mta must be finite and nonnegative.")
        if isinstance(self.rate, (int, float, np.number)) and not np.isfinite(
            self.rate
        ):
            raise ValueError("rate must be finite.")

    @classmethod
    def _default_rate_convention(cls, currency: Currency) -> RateConvention:
        return USD_DEPOSIT

    @property
    def sign(self) -> int:
        return self.side.sign

    @property
    def resolved_rate(self) -> Rate:
        if isinstance(self.rate, Rate):
            return self.rate
        conv = (
            self.rate_convention
            if self.rate_convention is not None
            else self._default_rate_convention(self.currency)
        )
        return Rate(conv, float(self.rate))

    def effective_end_date(self, t: date) -> date:
        if self.end_date is not None:
            return self.end_date
        base = max(t, self.start_date)
        step = max(1, self.notice_days)
        if self.calendar is not None and hasattr(self.calendar, "add_business_days"):
            return self.calendar.add_business_days(base, step)
        return base + timedelta(days=step)

    @property
    def computed_repurchase_price(self) -> float:
        if self.repurchase_price is not None:
            return float(self.repurchase_price)
        if self.end_date is None:
            raise ValueError(
                "Open repo has no fixed repurchase_price; call cash_value(t) instead."
            )
        return float(
            self.purchase_price
            * self.resolved_rate.get_wealth_factor(self.start_date, self.end_date)
        )

    def accrued_interest(self, t: date, market: Market | None = None) -> float:
        """Accrued interest in the cash currency from start_date to t."""
        if t <= self.start_date:
            return 0.0
        if not self.is_open and self.end_date is not None and t >= self.end_date:
            return 0.0

        if self.floating_index is not None:
            if market is None:
                raise ValueError("Floating-rate repo accrual requires a Market.")
            idx_hist = market.get_index(self.floating_index.name)
            index_acc = idx_hist.get_accrued_interest(
                self.purchase_price, self.start_date, t
            )
            conv = (
                self.rate_convention
                if self.rate_convention is not None
                else self._default_rate_convention(self.currency)
            )
            tf = conv.get_time_fraction(self.start_date, t)
            return float(index_acc + self.purchase_price * self.spread * tf)

        if (
            self.repurchase_price is not None
            and self.end_date is not None
            and not isinstance(self.rate, Rate)
            and self.rate == 0.0
        ):
            frac = (t - self.start_date).days / (self.end_date - self.start_date).days
            return float((self.repurchase_price - self.purchase_price) * frac)

        wf = self.resolved_rate.get_wealth_factor(self.start_date, t)
        return float(self.purchase_price * (wf - 1.0))

    def cash_value(self, t: date, market: Market | None = None) -> float:
        """Signed accrued cash leg value in `self.currency` as of `t`."""
        if not self.is_open and self.end_date is not None and t >= self.end_date:
            return 0.0
        if t < self.start_date:
            return (
                float(self.sign * self.purchase_price)
                if self.include_forward_start
                else 0.0
            )
        return float(
            self.sign * (self.purchase_price + self.accrued_interest(t, market))
        )

    def _convert_currency(
        self, amount: float, market: Market, target: Currency
    ) -> float:
        if target == self.currency or amount == 0.0:
            return float(amount)
        if self.fx_mode == "spot":
            return float(
                amount
                * market.get_fx_rate(
                    market.t, CurrencyPair(self.currency, target)
                ).value
            )
        return float(market.convert_value_currency(amount, self.currency, target))

    def valuate(self, market: Market, currency: Currency | None = None) -> float:
        """Value the secured cash leg in reporting `currency`."""
        target = self.currency if currency is None else _normalize_currency(currency)
        if self.valuation_mode == "accrued":
            native_val = self.cash_value(market.t, market)
            return self._convert_currency(native_val, market, target)

        # Discounted MTM mode
        end_d = self.effective_end_date(market.t)
        if market.t >= end_d:
            return 0.0
        key = self.discount_curve_key
        curve = (
            market.get_discount_curve(key or self.currency)
            if key is None or isinstance(key, Currency)
            else market.curves[key]
        )
        if self.floating_index is not None:
            realized = (
                self.accrued_interest(min(market.t, end_d), market)
                if market.t > self.start_date
                else 0.0
            )
            proj_start = max(market.t, self.start_date)
            proj_acc = (
                market.get_accrual(self.floating_index, proj_start, end_d)
                if proj_start < end_d
                else 0.0
            )
            conv = (
                self.rate_convention
                if self.rate_convention is not None
                else self._default_rate_convention(self.currency)
            )
            spread_acc = (
                self.spread * conv.get_time_fraction(proj_start, end_d)
                if proj_start < end_d
                else 0.0
            )
            end_cf = (self.purchase_price + realized) * (
                1.0 + proj_acc
            ) + self.purchase_price * spread_acc
        elif self.end_date is not None:
            end_cf = self.computed_repurchase_price
        else:
            end_cf = float(
                self.purchase_price
                * self.resolved_rate.get_wealth_factor(self.start_date, end_d)
            )

        pv = end_cf * curve.get_df(end_d)
        if market.t < self.start_date:
            pv -= self.purchase_price * curve.get_df(self.start_date)
        return self._convert_currency(self.sign * pv, market, target)

    def collateral_value(
        self,
        market: Market,
        currency: Currency | None = None,
        *,
        apply_haircuts: bool = True,
    ) -> float:
        """Total dirty value of the collateral basket in `currency`."""
        target = self.currency if currency is None else _normalize_currency(currency)
        return float(
            sum(
                item.market_value(
                    market,
                    target,
                    default_haircut=self.haircut,
                    apply_haircuts=apply_haircuts,
                    fx_mode=self.fx_mode,
                )
                for item in self.collateral
            )
        )

    def coverage_ratio(self, market: Market) -> float:
        """Effective collateral value divided by current cash-leg exposure."""
        exposure = abs(self.cash_value(market.t, market))
        if exposure == 0.0:
            return float("inf")
        return (
            self.collateral_value(market, self.currency, apply_haircuts=True) / exposure
        )

    def margin_excess(self, market: Market) -> float:
        """Effective collateral value minus current cash exposure (in cash currency).

        Positive means over-collateralized; negative means a collateral shortfall.
        """
        exposure = abs(self.cash_value(market.t, market))
        return (
            self.collateral_value(market, self.currency, apply_haircuts=True) - exposure
        )

    def encumbrance_summary(self) -> list[tuple[object, float]]:
        """Return ``(instrument, signed_quantity)`` (+ received for ASSET, - pledged for LIABILITY)."""
        return [
            (item.instrument, self.sign * item.quantity) for item in self.collateral
        ]

    @classmethod
    def from_collateral(
        cls,
        *,
        side: RepoSide | str,
        currency: Currency | str,
        start_date: date,
        end_date: date | None,
        collateral: Sequence[CollateralItem | InternationalBond | CLBond | Deposit],
        market: Market,
        rate: float | Rate = 0.0,
        haircut: float = 0.0,
        fx_mode: Literal["spot", "cash"] = "spot",
        **kwargs,
    ):
        """Construct a Repo/Pacto deriving purchase_price from haircutted collateral value."""
        ccy = _normalize_currency(currency)
        items = tuple(
            item if isinstance(item, CollateralItem) else CollateralItem(item)
            for item in collateral
        )
        if not items:
            raise ValueError("from_collateral requires at least one collateral item.")
        purchase_price = float(
            sum(
                item.market_value(
                    market,
                    ccy,
                    default_haircut=haircut,
                    apply_haircuts=True,
                    fx_mode=fx_mode,
                )
                for item in items
            )
        )
        if purchase_price <= 0:
            raise ValueError("Derived purchase_price from collateral must be positive.")
        return cls(
            side=side,
            currency=ccy,
            start_date=start_date,
            end_date=end_date,
            purchase_price=purchase_price,
            rate=rate,
            collateral=items,
            haircut=haircut,
            fx_mode=fx_mode,
            **kwargs,
        )


@dataclass(frozen=True)
class Repo(_SecuredFinancing):
    """International Repo / Reverse Repo backed by one or many InternationalBonds.

    Defaults to annual linear Act/360 (``USD_DEPOSIT``), configurable via ``rate``
    (a :class:`Rate`) or ``rate_convention``.
    """

    _allowed_collateral_types: ClassVar[tuple[type, ...]] = (InternationalBond,)

    @classmethod
    def _default_rate_convention(cls, currency: Currency) -> RateConvention:
        return USD_DEPOSIT


@dataclass(frozen=True)
class Pacto(_SecuredFinancing):
    """Chilean Pacto backed by one or many CLBonds or Deposits.

    Rate convention defaults by cash currency (and is always configurable):
    * ``CLP``: monthly linear Act/30 (``CLP_DEPOSIT``)
    * ``USD``: annual linear Act/360 (``USD_DEPOSIT``)
    * ``CLF`` (UF): annual linear Act/360 (``UF_DEPOSIT``)
    """

    _allowed_collateral_types: ClassVar[tuple[type, ...]] = (CLBond, Deposit)

    @classmethod
    def _default_rate_convention(cls, currency: Currency) -> RateConvention:
        if currency == Currency.CLP:
            return CLP_DEPOSIT
        if currency == Currency.CLF:
            return UF_DEPOSIT
        return USD_DEPOSIT


@dataclass(frozen=True)
class AgreementMarginSummary:
    """Aggregate GMRA / Pacto master-agreement margin calculation."""

    master_agreement_id: str | None
    currency: Currency
    net_cash_exposure: float
    net_collateral_value: float
    net_margin_excess: float
    margin_call: float
    trade_count: int


def agreement_margin_summary(
    trades: Sequence[Repo | Pacto],
    market: Market,
    currency: Currency | None = None,
    *,
    margin_threshold: float = 0.0,
    mta: float = 0.0,
) -> AgreementMarginSummary:
    """Net cash exposure and effective collateral across repos/pactos under one master agreement.

    In GMRA / local Pacto agreements, multiple open trades with the same counterparty
    net together for variation margin maintenance, separately from ISDA derivative CSAs.

    Sign convention:

    * ``net_cash_exposure > 0``: net lender of cash (ASSET); expects net received collateral (> 0).
    * ``net_margin_excess = net_collateral_value - net_cash_exposure``:
      negative means we are under-collateralized (call to receive), positive means excess collateral.
    * ``margin_call`` is the signed transfer required after applying threshold and MTA
      (positive = call to receive collateral, negative = return/post collateral).
    """
    trades = tuple(trades)
    if not trades:
        raise ValueError("Supply at least one Repo or Pacto trade.")
    ids = {t.master_agreement_id for t in trades}
    if len(ids) > 1:
        raise ValueError(
            "All trades in agreement_margin_summary must share the same master_agreement_id."
        )
    agreement_id = next(iter(ids))
    rep_ccy = trades[0].currency if currency is None else _normalize_currency(currency)

    net_cash = 0.0
    net_coll = 0.0
    for trade in trades:
        cash = trade.valuate(market, rep_ccy)
        # Only active trades contribute to open margin exposure.
        if cash == 0.0 and trade.cash_value(market.t, market) == 0.0:
            continue
        net_cash += cash
        net_coll += trade.sign * trade.collateral_value(
            market, rep_ccy, apply_haircuts=True
        )

    excess = net_coll - net_cash
    raw_call = -excess
    if abs(raw_call) <= margin_threshold:
        call = 0.0
    else:
        net_after_thresh = np.sign(raw_call) * (abs(raw_call) - margin_threshold)
        call = 0.0 if abs(net_after_thresh) < mta else float(net_after_thresh)

    return AgreementMarginSummary(
        master_agreement_id=agreement_id,
        currency=rep_ccy,
        net_cash_exposure=float(net_cash),
        net_collateral_value=float(net_coll),
        net_margin_excess=float(excess),
        margin_call=float(call),
        trade_count=len(trades),
    )
