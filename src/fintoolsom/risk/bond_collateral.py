"""Bond collateral terms, dirty forwards and pathwise ownership returns."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import numpy as np

from ..cashflows.projection import project_flows
from ..credit import SurvivalCurve
from ..fixedIncome import Bond
from ..market import Currency, CurveKey, Index, Market
from ..portfolio import BondPosition, Portfolio
from ..portfolio.valuation import _Slice
from ..rates import DAY_BASE


class BondCollateralMethod(StrEnum):
    """Basis for the posting party's bond return."""

    FORWARD_CARRY = "FORWARD_CARRY"
    YIELD_CARRY = "YIELD_CARRY"
    TOTAL_RETURN = "TOTAL_RETURN"


@dataclass(frozen=True)
class EligibleBondCollateral:
    """A deliverable security, quoted per unit of original face.

    Rates are continuous Act/365 decimals. The contractual haircut and any
    additional FX haircut apply multiplicatively. repo_haircut limits the
    proceeds from reusing received securities. Without a repo quote a
    received bond provides credit protection only.
    """

    bond: Bond
    haircut: float = 0.0
    method: BondCollateralMethod = BondCollateralMethod.FORWARD_CARRY
    fx_haircut: float = 0.0
    repo_haircut: float = 0.0
    repo_rate: float | None = None
    repo_curve_key: CurveKey | Index | Currency | None = None
    expected_return: float | None = None
    discount_curve_key: CurveKey | Index | Currency | None = None
    z_spread_bps: float = 0.0
    survival: SurvivalCurve | None = None
    default_rows: tuple[int, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "method", BondCollateralMethod(self.method))
        if not isinstance(self.bond, Bond):
            raise TypeError("Expected a Bond")
        if not all(
            0 <= h < 1 for h in (self.haircut, self.fx_haircut, self.repo_haircut)
        ):
            raise ValueError("Bond haircuts must be in [0, 1)")
        if any(
            x is not None and not np.isfinite(x)
            for x in (self.repo_rate, self.expected_return)
        ):
            raise ValueError("Expected finite bond return and repo rate")
        if self.default_rows is not None:
            if self.survival is None:
                raise ValueError("Issuer default rows require a survival curve")
            object.__setattr__(self, "default_rows", tuple(self.default_rows))
        currency = self.position.currency
        key = self.repo_curve_key
        if key is not None:
            if self.repo_rate is not None:
                raise ValueError("Specify one repo rate or repo curve")
            if (key if isinstance(key, Currency) else key.currency) != currency:
                raise ValueError("Repo curve currency differs from bond")
        if (
            self.expected_return is not None
            and self.method != BondCollateralMethod.TOTAL_RETURN
        ):
            raise ValueError("expected_return is for TOTAL_RETURN only")
        if (
            self.method != BondCollateralMethod.YIELD_CARRY
            and not self.has_repo
            and self.expected_return is None
        ):
            raise ValueError(
                "Supply repo financing or an explicit TOTAL_RETURN forecast"
            )

    @property
    def position(self):
        return BondPosition(
            self.bond,
            self.discount_curve_key,
            self.z_spread_bps,
            quantity=1.0 / self.bond.notional,
            survival=self.survival,
        )

    @property
    def currency(self):
        return self.position.currency

    @property
    def has_repo(self):
        return self.repo_rate is not None or self.repo_curve_key is not None

    @property
    def credit_fraction(self):
        return (1 - self.haircut) * (1 - self.fx_haircut)

    def repo_dfs(self, market, dates):
        if self.repo_rate is not None:
            t = np.array([(d - market.t).days for d in dates]) / DAY_BASE
            return np.exp(-self.repo_rate * t)
        key = self.repo_curve_key
        if key is None:
            raise ValueError("A bond forward requires repo financing")
        curve = (
            market.get_discount_curve(key)
            if isinstance(key, Currency)
            else market.curves[key]
        )
        return curve.get_dfs(dates)


def _flows(bond, state):
    """Remaining promised payments per 100, using only current fixings and curves."""
    table = bond.coupons
    day = state.t if isinstance(state, Market) else state.day
    if not hasattr(table, "legs"):
        return table.get_remaining_flows(day)
    if isinstance(state, Market):
        return np.concatenate([project_flows(leg, state)[1] for leg in table.legs])
    return [
        state.amount(leg, j)
        for leg in table.legs
        for j, payment in enumerate(leg.payment_dates)
        if payment > day
    ]


def bond_forward_price(
    asset: EligibleBondCollateral, market: Market, delivery: date
) -> float:
    """Dirty forward per 100 original face with repo-reinvested interim payments.

    Delivery is ex payment. Project floating amounts on today's curves.
    """
    bond = asset.bond
    if not bond.start_date <= market.t <= delivery < bond.end_dates[-1]:
        raise ValueError("Delivery must be on or after valuation and before maturity")
    spot = 100 * asset.position.valuate(market, asset.currency)
    payments = [d for d in bond.end_dates if market.t < d <= delivery]
    dfs = asset.repo_dfs(market, [*payments, delivery])
    income = np.dot(_flows(bond, market)[: len(payments)], dfs[:-1])
    return float((spot - income) / dfs[-1])


def _yield(asset, state, price):
    """Indicative continuous Act/365 yield from current projected payments."""
    day = state.day
    tau = np.array(
        [(d - day).days / DAY_BASE for d in asset.bond.end_dates if d > day]
    )[:, None]
    flows = _flows(asset.bond, state.market if day == state.as_of else state)
    cash = np.stack(np.broadcast_arrays(*flows)).reshape(len(tau), -1)
    if np.any(cash < 0) or np.any(cash.sum(axis=0) <= 0):
        raise ValueError(
            "YIELD_CARRY requires nonnegative payments and positive redemption"
        )
    # A defaulted path has zero dirty price and cannot be delivered.
    price = np.where(price > 0, price, cash.sum(axis=0) / 100)
    y = np.zeros_like(price)
    for _ in range(32):
        discounted = cash * np.exp(-tau * y)
        pv = discounted.sum(axis=0)
        error = np.log(pv / (100 * price))
        if np.max(abs(error)) < 1e-12:
            return y
        y += error * pv / (tau * discounted).sum(axis=0)
    raise ValueError("Bond yield did not converge")


def _repo(asset, state, start, end):
    if asset.repo_rate is not None:
        return asset.repo_rate * (end - start).days / DAY_BASE
    key = asset.repo_curve_key
    return np.log(state.df(key, start) / state.df(key, end))


def _bond_terms(asset, sim, reporting, decision, start, end):
    """Dirty prices, owner carry, receiver carry and conditional posting scores."""
    book = Portfolio([asset.position])
    defaults = None if asset.default_rows is None else {book.ids[0]: asset.default_rows}
    valuation = book.valuate_scenarios(sim, reporting, defaults=defaults)
    dates = valuation.dates
    prices = valuation.mtm[..., 0].copy()
    flows = valuation.flows[..., 0]
    opening, maturity = asset.bond.start_date, asset.bond.end_dates[-1]
    currency = asset.currency
    owner = np.zeros_like(prices[:-1])
    receiver = np.zeros_like(owner)
    ranking = np.full((len(decision), sim.n_paths), -np.inf)
    periods = {
        i: (j, dates[a], dates[b])
        for j, (i, a, b) in enumerate(zip(decision, start, end))
    }
    prices[[d < opening for d in dates]] = 0
    for i, day in enumerate(dates[:-1]):
        if not opening <= day < maturity:
            continue
        live = prices[i] > 0
        if not live.any():
            continue
        state = _Slice(sim, day, reporting)
        following = dates[i + 1]
        dt = (following - day).days / DAY_BASE
        funding = -np.log(state.df(currency, following))
        if asset.has_repo:
            # Forward plus all reinvested interim payments grows at repo.
            # This cancels bond price and coupon terms in the locked return.
            repo = _repo(asset, state, day, following)
            receiver[i] = (repo - funding) * (1 - asset.repo_haircut)
        forecast = asset.expected_return
        if asset.method == BondCollateralMethod.YIELD_CARRY:
            forecast = _yield(asset, state, prices[i] / state.convert(currency))
            owner[i] = forecast * dt - funding
        elif asset.method == BondCollateralMethod.TOTAL_RETURN:
            # The owner retains coupons and principal. Strip FX from both marks.
            fx = state.convert(currency)
            next_fx = _Slice(sim, following, reporting).convert(currency)
            gross = (
                (prices[i + 1] + flows[i + 1])
                / np.where(live, prices[i], 1)
                * fx
                / next_fx
            )
            owner[i] = np.where(live, gross - np.exp(funding), 0)
        else:
            owner[i] = repo - funding
        if i in periods:
            j, a, b = periods[i]
            if a >= maturity:
                continue
            b = min(b, maturity)
            expected = (
                _repo(asset, state, a, b)
                if forecast is None
                else forecast * (b - a).days / DAY_BASE
            )
            financing = np.log(state.df(currency, a) / state.df(currency, b))
            ranking[j] = np.where(live, expected - financing, -np.inf)
    return prices, owner, receiver, ranking
