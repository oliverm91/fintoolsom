"""Vectorized scenario valuation. All monetary arrays are in reporting units."""

from dataclasses import dataclass
from datetime import date
from dateutil.relativedelta import relativedelta
import numpy as np

from ..derivatives import (
    Calculator,
    Forward,
    NDF,
    Option,
    Caplet,
    CapFloorOption,
    Collar,
    Swaption,
    SwaptionSettlement,
)
from ..derivatives.swaps import Swap, FixedLeg, TermRateLeg
from ..derivatives.calculator._rate_options import _caplet_forward_and_expiry
from ..market import Currency, CurrencyPair
from ..models import CIR
from ..simulation.model_set import UFCLP
from ..simulation.grid import contract_dates
from .positions import BondPosition


@dataclass
class ScenarioValuation:
    """MTM and settled flow axes are (date, path, trade or group).
    Cash and discounts have axes (date, path). Row zero is the opening close.
    """

    dates: tuple[date, ...]
    ids: tuple[str, ...]
    currency: Currency
    measure: str
    mtm: np.ndarray
    flows: np.ndarray
    cash: np.ndarray
    discounts: np.ndarray
    cash_discounts: np.ndarray | None = None

    def __post_init__(self):
        if self.cash_discounts is None:
            self.cash_discounts = self.discounts
        if (
            self.mtm.ndim != 3
            or self.flows.shape != self.mtm.shape
            or self.cash.shape != self.mtm.shape[:2]
            or self.discounts.shape != self.cash.shape
            or self.cash_discounts.shape != self.cash.shape
            or len(self.dates) != len(self.mtm)
            or len(self.ids) != self.mtm.shape[2]
            or len(set(self.ids)) != len(self.ids)
            or self.measure not in ("P", "Q")
        ):
            raise ValueError("Inconsistent valuation axes or measure")

    @property
    def open_mtm(self):
        return self.mtm.sum(axis=2)

    @property
    def wealth(self):
        return self.open_mtm + self.cash

    @property
    def pnl(self):
        return self.wealth - self.wealth[0]

    def select(self, dates, ids=None):
        """Subset marks for reporting. Aggregate intervening payments at each cut."""
        dates = tuple(dates)
        ids = self.ids if ids is None else tuple(ids)
        if (
            not dates
            or dates[0] != self.dates[0]
            or any(a >= b for a, b in zip(dates, dates[1:]))
        ):
            raise ValueError("Select increasing dates from the opening close")
        rows = [self.dates.index(d) for d in dates]
        columns = [self.ids.index(k) for k in ids]
        df = self.cash_discounts[rows]
        wealth = np.cumsum(
            self.flows[:, :, columns] * self.cash_discounts[:, :, None], axis=0
        )[rows]
        flows = np.diff(wealth, axis=0, prepend=0.0) / df[:, :, None]
        mtm = self.mtm[np.ix_(rows, range(self.mtm.shape[1]), columns)]
        return ScenarioValuation(
            dates,
            ids,
            self.currency,
            self.measure,
            mtm,
            flows,
            wealth.sum(axis=2) / df,
            self.discounts[rows],
            df,
        )

    def values(self, ids):
        indices = [self.ids.index(k) for k in ids]
        return self.mtm[:, :, indices]


class _Slice:
    """A pricing date with shared conditional bond prices across all trades."""

    def __init__(self, sim, day, currency, fx_policy="forward_variance"):
        self.fx_policy = fx_policy
        self.sim, self.day, self.currency = sim, day, currency
        self.dyn = sim._dynamics
        self.market = sim.initial_market
        self.as_of = self.market.t
        self.cache = {}
        self._markets = None

    def markets(self):
        if self._markets is None:
            self._markets = [
                self.sim.get_market(self.day, i, fx_policy=self.fx_policy)
                for i in range(self.sim.n_paths)
            ]
        return self._markets

    def prefetch(self, dates):
        """Build each conditional zero strip in one call for this path block."""
        targets = [d for d in dates if d > self.day]
        if not targets:
            return
        t = (self.day - self.as_of).days / 365
        times = np.array([(d - self.as_of).days / 365 for d in targets])
        for key, cd in self.dyn.curves.items():
            if not cd.indices or isinstance(cd.model, CIR):
                continue
            x = self.sim.states[self.day][:, cd.indices] * cd.signs
            if (
                np.max(times)
                > (self.market.curves[key].last_date - self.as_of).days / 365
            ):
                continue
            # Limit scratch space for many cash flow dates.
            for start in range(0, len(times), 128):
                strip = cd.model.bond_price(
                    t, times[None, start : start + 128], x[:, None, :]
                )
                for d, value in zip(targets[start : start + 128], strip.T):
                    self.cache[key, self.day, d] = value

    def df(self, key, end, day=None):
        day = day or self.day
        if day == end:
            return 1.0
        if day > end:
            raise ValueError("Discounting to a past date")
        if key == self.dyn.funding.currency:
            key = self.dyn.funding
        ref = (key, day, end)
        if ref in self.cache:
            return self.cache[ref]
        if day == self.as_of:
            val = self.market.curves[key].get_df(end)
        elif key == Currency.CLF and self.dyn.uf:
            val = self.uf_df(day, end)
        else:
            overlay = self.dyn.overlays.get(key)
            cd = overlay[1] if overlay else self.dyn.curves[key]
            x = self.sim.states[day][:, cd.indices] * cd.signs
            if isinstance(cd.model, CIR):
                x = x[:, 0]
            val = cd.model.bond_price(
                (day - self.as_of).days / 365, (end - self.as_of).days / 365, x
            )
            if overlay:
                node = overlay[0]
                val = self.df(node.base_curve, end, day) * val**node.transformation.sign
        self.cache[ref] = val
        return val

    def uf_level(self, d):
        uf = self.dyn.uf
        if d <= uf.anchor:
            return self.market.get_fx_rate(d, UFCLP).value
        left = uf.anchor
        base = self.market.get_fx_rate(left, UFCLP).value
        for pub, right in uf.releases.items():
            if d <= right:
                w = (d - left).days / (right - left).days
                return np.round(base * (uf.levels[pub] / base) ** w, 2)
            left, base = right, uf.levels[pub]
        raise ValueError("Missing CPI publication for UF level")

    def uf_df(self, day, end):
        uf = self.dyn.uf
        known = max([uf.anchor] + [r for pub, r in uf.releases.items() if pub <= day])

        def pillar(d):
            ref = (Currency.CLF, day, d)
            if ref in self.cache:
                return self.cache[ref]
            if d <= known:
                level = self.uf_level(d)
            else:
                x = self.sim.states[day][:, self.dyn.uf_index]
                level = uf._forward(day, [d], x[:, None], uf.offsets[day][:, None])[
                    :, 0
                ]
            self.cache[ref] = (
                self.df(self.dyn.funding, d, day) * level / self.uf_level(day)
            )
            return self.cache[ref]

        if end <= known:
            return pillar(end)
        left = end.replace(day=9)
        if left > end:
            left -= relativedelta(months=1)
        right = left + relativedelta(months=1)
        a = pillar(left)
        return (
            a
            if end == left
            else a * (pillar(right) / a) ** ((end - left).days / (right - left).days)
        )

    def discount(self, currency, day, collateral):
        if collateral is None:
            return self.df(currency, day)
        if currency == collateral.currency:
            return self.df(collateral, day)
        return (
            self.df(currency, day)
            * self.df(collateral, day)
            / self.df(collateral.currency, day)
        )

    def spot(self, ccy, day=None):
        day = day or self.day
        if ccy == self.dyn.funding.currency:
            return 1.0
        if ccy == Currency.CLF and self.dyn.uf:
            return self.uf_level(day)
        pair = CurrencyPair(ccy, self.dyn.funding.currency)
        if day == self.as_of:
            return self.market.get_cash_fx_rate(pair).value
        if pair in self.sim.cash_fx:
            return self.sim.cash_fx[pair][day]
        raise ValueError(f"Register FX dynamics for {pair}")

    def convert(self, ccy):
        return self.spot(ccy) / self.spot(self.currency)

    def fixing(self, pair, d):
        if d <= self.market.get_fx_known_until(pair):
            return self.market.get_fx_rate(d, pair).value
        if pair == UFCLP and self.dyn.uf and d <= self.day:
            return self.uf_level(d)
        observed = d <= self.day
        day = d if observed else self.day
        settle = pair.get_spot_date(d) if observed else d
        a, b = pair.base_currency, pair.quote_currency
        return (
            self.spot(a, day)
            / self.spot(b, day)
            * self.df(a, settle, day)
            / self.df(b, settle, day)
        )

    def amount(self, leg, j):
        if isinstance(leg, FixedLeg):
            return leg.flows[j]
        idx = leg.index
        s, e = leg.start_dates[j], leg.end_dates[j]
        if isinstance(leg, TermRateLeg):
            fix = leg.fixing_dates[j]
            if fix <= self.as_of:
                rate = self.market.get_index(idx.name).get_rate(fix)
                return (
                    rate.get_accrued_interest(leg.residuals[j], s, e)
                    + leg.fixed_flows[j]
                )
            obs = min(fix, self.day)
            a, b = (
                date.fromordinal(int(x[j]))
                for x in (leg._window_start_ordinals, leg._window_end_ordinals)
            )
            wf = self.df(idx, a, obs) / self.df(idx, b, obs)
            ratio = leg._window_ratios[j]
            interest = wf**ratio - 1 if leg._window_power[j] else (wf - 1) * ratio
        else:
            real = 1.0
            if s < self.as_of:
                real += self.market.get_index(idx.name).get_accrued_interest(
                    1.0, s, min(e, self.as_of)
                )
                s = self.as_of
            if s < self.day and s < e:
                start = 1.0 if s == self.as_of else self.sim.discounts[idx][s]
                real = real * start / self.sim.discounts[idx][min(self.day, e)]
            if e > self.day:
                real = real * self.df(idx, max(s, self.day)) / self.df(idx, e)
            interest = real - 1
        return leg.residuals[j] * interest + leg.fixed_flows[j]

    def swap(self, trade):
        pv, paid = 0.0, 0.0
        for leg, sign in ((trade.receive_leg, 1), (trade.pay_leg, -1)):
            ccy = trade.leg_settlement_currency(leg)
            fx = sign * self.convert(ccy)
            if trade.initial_exchange and leg.start_dates[0] >= self.day:
                start = leg.start_dates[0]
                v = -fx * leg.residuals[0]
                if start == self.day:
                    paid += v
                else:
                    pv += v * self.discount(ccy, start, trade.collateral_index)
            for j, d in enumerate(leg.payment_dates):
                if d < self.day:
                    continue
                amount = self.amount(leg, j) * fx
                if leg.currency != ccy:
                    amount = amount * self.fixing(
                        CurrencyPair(leg.currency, ccy), leg.fx_fixing_dates[j]
                    )
                if d == self.day:
                    paid += amount
                else:
                    pv += amount * self.discount(ccy, d, trade.collateral_index)
        return pv, paid

    def bond(self, p, default):
        if self.day > p.bond.end_dates[-1]:
            return 0.0, 0.0
        key = p.discount_curve_key or p.currency
        table = p.bond.coupons
        if hasattr(table, "legs"):
            flows = [
                self.amount(leg, j) if d >= self.day else 0.0
                for leg in table.legs
                for j, d in enumerate(leg.payment_dates)
            ]
        else:
            flows = table.flows
        pv, paid = 0.0, 0.0
        for j, d, w, mid, r in p.weights(self.day):
            pv += flows[j] * w * self.df(key, d)
            if r:
                pv += r * self.df(key, mid)
        if self.day in p.bond.end_dates:
            paid = flows[p.bond.end_dates.index(self.day)]
        if default is not None:
            alive, trigger = default
            residual = table[
                next(i for i, d in enumerate(p.bond.end_dates) if d >= self.day)
            ].residual
            paid = paid * alive + trigger * residual * p.survival.recovery_rate
            pv = pv * alive
        fx = self.convert(p.currency) * p.scale
        return pv * fx, paid * fx

    def trade(self, t):
        if isinstance(t, Forward):
            if t.payment_date < self.day:
                return 0.0, 0.0
            cp = t.currency_pair
            a, b = cp.base_currency, cp.quote_currency
            scale = t.sign * t.notional * self.convert(b)
            if isinstance(t, NDF):
                value = (
                    scale
                    * (self.fixing(cp, t.fixing_date) - t.strike)
                    * self.discount(b, t.payment_date, t.collateral_index)
                )
            else:
                value = scale * (
                    self.spot(a)
                    / self.spot(b)
                    * self.discount(a, t.payment_date, t.collateral_index)
                    - t.strike * self.discount(b, t.payment_date, t.collateral_index)
                )
            return (0.0, value) if t.payment_date == self.day else (value, 0.0)
        if isinstance(t, Swap):
            return self.swap(t)
        if isinstance(t, (Collar, CapFloorOption)):
            legs = (t.cap, t.floor) if isinstance(t, Collar) else t.caplets
            values = [self.trade(c) for c in legs]
            return sum(v for v, _ in values), sum(p for _, p in values)
        if isinstance(t, Caplet):
            if t.payment_date < self.day:
                return 0.0, 0.0
            if t.payment_date == self.day:
                rates = np.array(
                    [_caplet_forward_and_expiry(t, m)[0] for m in self.markets()]
                )
                return 0.0, self.convert(
                    t.currency
                ) * t.notional * t.sign * t.accrual * np.maximum(
                    t.option_sign * (rates - t.strike), 0.0
                )
        if isinstance(t, Option) and t.maturity < self.day:
            return 0.0, 0.0
        if isinstance(t, Swaption) and t.expiry_date <= self.day:
            if t.settlement_type == SwaptionSettlement.PHYSICAL:
                decision = (
                    self
                    if self.day == t.expiry_date
                    else _Slice(self.sim, t.expiry_date, self.currency)
                )
                mask = decision.swap(t.swap)[0] > 0
                pv, flow = self.swap(t.swap)
                return t.sign * pv * mask, t.sign * flow * mask
            if t.expiry_date < self.day:
                return 0.0, 0.0
        value = np.array(
            [Calculator.valuate(t, m, self.currency) for m in self.markets()]
        )
        if (
            isinstance(t, Option)
            and self.day == t.maturity
            or isinstance(t, Swaption)
            and self.day == t.expiry_date
        ):
            return 0.0, value
        return value, 0.0


def valuate_scenarios(
    portfolio,
    simulation,
    currency=None,
    *,
    groups=None,
    defaults=None,
    fx_policy="forward_variance",
):
    """Mark after payments. Reinvest settled amounts in the reporting cash account.

    Optional groups maps every trade id to a bucket. Defaults maps a bond trade
    id to first-default row per path, with row zero the valuation date.
    """
    sim = simulation
    funding = sim.initial_market.risk_free_index
    if funding is None:
        raise ValueError("Specify funding index for cash accounting")
    currency = currency or funding.currency
    key = funding if currency == funding.currency else currency
    dates = (sim.initial_market.t, *sim.dates)
    contract_days = {
        d for p in portfolio.positions for d in contract_dates(p) if d and dates[0] < d
    }
    missing = {d for d in contract_days if d <= dates[-1]} - set(dates)
    if sim._dynamics.uf:
        for day in tuple(contract_days):
            left = day.replace(day=9)
            if left > day:
                left -= relativedelta(months=1)
            contract_days.update([left, left + relativedelta(months=1)])
    targets = sorted(contract_days)
    if missing:
        raise ValueError(
            f"Missing events from SimulationGrid starting at {min(missing)}"
        )
    labels = [groups[k] if groups is not None else k for k in portfolio.ids]
    ids = tuple(dict.fromkeys(labels))
    cols = [ids.index(k) for k in labels]
    shape = (len(dates), sim.n_paths, len(ids))
    mtm = np.zeros(shape)
    flows = np.zeros(shape)
    for col, pv in zip(cols, portfolio.values(sim.initial_market, currency)):
        mtm[0, :, col] += pv
    defaults = defaults or {}
    for code, rows in defaults.items():
        p = portfolio.positions[portfolio.ids.index(code)]
        if not isinstance(p, BondPosition) or p.survival is None:
            raise ValueError("Default events require recovery-priced bonds")
        if (
            np.shape(rows) != (sim.n_paths,)
            or np.any(np.asarray(rows) < 1)
            or np.asarray(rows).dtype.kind not in "iu"
        ):
            raise ValueError("Expected a positive default index per path")
    df = np.ones(shape[:2])
    for i, d in enumerate(sim.dates, 1):
        df[i] = sim.discounts[key][d]
        sl = _Slice(sim, d, currency, fx_policy)
        sl.prefetch(targets)
        for code, p, col in zip(portfolio.ids, portfolio.positions, cols):
            if isinstance(p, BondPosition):
                rows = np.asarray(defaults[code]) if code in defaults else None
                pv, cash = sl.bond(p, None if rows is None else (rows > i, rows == i))
            else:
                pv, cash = sl.trade(p.instrument)
                pv, cash = p.quantity * pv, p.quantity * cash
            mtm[i, :, col] += pv
            flows[i, :, col] += cash
    cash = np.cumsum(flows.sum(axis=2) * df, axis=0) / df
    # Under domestic Q a foreign reported PV is discounted through domestic
    # cash then converted back at initial FX. Cash balances still earn the
    # foreign funding account on each path.
    pricing_df = df
    if currency != funding.currency:
        pair = CurrencyPair(currency, funding.currency)
        spot0 = sim.initial_market.get_cash_fx_rate(pair).value
        pricing_df = np.ones_like(df)
        for i, d in enumerate(sim.dates, 1):
            pricing_df[i] = sim.discounts[funding][d] * sim.cash_fx[pair][d] / spot0
    return ScenarioValuation(
        dates, ids, currency, sim.measure, mtm, flows, cash, pricing_df, df
    )
